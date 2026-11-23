"""Task 3 evaluation: common-prefix alignment, own-policy / speculative banks,
speculative-decoding benchmark, isolated cost model and standalone quality."""
from __future__ import annotations

import random
import time

import numpy as np
import pandas as pd
import torch

from . import t3_distill as KD
from . import t3_spec as SP
from .common import DATA_ROOT, read_jsonl, reset_peak, peak_mem, sync, write_jsonl

POS_BINS = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]   # (lo, hi, how many positions), as in setup_data
BANK_FILE = DATA_ROOT / "data" / "prefix_banks" / "prefix_banks_locked.jsonl.gz"


def pos_bin(p):
    return "1-16" if p <= 16 else "17-32" if p <= 32 else "33-64" if p <= 64 else "65-192"


# ----------------------------------------------------------------------------
# Banks
# ----------------------------------------------------------------------------
def load_banks() -> list[dict]:
    return read_jsonl(BANK_FILE)


def bank_records_from_sequence(pid, domain, prompt_text, seq, bank, producer, seed):
    """Same position-selection rule as scripts/setup_data.py (seeded per prompt and bank)."""
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank}")
    positions = []
    for lo, hi, n in POS_BINS:
        cand = list(range(lo, min(hi, len(seq)) + 1))
        positions.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return [{"prompt_id": pid, "domain": domain, "bank": bank, "position": p, "prompt": prompt_text,
             "response_prefix_token_ids": seq[:p - 1], "source_length": len(seq), "producer": producer,
             "source_generation_seed": seed} for p in positions]


@torch.no_grad()
def make_policy_bank(model, tok, prompts, bank: str, producer: str, max_new=192, bs=20, seed=6304) -> list[dict]:
    """Prefixes sampled from `model`'s own policy (T=1), e.g. a trained student."""
    recs = []
    for b in range(0, len(prompts), bs):
        chunk = prompts[b:b + bs]
        gens = KD.batch_generate(model, tok, [KD.chat_ids(tok, p["text"]) for p in chunk], max_new, seed + b)
        for p, (seq, _) in zip(chunk, gens):
            recs += bank_records_from_sequence(p["id"], p["domain"], p["text"], seq, bank, producer, seed + b)
    return recs


@torch.no_grad()
def make_speculative_bank(target, draft, tok, prompts, gamma=4, max_new=192, seed=6304) -> tuple[list, list]:
    """Prefixes produced by OUR exact speculative sampler with the original draft.
    Under a correct sampler these follow the target's law (consistency control)."""
    eos = KD.eos_ids(tok)
    recs, stats = [], []
    for j, p in enumerate(prompts):
        g = torch.Generator(device=target.device).manual_seed(seed + 10007 * j + 777)
        st = SP.speculative(SP.HFState(target), SP.HFState(draft), KD.chat_ids(tok, p["text"]), gamma, max_new, eos, g, timed=False)
        recs += bank_records_from_sequence(p["id"], p["domain"], p["text"], st.out, "exact_spec_original_gamma4",
                                           "target via exact speculative sampling (original draft, gamma=4)", seed + 10007 * j + 777)
        stats.append({"prompt_id": p["id"], **{k: v for k, v in st.as_dict().items() if k not in ("t", "accepted_per_round")}})
    return recs, stats


def group_bank(records: list[dict]) -> dict:
    """(bank, prompt_id) -> prompt, longest prefix, positions. Asserts prefixes are nested."""
    g = {}
    for r in records:
        g.setdefault((r["bank"], r["prompt_id"]), []).append(r)
    out = {}
    for key, rs in g.items():
        longest = max(rs, key=lambda r: len(r["response_prefix_token_ids"]))["response_prefix_token_ids"]
        for r in rs:
            assert longest[:len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"]
            assert len(r["response_prefix_token_ids"]) == r["position"] - 1
        out[key] = {"prompt": rs[0]["prompt"], "domain": rs[0]["domain"], "prefix": longest,
                    "positions": sorted(r["position"] for r in rs)}
    return out


@torch.no_grad()
def eval_alignment(target, drafts: dict, tok, groups: dict, split_of: dict) -> pd.DataFrame:
    """For each saved prefix and each draft: forward/reverse KL, TV, greedy agreement,
    expected acceptance 1-TV. One forward per (prefix group, model)."""
    rows = []
    for (bank, pid), gr in groups.items():
        ids = KD.chat_ids(tok, gr["prompt"])
        seq = ids + gr["prefix"]
        P = len(ids)
        idx = torch.tensor([P - 1 + (p - 1) for p in gr["positions"]])
        x = torch.tensor([seq], device=target.device)
        tl = target(input_ids=x).logits[0, idx.to(target.device)].float()
        for name, d in drafts.items():
            dl = d(input_ids=x.to(d.device)).logits[0, idx.to(d.device)].float().to(tl.device)
            m = SP.align_metrics(tl, dl)
            for j, p in enumerate(gr["positions"]):
                rows.append({"bank": bank, "prompt_id": pid, "domain": gr["domain"], "split": split_of.get(pid, gr["domain"]),
                             "position": p, "pos_bin": pos_bin(p), "draft": name,
                             **{k: float(v[j]) for k, v in m.items()}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Speculative benchmark
# ----------------------------------------------------------------------------
@torch.no_grad()
def bench_condition(target, draft, tok, prompts, gamma: int, rep: int, draft_name: str, max_new=64,
                    ignore_eos=False, seed=6304) -> list[dict]:
    """For every prompt: target-only and speculative generation, adjacent, with the
    order counterbalanced by (prompt index + rep) parity. Common seeds across drafts."""
    eos = set() if ignore_eos else KD.eos_ids(tok)
    rows = []
    reset_peak()
    for j, p in enumerate(prompts):
        ids = KD.chat_ids(tok, p["text"])
        s = seed + 100003 * rep + 7919 * j
        order = ("target", "spec") if (j + rep) % 2 == 0 else ("spec", "target")
        res = {}
        for which in order:
            g = torch.Generator(device=target.device).manual_seed(s + (1 if which == "spec" else 0))
            sync(); t0 = time.perf_counter()
            if which == "target":
                st = SP.target_only(SP.HFState(target), ids, max_new, eos, g)
            else:
                st = SP.speculative(SP.HFState(target), SP.HFState(draft), ids, gamma, max_new, eos, g)
            sync(); res[which] = (st, (time.perf_counter() - t0) * 1000)
        (sp, ms), (tg, tms) = res["spec"], res["target"]
        d = sp.as_dict()
        rows.append({"prompt_id": p["id"], "domain": p["domain"], "split": p["split"], "draft": draft_name, "gamma": gamma,
                     "rep": rep, "order": "->".join(order), "ignore_eos": ignore_eos,
                     "spec_ms": ms, "spec_tokens": d["n_out"], "spec_tok_per_s": 1000 * d["n_out"] / ms,
                     "spec_eos": d["eos"], "spec_truncated": d["truncated"], "rounds": d["rounds"], "proposed": d["proposed"],
                     "examined": d["examined"], "accepted": d["accepted"], "bonus": d["bonus"],
                     "acc_over_examined": d["accepted_over_examined"], "acc_over_proposed": d["accepted_over_proposed"],
                     "mean_accepted_prefix": d["mean_accepted_prefix_per_verification"],
                     "target_passes": d["target_passes"], "target_passes_per_token": d["target_passes_per_token"],
                     "draft_passes": d["draft_passes"], **{f"t_{k}_ms": v for k, v in d["t"].items()},
                     "host_overhead_ms": ms - sum(d["t"].values()),
                     "target_ms": tms, "target_tokens": len(tg.out), "target_tok_per_s": 1000 * len(tg.out) / tms,
                     "target_eos": tg.eos, "target_truncated": tg.truncated, "target_prefill_ms": tg.t["prefill"],
                     "target_decode_ms": tg.t["verify"], "speed_ratio": (1000 * d["n_out"] / ms) / (1000 * len(tg.out) / tms)})
    mem = peak_mem()
    for r in rows:
        r.update(mem)
    return rows


@torch.no_grad()
def isolated_costs(target, draft, tok, prompt_lens=(64, 256, 512), gammas=(2, 4), reps=20) -> list[dict]:
    """c = draft single-step / target single-step; v_g = target verification of
    (g+1) tokens / target single-step; measured at several context lengths."""
    out = []
    for L in prompt_lens:
        V = min(target.config.vocab_size, draft.config.vocab_size, 20000)
        ids = [int(x) for x in np.random.default_rng(L).integers(10, V, size=L)]
        extra = [int(x) for x in np.random.default_rng(L + 1).integers(10, V, size=8)]
        def step(model, k):
            st = SP.HFState(model); st.feed(ids)
            sync(); t0 = time.perf_counter()
            st.feed(extra[:k])
            sync()
            return (time.perf_counter() - t0) * 1000
        for _ in range(3):
            step(target, 1); step(draft, 1)
        t1 = np.median([step(target, 1) for _ in range(reps)])
        d1 = np.median([step(draft, 1) for _ in range(reps)])
        rec = {"context_len": L, "target_step_ms": float(t1), "draft_step_ms": float(d1), "c": float(d1 / t1)}
        for g in gammas:
            v = np.median([step(target, g + 1) for _ in range(reps)])
            rec[f"target_verify_{g + 1}tok_ms"] = float(v)
            rec[f"v_{g}"] = float(v / t1)
        out.append(rec)
    return out


# ----------------------------------------------------------------------------
# Standalone quality (draft as a model; NOT speculative decoding)
# ----------------------------------------------------------------------------
@torch.no_grad()
def standalone_quality(model, tok, prompts, name, reps=(0, 1), bs=20, seed=6304) -> list[dict]:
    rows = []
    for rep in reps:
        for dom, cap in (("math", 512), ("short", 32)):
            ps = [p for p in prompts if p["domain"] == dom]
            for b in range(0, len(ps), bs):
                chunk = ps[b:b + bs]
                gens = KD.batch_generate(model, tok, [KD.chat_ids(tok, p["text"]) for p in chunk], cap, seed + 1000 * rep + b)
                for p, (seq, why) in zip(chunk, gens):
                    text = tok.decode(seq, skip_special_tokens=True)
                    chk = KD.math_correct(text, p["answer"]) if dom == "math" else KD.short_correct(text, p["answer"])
                    rows.append({"model": name, "rep": rep, "prompt_id": p["id"], "domain": dom, "split": p["split"],
                                 "termination": why, "length": len(seq), "text": text[-300:], **chk})
    return rows


@torch.no_grad()
def merged_vs_unmerged(merged, unmerged, tok, prompts, n=8) -> dict:
    errs = []
    for p in prompts[:n]:
        x = torch.tensor([KD.chat_ids(tok, p["text"])], device=merged.device)
        a = merged(input_ids=x).logits.float()
        b = unmerged(input_ids=x).logits.float()
        errs.append({"max_abs": (a - b).abs().max().item(), "argmax_agree": float((a.argmax(-1) == b.argmax(-1)).float().mean())})
    return {"max_abs_logit_err": max(e["max_abs"] for e in errs), "mean_argmax_agreement": float(np.mean([e["argmax_agree"] for e in errs]))}
