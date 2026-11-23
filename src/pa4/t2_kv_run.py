"""Task 2C orchestration: main matched-budget evaluation, C5 packing benchmark,
paired bootstrap and summary tables."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from transformers import DynamicCache

from . import t2_kv as KV
from .common import paired_bootstrap_mean_diff, peak_mem, reset_peak, save_json, sync, time_fn, write_jsonl

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def load_model(revision=None, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=revision, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").to(device).eval()
    return model, tok


def eos_set(tok):
    s = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0:
            s.add(i)
    return s


@torch.no_grad()
def run_all(model, tok, preps: list[dict], out_dir, methods=KV.METHODS, log_every=20) -> pd.DataFrame:
    cfg = model.config
    nl, nkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    d = cfg.hidden_size // cfg.num_attention_heads
    eos = eos_set(tok)
    rows = []
    for i, prep in enumerate(preps):
        S = prep["S"]
        reset_peak()
        cache = DynamicCache(config=cfg)
        sync(); t0 = time.perf_counter()
        KV.forward(model, prep["ctx"], cache, 0, 0)
        sync(); prefill_ms = (time.perf_counter() - t0) * 1000
        prefill_peak = peak_mem()["peak_allocated_bytes"]
        t0 = time.perf_counter()
        scores = KV.question_scores(model, cache, S, prep["suf"])
        sync(); score_ms = (time.perf_counter() - t0) * 1000
        budget = KV.bytes_formula(S, 4, nl, nkv, d)
        ref = None
        for m in methods:
            r = KV.run_method(model, tok, prep, m, cache, scores, budget, ref, eos)
            if m == "full":
                ref = r
            if m == "int4_kivi":
                assert r["ctx_bytes"] == budget, (r["ctx_bytes"], budget)   # real packed bytes == formula
            r.update({"context_prefill_ms": prefill_ms, "context_prefill_peak_alloc_bytes": prefill_peak,
                      "question_scoring_ms": score_ms if m in ("qa_evict", "hybrid_int2") else 0.0,
                      "fp16_ctx_bytes": 4 * d * nl * nkv * S})
            rows.append({k: v for k, v in r.items() if not k.startswith("_")})
        del cache, scores, ref
        if (i + 1) % log_every == 0:
            df = pd.DataFrame(rows)
            print(f"{i + 1}/{len(preps)} " + " ".join(f"{m}={df[df.method == m].correct.mean():.2f}" for m in methods), flush=True)
    df = pd.DataFrame(rows)
    write_jsonl(out_dir / "per_prompt_results.jsonl", rows)
    return df


def selection_examples(model, tok, preps, idxs, out_dir):
    """Aligned examples: evidence span, FP16-selected positions, generations."""
    cfg = model.config
    nl, nkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    d = cfg.hidden_size // cfg.num_attention_heads
    ex = []
    for i in idxs:
        prep = preps[i]
        S = prep["S"]
        cache = DynamicCache(config=cfg)
        KV.forward(model, prep["ctx"], cache, 0, 0)
        scores = KV.question_scores(model, cache, S, prep["suf"])
        budget = KV.bytes_formula(S, 4, nl, nkv, d)
        k_qa = budget // (nl * nkv * (4 * d + KV.IDX_BYTES))
        k_hy = KV.hybrid_k(S, budget, nl, nkv, d)
        sel_qa = [KV.select_positions(scores[l], S, k_qa).cpu().numpy() for l in range(nl)]
        sel_hy = [KV.select_positions(scores[l], S, k_hy).cpu().numpy() for l in range(nl)]
        ev = np.array(prep["evidence"])
        # token-selection mask summary: share of layers x heads keeping each evidence token
        keep_share_qa = [float(np.mean([e in s[h] for s in sel_qa for h in range(nkv)])) for e in ev]
        keep_share_hy = [float(np.mean([e in s[h] for s in sel_hy for h in range(nkv)])) for e in ev]
        k_sr = (budget - 16) // (nl * nkv * 4 * d)
        ex.append({"id": prep["id"], "S": S, "evidence_token_range": [int(ev.min()), int(ev.max())],
                   "evidence_text": tok.decode([prep["ctx"][e] for e in ev]),
                   "k_qa": int(k_qa), "k_hybrid_fp16": int(k_hy), "k_sink_recent": int(k_sr),
                   "sink_recent_keeps_evidence": bool((ev < KV.SINK).all() or (ev >= S - (k_sr - KV.SINK)).all()),
                   "qa_share_of_layer_heads_keeping_each_evidence_token": keep_share_qa,
                   "hybrid_share_of_layer_heads_keeping_each_evidence_token": keep_share_hy,
                   "layer0_head0_qa_selected_first_200": sel_qa[0][0][:200].tolist(),
                   "importance_layer_mean_over_heads": scores.float().mean((0, 1)).cpu().numpy()[::8].tolist()})
        del cache
    save_json(out_dir / "aligned_selection_examples.json", ex)
    return ex


def paired_tests(df: pd.DataFrame, n_boot: int = 2000) -> dict:
    piv = df.pivot_table(index="id", columns="method", values="correct")
    nll = df.pivot_table(index="id", columns="method", values="answer_nll_mean")
    pairs = [("sink_recent", "full"), ("qa_evict", "full"), ("int4_token", "full"), ("int4_kivi", "full"),
             ("hybrid_int2", "full"), ("qa_evict", "sink_recent"), ("int4_kivi", "int4_token"),
             ("hybrid_int2", "qa_evict"), ("hybrid_int2", "int4_kivi"), ("int4_kivi", "qa_evict")]
    out = {}
    for a, b in pairs:
        out[f"{a} - {b}"] = {"accuracy": paired_bootstrap_mean_diff(piv[a], piv[b], n_boot=n_boot),
                             "answer_nll": paired_bootstrap_mean_diff(nll[a], nll[b], n_boot=n_boot)}
    return out


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("method")
    t = pd.DataFrame({
        "exact_match": g.correct.mean(),
        "acc_given_ref_correct": df[df.ref_correct.fillna(df.correct) == 1].groupby("method").correct.mean(),
        "answer_nll": g.answer_nll_mean.mean(), "kl_post_prefill": g.kl_post_prefill.mean(),
        "kl_teacher_forced": g.kl_teacher_forced_mean.mean(), "evidence_retained": g.evidence_retained.mean() if "evidence_retained" in df else np.nan,
        "ctx_bytes_MB": g.ctx_bytes.mean() / 1e6, "frac_of_fp16": g.ctx_bytes_fraction_of_fp16.mean(),
        "frac_min": g.ctx_bytes_fraction_of_fp16.min(), "frac_max": g.ctx_bytes_fraction_of_fp16.max(),
        "budget_MB": g.budget.mean() / 1e6, "over_budget_prompts": g.apply(lambda x: int((x.ctx_bytes > x.budget).sum())),
        "scoring_ms": g.question_scoring_ms.mean(), "compress_ms": g.compress_ms.mean(), "ctx_prefill_ms": g.context_prefill_ms.mean(),
        "suffix_prefill_ms": g.suffix_prefill_ms.mean(), "decode_ms_per_tok": g.decode_ms_per_token.mean(),
        "peak_alloc_GB": g.peak_alloc_bytes.mean() / 1e9 if "peak_alloc_bytes" in df else np.nan,
        "live_bytes_end_MB": g.live_bytes_end.mean() / 1e6, "shared_decode_MB": g.shared_decode_component_bytes.mean() / 1e6})
    return t.loc[[m for m in KV.METHODS if m in t.index]]


# ----------------------------------------------------------------------------
# C5: packed-cache encode/decode and decode-step benchmark
# ----------------------------------------------------------------------------
@torch.no_grad()
def bench_packing(model, prep_by_len: dict, batches=(1, 8), reps=10, warmup=3) -> list[dict]:
    cfg = model.config
    nl, nkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    d = cfg.hidden_size // cfg.num_attention_heads
    out = []
    for L, prep in prep_by_len.items():
        base = DynamicCache(config=cfg)
        KV.forward(model, prep["ctx"][:L], base, 0, 0)
        L = base.get_seq_length()
        for B in batches:
            Ks = [base.layers[l].keys.expand(B, -1, -1, -1).contiguous() for l in range(nl)]
            Vs = [base.layers[l].values.expand(B, -1, -1, -1).contiguous() for l in range(nl)]
            nxt = torch.full((B, 1), prep["suf"][0], device=model.device)

            def step_fp16(Ks=Ks, Vs=Vs):
                c = DynamicCache(config=cfg)
                for l in range(nl):
                    c.update(Ks[l][:, :, :1], Vs[l][:, :, :1], l)
                    c.layers[l].keys, c.layers[l].values = Ks[l], Vs[l]
                sync(); t0 = time.perf_counter()
                model(input_ids=nxt, past_key_values=c, position_ids=torch.full((B, 1), L, device=model.device),
                      cache_position=torch.tensor([L], device=model.device), use_cache=True, logits_to_keep=1)
                sync()
                return (time.perf_counter() - t0) * 1000

            for _ in range(warmup):
                step_fp16()
            reset_peak()
            fp16_ms = [step_fp16() for _ in range(reps)]
            fp16_mem = peak_mem()
            fp16_bytes = 4 * d * nl * nkv * L * B
            rec = {"L": L, "B": B, "fp16_bytes": fp16_bytes, "fp16_decode_step_ms": _stats(fp16_ms), "fp16_peak": fp16_mem}
            for b, layout in ((4, "token"), (4, "kivi"), (2, "kivi")):
                packed, nbytes = KV.pack_cache(Ks, Vs, b, layout)
                assert nbytes == B * KV.bytes_formula(L, b, nl, nkv, d)
                pack_t = time_fn(lambda: KV.pack_cache(Ks, Vs, b, layout), reps=reps, warmup=warmup)
                unpack_t = time_fn(lambda: KV.unpack_cache(packed, b, layout, nkv, d), reps=reps, warmup=warmup)
                Ku, Vu = KV.unpack_cache(packed, b, layout, nkv, d)
                rel_k = float(torch.stack([(a - c).float().norm() / c.float().norm() for a, c in zip(Ku, Ks)]).mean())
                rel_v = float(torch.stack([(a - c).float().norm() / c.float().norm() for a, c in zip(Vu, Vs)]).mean())

                def step_unpack():
                    sync(); t0 = time.perf_counter()
                    Ku, Vu = KV.unpack_cache(packed, b, layout, nkv, d)
                    sync(); t1 = time.perf_counter()
                    ms = step_fp16(Ku, Vu)
                    return (t1 - t0) * 1000 + ms
                for _ in range(warmup):
                    step_unpack()
                reset_peak()
                um = [step_unpack() for _ in range(reps)]
                rec[f"int{b}_{layout}"] = {"serialized_bytes": nbytes, "ratio_to_fp16": nbytes / fp16_bytes,
                                           "pack_ms": pack_t, "unpack_ms": unpack_t,
                                           "decode_step_with_unpack_ms": _stats(um), "peak": peak_mem(),
                                           "rel_err_K": rel_k, "rel_err_V": rel_v}
                del packed, Ku, Vu
            out.append(rec)
            print(f"L={L} B={B} fp16 step {np.mean(fp16_ms):.2f} ms | " +
                  " | ".join(f"{k}: pack {v['pack_ms']['mean']:.1f} unpack {v['unpack_ms']['mean']:.1f} step {v['decode_step_with_unpack_ms']['mean']:.1f} ms"
                             for k, v in rec.items() if k.startswith("int")), flush=True)
            del Ks, Vs
            torch.cuda.empty_cache()
    return out


def _stats(x):
    return {"unit": "ms", "reps": len(x), "mean": float(np.mean(x)), "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, "all": x}


@torch.no_grad()
def reconstruction_errors(model, preps, n=12) -> pd.DataFrame:
    """Relative reconstruction error of K and V for each INT4 layout and INT2 KIVI."""
    cfg = model.config
    rows = []
    for prep in preps[:n]:
        c = DynamicCache(config=cfg)
        KV.forward(model, prep["ctx"], c, 0, 0)
        S = prep["S"]; m = (S // 64) * 64
        for b, layout in ((4, "token"), (4, "kivi"), (2, "kivi")):
            ek, ev = [], []
            for l in range(cfg.num_hidden_layers):
                K, V = KV.kv(c, l)
                Kh, Vh, _ = KV.quantize_block(K[0, :, :m], V[0, :, :m], b, layout)
                ek.append(((Kh - K[0, :, :m]).float().norm() / K[0, :, :m].float().norm()).item())
                ev.append(((Vh - V[0, :, :m]).float().norm() / V[0, :, :m].float().norm()).item())
            rows.append({"id": prep["id"], "S": S, "quant": f"int{b}_{layout}", "rel_err_K": float(np.mean(ek)),
                         "rel_err_V": float(np.mean(ev)), "rel_err_K_by_layer": ek, "rel_err_V_by_layer": ev})
    return pd.DataFrame(rows)
