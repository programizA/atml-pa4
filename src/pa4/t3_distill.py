"""Task 3: forward-KL policy distillation of a LoRA draft (Qwen2.5-0.5B-Instruct)
towards the target/teacher (Qwen2.5-1.5B-Instruct).

Loss at every supervised response prefix h (full vocabulary, temperature 1):
    KL( p_teacher(. | h) || q_student(. | h) )
The two methods differ ONLY in where the prefixes h come from:
  off-policy : a frozen collection of teacher-generated responses
  on-policy  : fresh responses sampled from the current student checkpoint
Budget: 40,000 teacher-scored response tokens per run (30k math + 10k short),
one optimizer update per 256 scored tokens (exact: a response that crosses the
boundary is split, the rest is scored after the update).
"""
from __future__ import annotations

import json
import math
import random
import re
import time

import numpy as np
import torch

from .common import DATA_ROOT, read_jsonl, save_json, sync, write_jsonl

TEACHER_ID = "Qwen/Qwen2.5-1.5B-Instruct"
STUDENT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
QUOTA = {"math": 30_000, "short": 10_000}
CAP = {"math": 192, "short": 32}
TOKENS_PER_UPDATE = 256
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
LR, WD = 3e-4, 0.01


# ----------------------------------------------------------------------------
# Prompts (same chat format everywhere: default system prompt, user turn, generation prompt)
# ----------------------------------------------------------------------------
def chat_ids(tok, text: str) -> list[int]:
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)


def train_pool():
    gsm = read_jsonl(DATA_ROOT / "data" / "public_locked" / "gsm8k_train_locked.jsonl.gz")
    gsm.sort(key=lambda r: r["order"])
    short = read_jsonl(DATA_ROOT / "data" / "short_form" / "short_train.jsonl")
    return {"math": [{"id": f"GSM8K-train-{r['order']:04d}", "text": r["example"]["question"]} for r in gsm],
            "short": [{"id": r["id"], "text": r["input"], "family": r["family"]} for r in short]}


def eval_prompts():
    gsm = read_jsonl(DATA_ROOT / "data" / "public_locked" / "gsm8k_test_locked.jsonl.gz")
    gsm.sort(key=lambda r: r["order"])
    short = read_jsonl(DATA_ROOT / "data" / "short_form" / "short_test.jsonl")
    out = [{"id": f"GSM8K-{r['order']:04d}", "text": r["example"]["question"], "domain": "math", "split": "math",
            "answer": r["example"]["answer"].split("####")[-1].strip().replace(",", "")} for r in gsm]
    out += [{"id": r["id"], "text": r["input"], "domain": "short", "split": r["split"], "family": r["family"],
             "answer": r["answer"]} for r in short]
    return out


def check_no_overlap():
    tr = train_pool()
    ev = eval_prompts()
    tr_text = {x["text"] for v in tr.values() for x in v}
    assert not any(e["text"] in tr_text for e in ev), "train/eval prompt overlap"
    return True


# ----------------------------------------------------------------------------
# Answer checking for standalone quality
# ----------------------------------------------------------------------------
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def math_correct(text: str, gold: str):
    nums = NUM.findall(text.replace("$", ""))
    if not nums:
        return {"extracted": None, "correct": 0, "extractable": 0}
    pred = nums[-1].replace(",", "").rstrip(".")
    try:
        ok = abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        ok = False
    return {"extracted": pred, "correct": int(ok), "extractable": 1}


def short_correct(text: str, gold: str):
    t = text.strip()
    contains = gold.lower() in t.lower()
    exact_format = t.rstrip(".").strip() == gold
    return {"correct": int(contains), "format_compliant": int(exact_format)}


# ----------------------------------------------------------------------------
# Deterministic, seeded round-robin schedule within the two quota categories
# ----------------------------------------------------------------------------
class Schedule:
    def __init__(self, seed: int, pool: dict):
        self.perm = {c: random.Random(f"PA4-KD-v1:{seed}:{c}").sample(range(len(pool[c])), len(pool[c])) for c in pool}
        self.ptr = {c: 0 for c in pool}
        self.scored = {c: 0 for c in pool}
        self.seen = {}

    def done(self):
        return all(self.scored[c] >= QUOTA[c] for c in QUOTA)

    def next(self):
        """Category furthest behind its quota (ties -> math); next prompt in its permutation (cycled)."""
        c = min((c for c in QUOTA if self.scored[c] < QUOTA[c]), key=lambda c: (self.scored[c] / QUOTA[c], c != "math"))
        i = self.perm[c][self.ptr[c] % len(self.perm[c])]
        self.ptr[c] += 1
        occ = self.seen.get((c, i), 0)
        self.seen[(c, i)] = occ + 1
        return c, i, occ

    def remaining(self, c):
        return QUOTA[c] - self.scored[c]


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------
def eos_ids(tok):
    s = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    return {i for i in s if isinstance(i, int) and i >= 0}


def _trim(seq: list[int], eos: set, pad: int):
    out = []
    for t in seq:
        out.append(t)
        if t in eos:
            return out, "eos"
    while out and out[-1] == pad and pad not in eos:
        out.pop()
    return out, "cap"


@torch.no_grad()
def batch_generate(model, tok, prompts: list[list[int]], max_new: int, seed: int, temperature=1.0, do_sample=True):
    """Left-padded batched sampling (temperature 1, top-p 1, top-k disabled)."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    L = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), L), pad, dtype=torch.long)
    att = torch.zeros_like(ids)
    for j, p in enumerate(prompts):
        ids[j, L - len(p):] = torch.tensor(p)
        att[j, L - len(p):] = 1
    torch.manual_seed(seed)
    # Qwen2.5-Instruct ships generation_config.json with repetition_penalty=1.1 (plus T=0.7, top-p 0.8,
    # top-k 20). generate() applies those defaults silently unless overridden, so EVERY sampling knob is
    # set explicitly here: plain temperature-1 sampling from the model's own distribution.
    kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if do_sample else dict(do_sample=False)
    kw.update(repetition_penalty=1.0, no_repeat_ngram_size=0)
    out = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device), max_new_tokens=max_new,
                         pad_token_id=pad, **kw)
    eos = eos_ids(tok)
    return [_trim(o[L:].tolist(), eos, pad) for o in out]


def teacher_collection(teacher, tok, pool: dict, reps: dict, out_path, bs: int = 32, seed: int = 6304) -> dict:
    """Frozen off-policy collection: reps[c] teacher responses per training prompt."""
    t0 = time.perf_counter()
    coll = {}
    rows = []
    for c in pool:
        items = [(i, r) for r in range(reps[c]) for i in range(len(pool[c]))]
        for b in range(0, len(items), bs):
            chunk = items[b:b + bs]
            bseed = int(f"{seed}{['math', 'short'].index(c)}{b:06d}")
            gens = batch_generate(teacher, tok, [chat_ids(tok, pool[c][i]["text"]) for i, _ in chunk], CAP[c], bseed)
            for (i, r), (resp, why) in zip(chunk, gens):
                coll[(c, i, r)] = resp
                rows.append({"category": c, "prompt_index": i, "source_id": pool[c][i]["id"], "rollout": r,
                             "rollout_seed": bseed, "batch_position": chunk.index((i, r)), "response_ids": resp,
                             "termination": why, "length": len(resp)})
    sync()
    secs = time.perf_counter() - t0
    write_jsonl(out_path, rows)
    return {"collection": coll, "seconds": secs, "n": len(rows),
            "mean_len": {c: float(np.mean([r["length"] for r in rows if r["category"] == c])) for c in pool}}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def load_base(device="cuda"):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(STUDENT_ID, torch_dtype=torch.float16, attn_implementation="sdpa").to(device)


def load_student_lora(seed: int, device="cuda", base_factory=None):
    from peft import LoraConfig, get_peft_model
    base = (base_factory or load_base)(device)
    torch.manual_seed(seed)                                  # same LoRA init rule for both methods
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **LORA))   # adapters upcast to FP32 by PEFT
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32, (n, p.dtype)
    return model


def kl_sum(t_logp: torch.Tensor, s_logits: torch.Tensor) -> torch.Tensor:
    """Sum over positions of KL(p_T || q_S) over the full vocabulary. t_logp is FP32 log p_T."""
    s_logp = torch.log_softmax(s_logits.float(), -1)
    return (t_logp.exp() * (t_logp - s_logp)).sum()


def train(method: str, seed: int, teacher, tok, pool: dict, out_dir, collection: dict | None = None,
          reps: dict | None = None, device="cuda", log_every: int = 10, base_factory=None) -> dict:
    assert method in ("off_policy", "on_policy")
    out_dir.mkdir(parents=True, exist_ok=True)
    student = load_student_lora(seed, device, base_factory)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    sched = Schedule(seed, pool)
    eos = eos_ids(tok)
    cost = {"teacher_scoring_s": 0.0, "student_rollout_s": 0.0, "fwd_bwd_s": 0.0, "optimizer_s": 0.0}
    log, pres = [], []
    buf_tokens, buf_loss, n_updates, skipped = 0, 0.0, 0, 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    def do_update():
        nonlocal buf_tokens, buf_loss, n_updates, skipped
        t0 = time.perf_counter()
        scaler.unscale_(opt)                                   # unscale BEFORE clipping
        for p in params:
            if p.grad is not None:
                p.grad.div_(buf_tokens)                        # normalise KL by supervised tokens in this update
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        before = scaler.get_scale() if amp else 1.0
        scaler.step(opt)
        scaler.update()
        was_skipped = (scaler.get_scale() < before) if amp else False
        skipped += int(was_skipped)
        opt.zero_grad(set_to_none=True)
        sync()
        cost["optimizer_s"] += time.perf_counter() - t0
        n_updates += 1
        log.append({"update": n_updates, "tokens": buf_tokens, "kl_per_token": buf_loss / buf_tokens, "grad_norm": float(gn),
                    "lr": LR, "skipped": bool(was_skipped), "scale": before, "math_scored": sched.scored["math"],
                    "short_scored": sched.scored["short"], "elapsed_s": time.perf_counter() - t_start})
        if log_every and n_updates % log_every == 0:
            print(f"  [{method} s{seed}] update {n_updates} KL/tok {buf_loss / buf_tokens:.4f} "
                  f"math {sched.scored['math']}/{QUOTA['math']} short {sched.scored['short']}/{QUOTA['short']}", flush=True)
        buf_tokens, buf_loss = 0, 0.0

    k = 0
    while not sched.done():
        c, i, occ = sched.next()
        prompt = chat_ids(tok, pool[c][i]["text"])
        if method == "off_policy":
            r = occ % reps[c]
            resp = collection[(c, i, r)]
            rollout_seed = f"teacher_collection:{r}"
        else:
            student.eval()
            rs = int(f"{seed}{k:07d}") % (2**63)
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                (resp, _), = batch_generate(student, tok, [prompt], CAP[c], rs)
            sync()
            cost["student_rollout_s"] += time.perf_counter() - t0
            student.train()
            rollout_seed = rs
        why = "eos" if resp and resp[-1] in eos else "cap"
        n = min(len(resp), sched.remaining(c))                # quota reached mid-response -> score prefix only
        truncated = n < len(resp)
        if n == 0:
            k += 1
            continue
        seq = prompt + resp[:n]
        P = len(prompt)
        t0 = time.perf_counter()
        with torch.no_grad():
            tl = teacher(input_ids=torch.tensor([seq], device=device), logits_to_keep=n + 1).logits[0, :-1]
            t_logp = torch.log_softmax(tl.float(), -1)        # [n, V]
        sync()
        cost["teacher_scoring_s"] += time.perf_counter() - t0
        a = 0
        while a < n:                                          # split at exact 256-token update boundaries
            b = min(n, a + TOKENS_PER_UPDATE - buf_tokens)
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                sl = student(input_ids=torch.tensor([prompt + resp[:b]], device=device), logits_to_keep=(b - a) + 1).logits[0, :-1]
            loss = kl_sum(t_logp[a:b], sl)
            scaler.scale(loss).backward()
            sync()
            cost["fwd_bwd_s"] += time.perf_counter() - t0
            buf_tokens += b - a
            buf_loss += loss.item()
            sched.scored[c] += b - a
            a = b
            if buf_tokens == TOKENS_PER_UPDATE:
                do_update()
        pres.append({"k": k, "category": c, "source_id": pool[c][i]["id"], "occurrence": occ, "rollout_seed": rollout_seed,
                     "response_ids": resp, "termination": why, "scored_tokens": n, "truncated_by_quota": truncated,
                     "prompt_len": P})
        k += 1
    if buf_tokens > 0:
        do_update()                                           # short final update
    total = time.perf_counter() - t_start
    name = f"{method}_seed{seed}"
    student.save_pretrained(out_dir / f"adapter_{name}")
    write_jsonl(out_dir / f"{name}_presentations.jsonl.gz", pres)
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in student.parameters())
    meta = {"method": method, "seed": seed, "updates": n_updates, "skipped_updates": skipped, "presentations": len(pres),
            "scored": dict(sched.scored), "quota": QUOTA, "total_seconds": total, "cost": cost, "log": log,
            "adapter_params": n_trainable, "student_total_params": n_total,
            "peak_alloc_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
            "mean_response_len": {c: float(np.mean([p["response_ids"].__len__() for p in pres if p["category"] == c])) for c in QUOTA},
            "eos_rate": {c: float(np.mean([p["termination"] == "eos" for p in pres if p["category"] == c])) for c in QUOTA},
            "truncated_by_quota": sum(p["truncated_by_quota"] for p in pres)}
    save_json(out_dir / f"{name}.json", meta)
    del student, opt
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return meta


def merge_adapter(adapter_dir, device="cuda", base_factory=None):
    """Load a fresh FP16 0.5B backbone, attach the adapter, merge, return (merged, unmerged, seconds)."""
    from peft import PeftModel
    bf = base_factory or load_base
    t0 = time.perf_counter()
    base = bf(device)
    peft = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    load_s = time.perf_counter() - t0
    base2 = bf(device)
    t0 = time.perf_counter()
    merged = PeftModel.from_pretrained(base2, str(adapter_dir)).merge_and_unload().eval()
    sync()
    merge_s = time.perf_counter() - t0
    return merged, peft, {"load_s": load_s, "merge_s": merge_s}
