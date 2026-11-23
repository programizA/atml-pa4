"""Task 1 quality evaluation: perplexity on fixed windows and zero-shot HellaSwag.

Every compressed model is evaluated with exactly these functions so that all
conditions see the same contexts and the same scored tokens.
"""
from __future__ import annotations

import math
import re

import numpy as np
import torch
import torch.nn.functional as F

from .common import DATA_ROOT, read_jsonl

PUB = DATA_ROOT / "data" / "public_locked"


def load_windows(name: str) -> list[dict]:
    """name in {'wikitext2_test_windows', 'c4_validation_windows'}."""
    return read_jsonl(PUB / f"{name}_locked.jsonl.gz")


def load_calibration(name: str = "c4_calibration") -> torch.Tensor:
    """Returns a LongTensor [N, 512] of calibration (or 'c4_development') token windows."""
    rows = read_jsonl(PUB / f"{name}_locked.jsonl.gz")
    return torch.tensor([r["token_ids"] for r in rows], dtype=torch.long), [r["source_row"] for r in rows]


@torch.no_grad()
def window_nll(model, windows: list[dict], batch_size: int = 4, device=None) -> dict:
    """Summed next-token NLL per window.

    Each window holds n+1 tokens and scores the n targets token_ids[1:], so the
    first token of every independent sequence is context only (never scored).
    Windows are right-padded inside a batch; padded positions are ignored.
    """
    device = device or next(model.parameters()).device
    model.eval()
    sums, counts = [], []
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        L = max(len(w["token_ids"]) for w in chunk)
        ids = torch.zeros(len(chunk), L, dtype=torch.long)
        att = torch.zeros(len(chunk), L, dtype=torch.long)
        for j, w in enumerate(chunk):
            t = torch.tensor(w["token_ids"])
            ids[j, :len(t)] = t
            att[j, :len(t)] = 1
        ids, att = ids.to(device), att.to(device)
        logits = model(input_ids=ids, attention_mask=att).logits
        for j, w in enumerate(chunk):
            n = len(w["token_ids"]) - 1
            assert n == w["scored_tokens"]
            lp = F.cross_entropy(logits[j, :n].float(), ids[j, 1:n + 1], reduction="sum")
            sums.append(lp.item())
            counts.append(n)
        del logits
    N = int(sum(counts))
    mean = float(sum(sums) / N)
    return {"N": N, "mean_nll": mean, "ppl": math.exp(mean), "window_nll_sums": sums, "window_tokens": counts}


@torch.no_grad()
def dev_nll(model, tokens: torch.Tensor, batch_size: int = 4, device=None) -> float:
    """Mean token NLL on fixed [N,512] development sequences (first token not scored)."""
    device = device or next(model.parameters()).device
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(tokens), batch_size):
        x = tokens[i:i + batch_size].to(device)
        logits = model(input_ids=x).logits
        tot += F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), x[:, 1:].flatten(), reduction="sum").item()
        n += x[:, 1:].numel()
    return tot / n


# ----------------------------------------------------------------------------
# HellaSwag, following lm-evaluation-harness `hellaswag` (task version 1.0):
#   query   = preprocess(activity_label + ": " + ctx_a + " " + ctx_b.capitalize())
#   choices = [preprocess(e) for e in endings], continuation = " " + choice
#   acc      : argmax of summed continuation log-likelihood
#   acc_norm : argmax of loglik / len(choice) in characters
# ----------------------------------------------------------------------------
HELLASWAG_FORMAT = {
    "harness_task": "hellaswag", "harness_task_version": "1.0",
    "query": "preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize())",
    "continuation": "' ' + preprocess(ending)", "acc_norm": "loglik / len(preprocessed ending chars)",
    "fewshot": 0,
}


def _pre(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def load_hellaswag() -> list[dict]:
    rows = read_jsonl(PUB / "hellaswag_val_locked.jsonl.gz")
    rows.sort(key=lambda r: r["order"])
    out = []
    for r in rows:
        ex = r["example"]
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        out.append({"order": r["order"], "source_row_index": r["source_row_index"],
                    "query": _pre(ex["activity_label"] + ": " + ctx),
                    "choices": [_pre(e) for e in ex["endings"]], "label": int(ex["label"])})
    return out


def encode_hellaswag(tok, examples: list[dict]) -> list[dict]:
    """Context/continuation token split as in the harness: encode(context + cont)
    and take the tokens after encode(context)."""
    enc = []
    for ex in examples:
        ctx_ids = tok(ex["query"], add_special_tokens=False)["input_ids"]
        conts = []
        for c in ex["choices"]:
            whole = tok(ex["query"] + " " + c, add_special_tokens=False)["input_ids"]
            if whole[:len(ctx_ids)] == ctx_ids:
                conts.append(whole[len(ctx_ids):])
            else:  # rare boundary merge: fall back to separate encoding
                conts.append(tok(" " + c, add_special_tokens=False)["input_ids"])
        enc.append({"ctx": ctx_ids, "conts": conts})
    return enc


@torch.no_grad()
def hellaswag_scores(model, examples: list[dict], encoded: list[dict], device=None) -> dict:
    """Score all four endings of each example in one padded batch of 4."""
    device = device or next(model.parameters()).device
    model.eval()
    per = []
    for ex, e in zip(examples, encoded):
        seqs = [e["ctx"] + c for c in e["conts"]]
        L = max(len(s) for s in seqs)
        ids = torch.zeros(4, L, dtype=torch.long)
        att = torch.zeros(4, L, dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
        logp = torch.log_softmax(model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float(), -1)
        ll = []
        c0 = len(e["ctx"])
        for j, c in enumerate(e["conts"]):
            tgt = torch.tensor(c, device=device)
            ll.append(logp[j, c0 - 1:c0 - 1 + len(c)].gather(-1, tgt[:, None]).sum().item())
        lens = [len(c) for c in ex["choices"]]
        norm = [l / n for l, n in zip(ll, lens)]
        per.append({"order": ex["order"], "label": ex["label"], "loglik": ll, "char_len": lens,
                    "pred": int(np.argmax(ll)), "pred_norm": int(np.argmax(norm)),
                    "correct": int(np.argmax(ll) == ex["label"]), "correct_norm": int(np.argmax(norm) == ex["label"])})
    acc = float(np.mean([p["correct"] for p in per]))
    acc_n = float(np.mean([p["correct_norm"] for p in per]))
    return {"n": len(per), "acc": acc, "acc_norm": acc_n, "per_example": per}
