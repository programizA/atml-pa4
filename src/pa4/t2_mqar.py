"""Task 2B: multi-query associative recall (MQAR) with small Transformers.

Architecture (identical for every attention type; only the attention operator
changes): 2 pre-norm blocks, hidden 128, 4 heads of size 32, 4x GELU MLP,
learned token embeddings + fixed sinusoidal positions, vocabulary 256.

The model is trained as query-position classification: at each marked query
position it must output the value token paired with the queried key. We read
the logits of the 64 value IDs (128..191), so the label-space chance is 1/64.

Attention operators
  dense         causal softmax attention (all previous positions)
  window        causal sliding window, j in [i-63, i]
  dilated       heads 0,1: window of 64; heads 2,3: offsets {0,4,...,252}
  linear        causal ELU+1 linear attention (no softmax)
  global_window (B3 intervention) window of 64 plus the first G positions
"""
from __future__ import annotations

import math
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import DATA_ROOT, read_jsonl, save_json, seed_all

T = 256
VOCAB = 256
D, H, DH, LAYERS = 128, 4, 32, 2
W = 64
G_GLOBAL = 32
VAL_LO, VAL_HI = 128, 192
EVAL_STEPS = (500, 1000, 1500, 2000, 3000, 4500)
BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]


# ----------------------------------------------------------------------------
# Masks (True = may attend). Shape [H, T, T].
# ----------------------------------------------------------------------------
def build_mask(kind: str, T_: int = T, device="cpu", w: int = W, g: int = G_GLOBAL) -> torch.Tensor | None:
    if kind in ("dense", "linear"):
        return None
    i = torch.arange(T_, device=device)[:, None]
    j = torch.arange(T_, device=device)[None, :]
    causal = j <= i
    local = causal & (i - j < w)
    if kind == "window":
        return local[None].expand(H, T_, T_).clone()
    if kind == "dilated":
        dil = causal & ((i - j) % 4 == 0) & (i - j <= 252)
        return torch.stack([local, local, dil, dil])
    if kind == "global_window":
        return (local | (causal & (j < g)))[None].expand(H, T_, T_).clone()
    raise ValueError(kind)


def phi(x):
    return F.elu(x) + 1


def linear_attention_parallel(q, k, v, eps=1e-6):
    """Causal linear attention computed in 'parallel' (masked quadratic) form.
    Mathematically identical to the recurrent form below; used for training at
    T=256 because it is simple and fast there."""
    qf, kf = phi(q), phi(k)
    A = qf @ kf.transpose(-1, -2)
    A = A.masked_fill(~torch.ones(A.shape[-2:], dtype=torch.bool, device=A.device).tril(), 0.0)
    return (A @ v) / (A.sum(-1, keepdim=True) + eps)


def linear_attention_recurrent(q, k, v, eps=1e-6, chunk: int = 64):
    """Chunked recurrence with a persistent state S (dphi x dv) and z (dphi):
         S_t = S_{t-1} + phi(k_t) v_t^T,  z_t = z_{t-1} + phi(k_t),
         a_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps).
    Inside a chunk we use the parallel form; across chunks only S and z are carried,
    so memory does not grow with sequence length."""
    B_, H_, T_, d = q.shape
    qf, kf = phi(q), phi(k)
    S = q.new_zeros(B_, H_, d, v.shape[-1])
    z = q.new_zeros(B_, H_, d)
    out = torch.empty_like(v)
    tri = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    for s in range(0, T_, chunk):
        e = min(s + chunk, T_)
        qc, kc, vc = qf[:, :, s:e], kf[:, :, s:e], v[:, :, s:e]
        A = (qc @ kc.transpose(-1, -2)).masked_fill(~tri[: e - s, : e - s], 0.0)
        num = qc @ S + A @ vc
        den = (qc * z[:, :, None]).sum(-1) + A.sum(-1)
        out[:, :, s:e] = num / (den[..., None] + eps)
        S = S + kc.transpose(-1, -2) @ vc
        z = z + kc.sum(2)
    return out


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def sinusoidal(T_, d):
    pos = torch.arange(T_)[:, None].float()
    i = torch.arange(0, d, 2).float()
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T_, d)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)

    def forward(self, x, kind, mask):
        B_, T_, _ = x.shape
        q, k, v = self.qkv(x).view(B_, T_, 3, H, DH).permute(2, 0, 3, 1, 4)
        if kind == "linear":
            y = linear_attention_parallel(q, k, v)
        elif mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None])
        return self.out(y.transpose(1, 2).reshape(B_, T_, D))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = Attention()
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x, kind, mask):
        x = x + self.attn(self.ln1(x), kind, mask)
        return x + self.mlp(self.ln2(x))


class MQARNet(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(VOCAB, D)
        self.register_buffer("pos", sinusoidal(T, D), persistent=False)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.ln_f = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB)
        self._masks = {}

    def mask(self, kind, device):
        key = (kind, str(device))
        if key not in self._masks:
            self._masks[key] = build_mask(kind, T, device)
        return self._masks[key]

    def forward(self, tokens, kind: str | None = None):
        """kind overrides the trained attention type (test-time mask control)."""
        kind = kind or self.kind
        m = self.mask(kind, tokens.device)
        x = self.emb(tokens) + self.pos[: tokens.shape[1]]
        for b in self.blocks:
            x = b(x, kind, m)
        return self.head(self.ln_f(x))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _gen_import():
    p = str(DATA_ROOT / "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)
    import mqar_generator
    return mqar_generator


def _one(args):
    split, k, regime, idx = args
    g = _gen_import()
    ex = g.make_example(split, k, regime, idx)
    return ex["tokens"], ex["query_positions"], ex["answer_ids"], ex["distances"]


def stream_offset(seed: int) -> int:
    """Each training seed reads a disjoint slice of the deterministic train stream."""
    return (seed - 6304) * 10_000_000


def training_stream(k: int, regime: str, seed: int, n: int, cache_dir: Path, workers: int = 4) -> dict:
    """Pre-generate n training examples with the supplied generator (train split)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"train_K{k}_{regime}_seed{seed}_n{n}.npz"
    if f.exists():
        z = np.load(f)
        return {a: z[a] for a in z.files}
    g = _gen_import()
    g.make_example("train", k, "mixed", 0)  # invariant check runs inside make_example (validate)
    args = [("train", k, regime, stream_offset(seed) + i) for i in range(n)]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            rows = pool.map(_one, args, chunksize=512)
    else:
        rows = [_one(a) for a in args]
    out = {"tokens": np.array([r[0] for r in rows], dtype=np.uint8), "qpos": np.array([r[1] for r in rows], dtype=np.int16),
           "ans": np.array([r[2] for r in rows], dtype=np.uint8), "dist": np.array([r[3] for r in rows], dtype=np.int16),
           "first_index": np.array(stream_offset(seed))}
    np.savez_compressed(f, **out)
    return out


def load_frozen(split: str) -> dict:
    """Frozen dev/test records grouped by (K, regime)."""
    rows = read_jsonl(DATA_ROOT / "data" / "mqar" / f"mqar_{'development' if split == 'dev' else 'test'}.jsonl.gz")
    out = {}
    for r in rows:
        out.setdefault((r["K"], r["regime"]), []).append(r)
    res = {}
    for key, rs in out.items():
        res[key] = {"tokens": np.array([r["tokens"] for r in rs], dtype=np.uint8),
                    "qpos": np.array([r["query_positions"] for r in rs], dtype=np.int16),
                    "ans": np.array([r["answer_ids"] for r in rs], dtype=np.uint8),
                    "dist": np.array([r["distances"] for r in rs], dtype=np.int16),
                    "src": np.array([r["source_positions"] for r in rs], dtype=np.int16),
                    "ids": [r["id"] for r in rs]}
    return res


# ----------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------
def query_loss(logits, qpos, ans):
    """Cross-entropy at the query positions only, over the 64 value IDs."""
    idx = qpos.long()
    sel = logits.gather(1, idx[..., None].expand(-1, -1, logits.shape[-1]))[..., VAL_LO:VAL_HI]
    target = ans.long() - VAL_LO
    return F.cross_entropy(sel.reshape(-1, VAL_HI - VAL_LO), target.reshape(-1)), sel, target


def lr_at(step, total, peak, warmup=200, final_frac=0.15):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (1 - (1 - final_frac) * (step - warmup) / max(1, total - warmup))


@torch.no_grad()
def evaluate(model, data: dict, kind=None, device="cuda", bs=256) -> dict:
    """Per-query correctness and distances for one (K, regime) set."""
    model.eval()
    correct, losses = [], []
    for i in range(0, len(data["tokens"]), bs):
        tok = torch.as_tensor(data["tokens"][i:i + bs], device=device).long()
        qp = torch.as_tensor(data["qpos"][i:i + bs], device=device)
        an = torch.as_tensor(data["ans"][i:i + bs], device=device)
        logits = model(tok, kind)
        loss, sel, tgt = query_loss(logits, qp, an)
        correct.append((sel.argmax(-1) == tgt).cpu().numpy())
        losses.append(loss.item() * tok.shape[0])
    c = np.concatenate(correct)
    model.train()
    return {"acc": float(c.mean()), "loss": float(sum(losses) / len(data["tokens"])), "correct": c}


def binned(correct: np.ndarray, dist: np.ndarray) -> dict:
    out = {}
    for lo, hi in BINS:
        m = (dist >= lo) & (dist < hi)
        out[f"[{lo},{hi})"] = {"acc": float(correct[m].mean()) if m.any() else None, "n": int(m.sum())}
    return out


def train_run(kind: str, k: int, regime: str, seed: int, out_dir: Path, dev_sets: dict, device="cuda",
              steps: int = 4500, bs: int = 32, lr: float = 8e-4, wd: float = 0.01, cache_dir: Path | None = None,
              workers: int = 4, log_every: int = 10) -> dict:
    name = f"{kind}_{regime}_K{k}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = training_stream(k, regime, seed, steps * bs, cache_dir or out_dir / "cache", workers)
    seed_all(seed)
    model = MQARNet(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    curve, dev_curve = [], []
    run_loss, run_n = 0.0, 0
    t_train = 0.0
    for step in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step, steps, lr)
        sl = slice(step * bs, (step + 1) * bs)
        tok = torch.as_tensor(data["tokens"][sl], device=device).long()
        qp = torch.as_tensor(data["qpos"][sl], device=device)
        an = torch.as_tensor(data["ans"][sl], device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss, _, _ = query_loss(model(tok), qp, an)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        t_train += time.perf_counter() - t0
        run_loss += loss.item(); run_n += 1
        if (step + 1) % log_every == 0:
            curve.append({"step": step + 1, "loss": run_loss / run_n, "lr": opt.param_groups[0]["lr"], "grad_norm": float(gn)})
            run_loss, run_n = 0.0, 0
        if step + 1 in EVAL_STEPS:
            rec = {"step": step + 1}
            for (kk, rg), ds in dev_sets.items():
                r = evaluate(model, ds, device=device)
                rec[f"K{kk}_{rg}"] = r["acc"]
                rec[f"K{kk}_{rg}_loss"] = r["loss"]
            dev_curve.append(rec)
    torch.save(model.state_dict(), out_dir / f"{name}.pt")
    meta = {"name": name, "kind": kind, "K": k, "regime": regime, "seed": seed, "steps": steps, "batch": bs, "lr": lr,
            "weight_decay": wd, "params": n_params(model), "train_seconds": t_train, "ms_per_step": 1000 * t_train / steps,
            "train_stream_first_index": int(data["first_index"]), "curve": curve, "dev_curve": dev_curve,
            "final_train_loss": curve[-1]["loss"] if curve else None}
    save_json(out_dir / f"{name}.json", meta)
    return meta


def test_run(model, test_sets: dict, kind=None, device="cuda") -> dict:
    """Evaluate on every (K, regime) test set; returns accuracies + distance bins."""
    res = {}
    for (k, rg), ds in sorted(test_sets.items()):
        r = evaluate(model, ds, kind=kind, device=device)
        d = ds["dist"].reshape(-1)
        c = r["correct"].reshape(-1)
        res[f"K{k}_{rg}"] = {"acc": r["acc"], "loss": r["loss"], "bins": binned(c, d), "n_queries": int(c.size),
                             "chance_label_space": 1 / 64, "chance_present_values": 1 / k}
        res[f"K{k}_{rg}"]["_correct"] = c
        res[f"K{k}_{rg}"]["_dist"] = d
    return res


# ----------------------------------------------------------------------------
# Resource accounting
# ----------------------------------------------------------------------------
def candidate_positions(kind: str, T_: int = T) -> dict:
    """Number of key/value positions each query may read, per head (averaged), and
    the theoretical attended pairs per head per sequence."""
    if kind == "linear":
        return {"pairs_per_head": None, "mean_positions_per_query": None,
                "state_floats_per_head": DH * DH + DH, "note": "fixed-size state; positions not attended individually"}
    m = build_mask(kind, T_) if kind != "dense" else torch.ones(H, T_, T_, dtype=torch.bool).tril()
    per_head = m.sum((1, 2)).tolist()
    return {"pairs_per_head": per_head, "mean_pairs_per_head": float(np.mean(per_head)),
            "mean_positions_per_query": float(np.mean(per_head) / T_),
            "max_positions_per_query": int(m.sum(-1).max().item())}


def state_bytes(kind: str, T_: int, dtype_bytes=4) -> dict:
    """Persistent per-layer decoding state (what must be kept to continue)."""
    if kind == "linear":
        return {"per_layer_bytes": H * (DH * DH + DH) * dtype_bytes, "grows_with_T": False}
    if kind == "window":
        return {"per_layer_bytes": H * min(T_, W) * 2 * DH * dtype_bytes, "grows_with_T": False}
    if kind == "global_window":
        return {"per_layer_bytes": H * min(T_, W + G_GLOBAL) * 2 * DH * dtype_bytes, "grows_with_T": False}
    if kind == "dilated":
        return {"per_layer_bytes": H * min(T_, 253) * 2 * DH * dtype_bytes, "grows_with_T": False,
                "note": "dilated heads need the last 253 positions (offsets up to 252)"}
    return {"per_layer_bytes": H * T_ * 2 * DH * dtype_bytes, "grows_with_T": True}


def forward_sweep(kind: str, T_: int, B_: int = 8, device="cuda", dtype=torch.float16, reps=10) -> dict:
    """Attention operator only, fixed random q/k/v (isolates kernel cost from learning)."""
    from .common import time_fn
    g = torch.Generator(device="cpu").manual_seed(6304 + T_)
    q, k, v = (torch.randn(B_, H, T_, DH, generator=g).to(device, dtype) for _ in range(3))
    impl_note = ""
    mask_bytes = 0
    if kind == "dense":
        fn = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
        impl_note = "SDPA is_causal"
    elif kind == "linear":
        fn = lambda: linear_attention_recurrent(q.float(), k.float(), v.float())
        impl_note = "chunked recurrence (chunk 64), FP32 state, no T x T tensor"
    else:
        try:
            m = build_mask(kind, T_, device)
        except RuntimeError:
            return {"kind": kind, "T": T_, "status": "OOM building mask"}
        mask_bytes = m.numel()
        fn = lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=m[None])
        impl_note = "explicit dense boolean mask with SDPA (correctness implementation, not a sparse kernel)"
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        with torch.no_grad():
            t = time_fn(fn, reps=reps, warmup=3)
        return {"kind": kind, "T": T_, "B": B_, "H": H, "d": DH, "dtype": str(dtype), "status": "ok", "ms": t,
                "peak_alloc_above_inputs_bytes": peak, "mask_bytes": mask_bytes, "impl": impl_note}
    except torch.cuda.OutOfMemoryError:
        return {"kind": kind, "T": T_, "status": "OOM", "impl": impl_note}
