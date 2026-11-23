"""Task 1: pruning (magnitude, Wanda, non-uniform, 2:4) and weight-only
quantization (RTN, AWQ-style, mixed precision) for Qwen2.5-1.5B.

Big picture
-----------
All methods share one *layer-wise* driver (`run_layerwise`), the same recipe
used by the official Wanda and AWQ code:

  1. Push the 128 calibration sequences through the embedding and catch the
     hidden states that enter block 0.
  2. For block l: record statistics of the inputs of every eligible linear
     layer (hooks), compress the block, then run the *compressed* block to get
     the inputs of block l+1.  So block l+1 is calibrated on what it will
     really see after the earlier blocks were compressed.

Eligible projections: q,k,v,o,gate,up,down in every block. Embeddings, norms,
biases and the (tied) LM head stay FP16.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
# Linear layers that read the same input tensor share one statistics slot.
INPUT_GROUP = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
               "gate_proj": "gateup", "up_proj": "gateup", "down_proj": "down"}


def get_lin(layer, name):
    return getattr(layer.self_attn if name in ATTN else layer.mlp, name)


def eligible(model):
    """[(layer_idx, proj_name, module)] in a fixed order."""
    return [(l, p, get_lin(layer, p)) for l, layer in enumerate(model.model.layers) for p in PROJS]


def param_accounting(model) -> dict:
    """Unique parameter counts. Tied tensors (embedding == lm_head) are counted once."""
    seen, total = set(), 0
    for p in model.parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        total += p.numel()
    elig = sum(m.weight.numel() for _, _, m in eligible(model))
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    return {"unique_params": total, "eligible_weights": elig, "uncompressed_params": total - elig,
            "tied_embedding_lm_head": bool(tied), "n_eligible_matrices": len(eligible(model))}


def snapshot(model) -> dict:
    """CPU copy of every tensor that any method may modify (whole state dict)."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


@torch.no_grad()
def restore(model, snap: dict) -> None:
    model.load_state_dict(snap, strict=True)


# ----------------------------------------------------------------------------
# Layer-wise driver
# ----------------------------------------------------------------------------
class _Stop(Exception):
    pass


@torch.no_grad()
def capture_block_inputs(model, tokens: torch.Tensor, bs: int = 8, device=None):
    """Hidden states entering block 0, plus the kwargs (rotary cos/sin, mask)."""
    device = device or next(model.parameters()).device
    layers = model.model.layers
    store = {"x": [], "kw": None}

    def hook(mod, args, kwargs):
        store["x"].append(args[0] if args else kwargs["hidden_states"])
        if store["kw"] is None:
            store["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise _Stop

    h = layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for i in range(0, len(tokens), bs):
            try:
                model(input_ids=tokens[i:i + bs].to(device), use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
    kw = store["kw"]
    # Positions are identical for every sequence, so keep batch size 1 and let
    # broadcasting serve any batch size.
    if kw.get("position_embeddings") is not None:
        kw["position_embeddings"] = tuple(t[:1] for t in kw["position_embeddings"])
    for k in ("attention_mask", "position_ids"):
        if isinstance(kw.get(k), torch.Tensor):
            kw[k] = kw[k][:1]
    kw["use_cache"] = False
    kw["past_key_values"] = None
    return torch.cat(store["x"]), kw


@torch.no_grad()
def run_block(layer, x, kw, bs=8):
    outs = []
    for i in range(0, len(x), bs):
        o = layer(x[i:i + bs], **kw)
        outs.append(o[0] if isinstance(o, tuple) else o)
    return torch.cat(outs)


@torch.no_grad()
def collect_inputs(layer, x, kw, bs=8, n_store=16):
    """Run the (current) block on x with hooks on its 7 linear layers.

    Returns per input-group: sum of squares and sum of |x| per input feature over
    ALL tokens, the token count, and the raw inputs of the first `n_store`
    sequences (used for output-error measurement and the AWQ search)."""
    st = {g: {"sumsq": None, "sumabs": None, "n": 0, "X": []} for g in set(INPUT_GROUP.values())}
    hooks = []
    seen_batch = {"i": 0}
    for p in ["q_proj", "o_proj", "gate_proj", "down_proj"]:
        g = INPUT_GROUP[p]

        def mk(g):
            def hook(mod, args):
                a = args[0].detach()
                af = a.float().flatten(0, -2)
                s = st[g]
                s["sumsq"] = af.pow(2).sum(0) if s["sumsq"] is None else s["sumsq"] + af.pow(2).sum(0)
                s["sumabs"] = af.abs().sum(0) if s["sumabs"] is None else s["sumabs"] + af.abs().sum(0)
                s["n"] += af.shape[0]
                if seen_batch["i"] < n_store:
                    s["X"].append(a[: max(0, n_store - seen_batch["i"])].flatten(0, -2).clone())
            return hook
        hooks.append(get_lin(layer, p).register_forward_pre_hook(mk(g)))
    try:
        for i in range(0, len(x), bs):
            seen_batch["i"] = i
            layer(x[i:i + bs], **kw)
    finally:
        for h in hooks:
            h.remove()
    for g in st:
        st[g]["X"] = torch.cat(st[g]["X"]) if st[g]["X"] else None
        st[g]["norm"] = st[g]["sumsq"].sqrt()            # ||X_j||_2 used by Wanda
        st[g]["mean_abs"] = st[g]["sumabs"] / st[g]["n"]  # mean |X_j| used by AWQ
    return st


@torch.no_grad()
def rel_out_err(X, W, W_hat, chunk=4096) -> float:
    """||X W^T - X W_hat^T||_F^2 / ||X W^T||_F^2 on the stored calibration subset."""
    num = den = 0.0
    Wf, Wh = W.float(), W_hat.float()
    for i in range(0, len(X), chunk):
        xf = X[i:i + chunk].float()
        y = xf @ Wf.T
        num += (y - xf @ Wh.T).pow(2).sum().item()
        den += y.pow(2).sum().item()
    return num / max(den, 1e-30)


@torch.no_grad()
def run_layerwise(model, calib: torch.Tensor, block_fn, bs: int = 8, device=None, log_every=7) -> dict:
    """Generic sequential compression. block_fn(l, layer, x, kw) compresses block l
    in place and returns a dict of diagnostics."""
    device = device or next(model.parameters()).device
    t0 = time.perf_counter()
    x, kw = capture_block_inputs(model, calib, bs, device)
    diags = []
    for l, layer in enumerate(model.model.layers):
        dense_out = run_block(layer, x, kw, bs)
        d = block_fn(l, layer, x, kw) or {}
        out = run_block(layer, x, kw, bs)
        num = (out.float() - dense_out.float()).pow(2).sum().item()
        den = dense_out.float().pow(2).sum().item()
        d["layer"] = l
        d["block_rel_out_err"] = num / den
        diags.append(d)
        x = out
        del dense_out
        if log_every and (l + 1) % log_every == 0:
            print(f"  block {l + 1}/{len(model.model.layers)} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return {"blocks": diags, "seconds": time.perf_counter() - t0}


# ----------------------------------------------------------------------------
# Pruning
# ----------------------------------------------------------------------------
def row_counts_uniform(dout: int, din: int, s: float) -> torch.Tensor:
    k = round(s * din)
    return torch.full((dout,), k, dtype=torch.long)


def row_counts_from_total(dout: int, n_total: int) -> torch.Tensor:
    """Spread an exact number of zeros over rows: each row gets floor or ceil."""
    base, extra = divmod(int(n_total), dout)
    c = torch.full((dout,), base, dtype=torch.long)
    c[:extra] += 1
    return c


@torch.no_grad()
def prune_rows_(W: torch.Tensor, score: torch.Tensor, k_rows: torch.Tensor) -> torch.Tensor:
    """In place: in row r, zero the k_rows[r] weights with the smallest score."""
    order = torch.argsort(score.float(), dim=1, stable=True)          # ascending
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(W.shape[1], device=W.device).expand_as(order))
    mask = ranks < k_rows.to(W.device)[:, None]
    W[mask] = 0
    return mask


@torch.no_grad()
def prune_2of4_(W: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """In place: in every group of 4 consecutive input channels keep the top-2 scores."""
    dout, din = W.shape
    assert din % 4 == 0
    s = score.float().view(dout, din // 4, 4)
    keep = torch.zeros_like(s, dtype=torch.bool)
    keep.scatter_(2, s.topk(2, dim=2).indices, True)
    mask = ~keep.view(dout, din)
    W[mask] = 0
    return mask


def wanda_score(W, norm):
    return W.abs().float() * norm[None, :].float()


def make_prune_fn(method: str, counts: dict | float, n_store: int = 16, diag_hist: bool = False):
    """method in {'magnitude','wanda','wanda24'}.
    counts: a float sparsity (uniform per row) or dict {(l, proj): n_zero_total}."""
    def fn(l, layer, x, kw):
        st = collect_inputs(layer, x, kw, n_store=n_store)
        d = {"proj": {}}
        for p in PROJS:
            lin = get_lin(layer, p)
            W = lin.weight.data
            W0 = W.clone()
            g = st[INPUT_GROUP[p]]
            score = W.abs().float() if method == "magnitude" else wanda_score(W, g["norm"])
            if method == "wanda24":
                mask = prune_2of4_(W, score)
            else:
                k = row_counts_uniform(*W.shape, counts) if isinstance(counts, float) else \
                    row_counts_from_total(W.shape[0], counts[(l, p)])
                mask = prune_rows_(W, score, k)
            pd = {"zeros": int(mask.sum().item()), "numel": W.numel(),
                  "rel_out_err": rel_out_err(g["X"], W0, W)}
            if diag_hist and method == "wanda":  # RQ1: magnitude vs activation-aware ranking
                ws = wanda_score(W0, g["norm"]).flatten()
                ms = W0.abs().float().flatten()
                gen = torch.Generator(device="cpu").manual_seed(6304)
                idx = torch.randperm(ws.numel(), generator=gen)[:200000].to(ws.device)
                pd["spearman_mag_wanda"] = _spearman(ms[idx], ws[idx])
                mag_mask = prune_rows_(W0.clone(), W0.abs().float(), k)
                pd["wanda_mask_overlap_with_magnitude"] = float((mask & mag_mask).sum() / max(1, mask.sum()))
                pd["input_norm_cv"] = float(g["norm"].std() / g["norm"].mean())
            d["proj"][p] = pd
        return d
    return fn


def _spearman(a, b) -> float:
    ra = torch.argsort(torch.argsort(a)).float()
    rb = torch.argsort(torch.argsort(b)).float()
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


# ----------------------------------------------------------------------------
# Non-uniform allocation (P3)
# ----------------------------------------------------------------------------
def allocate_block_sparsity(sens: np.ndarray, target: float, lam: float,
                            lo: float = 0.10, hi: float = 0.85) -> np.ndarray:
    """Linear rank-free mapping: the most sensitive block gets target - lam, the
    least sensitive target + lam, then one common shift (found by bisection)
    restores the exact average under the [lo, hi] clip. All blocks hold the same
    number of eligible weights in Qwen2.5, so the mean of s_l is the budget."""
    z = (sens - sens.min()) / max(sens.max() - sens.min(), 1e-12)   # 0 = least sensitive
    base = target + lam * (1 - 2 * z)
    a, b = -1.0, 1.0
    for _ in range(200):
        m = (a + b) / 2
        if np.clip(base + m, lo, hi).mean() > target:
            b = m
        else:
            a = m
    return np.clip(base + (a + b) / 2, lo, hi)


def integer_counts(block_s: np.ndarray, sizes: dict, target_zeros: int) -> dict:
    """Turn per-block sparsities into exact integer zero counts per projection.
    sizes: {(l, p): numel}. Largest-remainder rounding so the total equals
    target_zeros exactly."""
    keys = list(sizes)
    want = np.array([block_s[l] * sizes[(l, p)] for (l, p) in keys])
    base = np.floor(want).astype(np.int64)
    rem = int(target_zeros - base.sum())
    order = np.argsort(-(want - base), kind="stable")
    base[order[:rem]] += 1 if rem > 0 else 0
    if rem < 0:
        base[order[::-1][:(-rem)]] -= 1
    out = {k: int(v) for k, v in zip(keys, base)}
    assert sum(out.values()) == target_zeros
    return out


@torch.no_grad()
def dense_statistics(model, calib: torch.Tensor, bs: int = 8, device=None, owl_M: float = 5.0) -> dict:
    """One pass of the *unchanged* model over calibration data. Returns, per block:
       - OWL layer-wise outlier ratio of Wanda scores (fraction of scores > M x mean
         score of its projection), pooled over the 7 projections,
       - ShortGPT block influence BI = 1 - E[cos(block input, block output)],
       - the per-feature input norms per projection (for isolated Wanda probes)."""
    device = device or next(model.parameters()).device
    norms, sumsq = {}, {}
    hooks = []
    bi = {l: [0.0, 0] for l in range(len(model.model.layers))}
    for l, layer in enumerate(model.model.layers):
        for p in ["q_proj", "o_proj", "gate_proj", "down_proj"]:
            def mk(l, g):
                def hook(mod, args):
                    a = args[0].detach().float().flatten(0, -2)
                    sumsq[(l, g)] = sumsq.get((l, g), 0) + a.pow(2).sum(0)
                return hook
            hooks.append(get_lin(layer, p).register_forward_pre_hook(mk(l, INPUT_GROUP[p])))

        def bhook(l):
            def hook(mod, args, kwargs, out):
                xin = (args[0] if args else kwargs["hidden_states"]).float()
                xo = (out[0] if isinstance(out, tuple) else out).float()
                c = torch.nn.functional.cosine_similarity(xin, xo, dim=-1)
                bi[l][0] += c.sum().item(); bi[l][1] += c.numel()
            return hook
        hooks.append(layer.register_forward_hook(bhook(l), with_kwargs=True))
    try:
        for i in range(0, len(calib), bs):
            model(input_ids=calib[i:i + bs].to(device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    owl, per_proj_owl = [], {}
    for l, layer in enumerate(model.model.layers):
        n_out = n_all = 0
        for p in PROJS:
            nrm = sumsq[(l, INPUT_GROUP[p])].sqrt()
            norms[(l, p)] = nrm.cpu()
            S = wanda_score(get_lin(layer, p).weight.data, nrm)
            o = (S > owl_M * S.mean()).sum().item()
            per_proj_owl[f"{l}.{p}"] = o / S.numel()
            n_out += o; n_all += S.numel()
        owl.append(n_out / n_all)
    return {"owl_outlier_ratio": np.array(owl), "block_influence": np.array([1 - s / n for s, n in bi.values()]),
            "per_proj_owl": per_proj_owl, "norms": norms, "owl_M": owl_M}


@torch.no_grad()
def isolated_block_wanda_(layer, norms_l: dict, s: float):
    """Prune one block with one-shot Wanda using dense-model input norms (probe)."""
    for p in PROJS:
        W = get_lin(layer, p).weight.data
        prune_rows_(W, wanda_score(W, norms_l[p].to(W.device)), row_counts_uniform(*W.shape, s))


# ----------------------------------------------------------------------------
# Quantization: group-wise asymmetric uniform quantizer
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class QConfig:
    """Conventions fixed across Q1/Q2/Q3.
    - groups of `group` consecutive input columns per output row
    - s = (wmax - wmin) / (2^b - 1) computed in FP32, stored as FP16 (2 bytes)
    - z = round(-wmin / s) clipped to [0, 2^b - 1], stored as uint8 (1 byte)
    - q = clip(round(w / s) + z, 0, 2^b - 1), round-half-to-even (torch.round)
    - dequant: w_hat = (q - z) * s_fp16
    - columns padded with zeros to a multiple of `group` (not needed for Qwen2.5)
    - payload bit-packed row-major, LSB first, each row padded to whole bytes."""
    group: int = 128
    scale_bytes: int = 2
    zero_bytes: int = 1


QCFG = QConfig()


@torch.no_grad()
def quantize_codes(W: torch.Tensor, b: int, cfg: QConfig = QCFG):
    dout, din = W.shape
    gs = cfg.group
    pad = (-din) % gs
    Wf = W.float()
    if pad:
        Wf = torch.nn.functional.pad(Wf, (0, pad))
    G = Wf.view(dout, -1, gs)
    wmin, wmax = G.amin(-1, keepdim=True), G.amax(-1, keepdim=True)
    qmax = 2 ** b - 1
    s = ((wmax - wmin) / qmax).clamp(min=1e-8)
    s = s.half().float()                               # what is actually stored
    z = torch.round(-wmin / s).clamp(0, qmax)
    q = (torch.round(G / s) + z).clamp(0, qmax)
    return q.to(torch.uint8).view(dout, -1), s.squeeze(-1).half(), z.squeeze(-1).to(torch.uint8), din


@torch.no_grad()
def dequantize(q, s, z, din, cfg: QConfig = QCFG):
    dout = q.shape[0]
    G = q.view(dout, -1, cfg.group).float()
    W = (G - z[..., None].float()) * s[..., None].float()
    return W.view(dout, -1)[:, :din]


@torch.no_grad()
def fake_quant(W, b, cfg: QConfig = QCFG):
    q, s, z, din = quantize_codes(W, b, cfg)
    return dequantize(q, s, z, din, cfg).to(W.dtype)


@torch.no_grad()
def pack_bits(q: torch.Tensor, b: int) -> torch.Tensor:
    """uint8 codes [rows, n] with values < 2^b -> bitstream uint8 [rows, ceil(n*b/8)]."""
    rows, n = q.shape
    shifts = torch.arange(b, device=q.device, dtype=torch.uint8)
    bits = ((q[..., None] >> shifts) & 1).view(rows, n * b)
    padb = (-bits.shape[1]) % 8
    if padb:
        bits = torch.nn.functional.pad(bits, (0, padb))
    bits = bits.view(rows, -1, 8).to(torch.int32)
    w = (1 << torch.arange(8, device=q.device, dtype=torch.int32))
    return (bits * w).sum(-1).to(torch.uint8)


@torch.no_grad()
def unpack_bits(packed: torch.Tensor, b: int, n: int) -> torch.Tensor:
    rows = packed.shape[0]
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = ((packed[..., None] >> shifts) & 1).view(rows, -1)[:, : n * b].view(rows, n, b).to(torch.int32)
    w = (1 << torch.arange(b, device=packed.device, dtype=torch.int32))
    return (bits * w).sum(-1).to(torch.uint8)


def packed_matrix_bytes(dout: int, din: int, b: int, cfg: QConfig = QCFG) -> dict:
    """Analytic packed size of one matrix (equals the real pack, verified in tests)."""
    ng = math.ceil(din / cfg.group)
    payload = dout * math.ceil(ng * cfg.group * b / 8)
    meta = dout * ng * (cfg.scale_bytes + cfg.zero_bytes)
    return {"payload": payload, "meta": meta, "total": payload + meta}


@torch.no_grad()
def quantize_store_(lin: nn.Linear, b: int, cfg: QConfig = QCFG, verify_pack: bool = True) -> dict:
    """Quantize a linear layer in place (weights replaced by their dequantized FP16
    values) and measure the real packed size by actually packing the codes."""
    q, s, z, din = quantize_codes(lin.weight.data, b, cfg)
    packed = pack_bits(q, b)
    if verify_pack:
        assert torch.equal(unpack_bits(packed, b, q.shape[1]), q), "pack/unpack mismatch"
    lin.weight.data.copy_(dequantize(q, s, z, din, cfg).to(lin.weight.dtype))
    payload = packed.numel()
    meta = s.numel() * cfg.scale_bytes + z.numel() * cfg.zero_bytes
    exp = packed_matrix_bytes(*lin.weight.shape, b, cfg)
    assert payload == exp["payload"] and meta == exp["meta"]
    return {"bits": b, "payload_bytes": payload, "meta_bytes": meta, "total_bytes": payload + meta}


# ----------------------------------------------------------------------------
# Q1: round-to-nearest (RTN) uniform
# ----------------------------------------------------------------------------
def make_rtn_fn(bits_of, n_store=16):
    """bits_of(l, proj) -> b."""
    def fn(l, layer, x, kw):
        st = collect_inputs(layer, x, kw, n_store=n_store)
        d = {"proj": {}}
        for p in PROJS:
            lin = get_lin(layer, p)
            W0 = lin.weight.data.clone()
            info = quantize_store_(lin, bits_of(l, p))
            info["rel_out_err"] = rel_out_err(st[INPUT_GROUP[p]]["X"], W0, lin.weight.data)
            d["proj"][p] = info
        return d
    return fn


# ----------------------------------------------------------------------------
# Q2: AWQ-style activation-aware scaling
# ----------------------------------------------------------------------------
AWQ_GRID = [round(0.1 * i, 2) for i in range(11)]   # alpha in {0, 0.1, ..., 1.0}


def _awq_scales(x_mean, alpha):
    s = x_mean.float().clamp(min=1e-4).pow(alpha)
    s = s / (s.max() * s.min()).sqrt()
    return s


@torch.no_grad()
def make_awq_fn(bits_of, n_store=16, grid=AWQ_GRID, keep_units: dict | None = None, verify_fp: bool = True):
    """AWQ-style block compression.

    Four scaling groups per block (the same as the AWQ/AutoAWQ Qwen2 recipe):
      G1 input_layernorm -> {q,k,v}     inspected through self_attn output
      G2 v_proj (rows)   -> {o}         inspected through o_proj output
      G3 post_attn_norm  -> {gate,up}   inspected through mlp output
      G4 up_proj (rows)  -> {down}      inspected through down_proj output
    For each group we try s = mean|x|^alpha (normalised), quantize W*diag(s),
    divide back by s, and keep the alpha with the lowest output MSE on the stored
    calibration subset. The winning 1/s is folded into the previous operator so the
    FP16 function is unchanged; then the scaled weights go through the Q1 quantizer.

    Qwen2.5 uses grouped-query attention (12 query heads, 2 KV heads), so one v_proj
    output channel feeds 6 o_proj input channels. We tie the o_proj scales across
    the 6 query heads that share a KV head; the fold into v_proj is then exact.
    Not reproduced from AWQ: the weight-clipping search and the fused W4A16 kernels.
    """
    def fn(l, layer, x, kw):
        st = collect_inputs(layer, x, kw, n_store=n_store)
        attn, mlp = layer.self_attn, layer.mlp
        cfg = layer.self_attn.config
        nH, nKV, hd = cfg.num_attention_heads, cfg.num_key_value_heads, attn.head_dim
        kw_attn = {k: v for k, v in kw.items() if k in ("position_embeddings", "attention_mask", "position_ids",
                                                         "cache_position")}
        n_tok = st["qkv"]["X"].shape[0]
        seq = n_tok // n_store
        # FP reference block output on the subset, to check exactness of folding.
        x_sub = x[:n_store]
        ref_block = run_block(layer, x_sub, kw)

        def attn_out(h):  # h: [n_store, seq, d]
            return attn(hidden_states=h, **kw_attn)[0]

        groups = [
            ("G1", ["q_proj", "k_proj", "v_proj"], "qkv",
             lambda: attn_out(st["qkv"]["X"].view(n_store, seq, -1))),
            ("G2", ["o_proj"], "o", lambda: attn.o_proj(st["o"]["X"])),
            ("G3", ["gate_proj", "up_proj"], "gateup", lambda: mlp(st["gateup"]["X"])),
            ("G4", ["down_proj"], "down", lambda: mlp.down_proj(st["down"]["X"])),
        ]
        d = {"proj": {}, "alpha": {}, "loss_by_alpha": {}}
        chosen = {}
        for gname, projs, ig, inspect in groups:
            lins = [get_lin(layer, p) for p in projs]
            W0 = [lin.weight.data.clone() for lin in lins]
            ref = inspect().float()
            xm = st[ig]["mean_abs"]
            if gname == "G2":   # tie across the query heads sharing one KV head
                xm = xm.view(nKV, nH // nKV, hd).mean(1)                 # [nKV, hd]
            losses = []
            for a in grid:
                s = _awq_scales(xm, a)
                s_full = s[:, None, :].expand(nKV, nH // nKV, hd).reshape(-1) if gname == "G2" else s
                for lin, w0, p in zip(lins, W0, projs):
                    lin.weight.data.copy_((fake_quant((w0.float() * s_full[None]).to(w0.dtype), bits_of(l, p)).float()
                                           / s_full[None]).to(w0.dtype))
                losses.append((inspect().float() - ref).pow(2).mean().item())
                for lin, w0 in zip(lins, W0):
                    lin.weight.data.copy_(w0)
            best = int(np.argmin(losses))
            d["alpha"][gname] = grid[best]
            d["loss_by_alpha"][gname] = losses
            s = _awq_scales(xm, grid[best])
            s_full = s[:, None, :].expand(nKV, nH // nKV, hd).reshape(-1) if gname == "G2" else s
            chosen[gname] = (s, s_full)
        # Per-projection calibration output error in ORIGINAL coordinates.
        for gname, projs, ig, _ in groups:
            s, s_full = chosen[gname]
            for p in projs:
                w0 = get_lin(layer, p).weight.data
                w_eff = (fake_quant((w0.float() * s_full[None]).to(w0.dtype), bits_of(l, p)).float() / s_full[None])
                d["proj"][p] = {"rel_out_err": rel_out_err(st[ig]["X"], w0, w_eff)}
        # Fold scales (FP, before rounding).
        dt = layer.input_layernorm.weight.dtype
        s1 = chosen["G1"][1]; layer.input_layernorm.weight.data.div_(s1.to(dt))
        for p in ["q_proj", "k_proj", "v_proj"]:
            get_lin(layer, p).weight.data.mul_(s1[None].to(dt))
        s2, s2f = chosen["G2"]
        v = attn.v_proj
        v.weight.data.div_(s2.reshape(-1)[:, None].to(v.weight.dtype))
        if v.bias is not None:
            v.bias.data.div_(s2.reshape(-1).to(v.bias.dtype))
        attn.o_proj.weight.data.mul_(s2f[None].to(dt))
        s3 = chosen["G3"][1]; layer.post_attention_layernorm.weight.data.div_(s3.to(dt))
        for p in ["gate_proj", "up_proj"]:
            get_lin(layer, p).weight.data.mul_(s3[None].to(dt))
        s4 = chosen["G4"][1]
        mlp.up_proj.weight.data.div_(s4[:, None].to(dt))
        mlp.down_proj.weight.data.mul_(s4[None].to(dt))
        if verify_fp:
            new = run_block(layer, x_sub, kw)
            d["fp_fold_rel_err"] = ((new.float() - ref_block.float()).pow(2).sum() / ref_block.float().pow(2).sum()).item()
        # Quantize with the Q1 quantizer.
        for p in PROJS:
            d["proj"][p].update(quantize_store_(get_lin(layer, p), bits_of(l, p)))
        if keep_units is not None:   # store unit tensors for mixed-precision probing
            keep_units[(l, "attn")] = {k: t.detach().cpu().clone() for k, t in {
                "input_layernorm.weight": layer.input_layernorm.weight.data,
                **{f"self_attn.{p}.weight": get_lin(layer, p).weight.data for p in ATTN},
                "self_attn.v_proj.bias": attn.v_proj.bias.data}.items()}
            keep_units[(l, "mlp")] = {k: t.detach().cpu().clone() for k, t in {
                "post_attention_layernorm.weight": layer.post_attention_layernorm.weight.data,
                **{f"mlp.{p}.weight": get_lin(layer, p).weight.data for p in MLP}}.items()}
        return d
    return fn


@torch.no_grad()
def load_unit_(model, l: int, unit_tensors: dict):
    layer = model.model.layers[l]
    for name, t in unit_tensors.items():
        mod = layer
        *path, leaf = name.split(".")
        for pth in path:
            mod = getattr(mod, pth)
        getattr(mod, leaf).data.copy_(t.to(getattr(mod, leaf).device))


def unit_bytes(model, unit: str, b: int, cfg: QConfig = QCFG) -> int:
    layer = model.model.layers[0]
    return sum(packed_matrix_bytes(*get_lin(layer, p).weight.shape, b, cfg)["total"] for p in (ATTN if unit == "attn" else MLP))


def mckp_lagrange(cost: dict, nbytes: dict, budget: int, bits=(2, 3, 4, 8)) -> dict:
    """Multiple-choice knapsack: pick one bit width per unit to minimise the summed
    sensitivity cost subject to total bytes <= budget.
    Step 1 (Lagrangian): give every byte a price lam; each unit picks the bit width
    minimising cost + lam * bytes; bisection finds the smallest affordable lam.
    Step 2 (greedy fill): spend leftover bytes on the upgrades with the best
    cost reduction per extra byte."""
    units = list(cost)

    def pick(lam):
        return {u: min(bits, key=lambda b: cost[u][b] + lam * nbytes[u][b]) for u in units}

    def total(a):
        return sum(nbytes[u][a[u]] for u in units)
    lo, hi = 0.0, 1.0
    while total(pick(hi)) > budget:
        hi *= 2
        if hi > 1e12:
            raise ValueError("budget infeasible")
    for _ in range(100):
        mid = (lo + hi) / 2
        if total(pick(mid)) > budget:
            lo = mid
        else:
            hi = mid
    a = pick(hi)
    while True:
        left = budget - total(a)
        best = None
        for u in units:
            for b in bits:
                if b <= a[u]:
                    continue
                extra = nbytes[u][b] - nbytes[u][a[u]]
                gain = cost[u][a[u]] - cost[u][b]
                if extra <= left and gain > 0 and (best is None or gain / extra > best[0]):
                    best = (gain / extra, u, b)
        if best is None:
            break
        a[best[1]] = best[2]
    assert total(a) <= budget
    return a


# ----------------------------------------------------------------------------
# Storage accounting
# ----------------------------------------------------------------------------
def storage_report(model, quant_diags: dict | None = None) -> dict:
    """Bytes for: dense FP16; unstructured sparse format (1 mask bit per eligible
    weight + 16 bits per nonzero, byte-aligned per matrix); packed quantized
    weights with metadata. Uncompressed parameters (embedding counted once, norms,
    biases) are FP16 in every case."""
    acc = param_accounting(model)
    unc = acc["uncompressed_params"] * 2
    nnz = numel = sparse_bytes = 0
    for _, _, m in eligible(model):
        z = int((m.weight.data != 0).sum().item())
        nnz += z
        numel += m.weight.numel()
        sparse_bytes += math.ceil(m.weight.numel() / 8) + 2 * z
    rep = {"uncompressed_fp16_bytes": unc, "eligible_numel": numel, "eligible_nonzeros": nnz,
           "achieved_sparsity": 1 - nnz / numel, "dense_fp16_total_bytes": unc + 2 * numel,
           "sparse_format_total_bytes": unc + sparse_bytes, "effective_nonzeros_total": nnz + acc["uncompressed_params"]}
    if quant_diags is not None:
        payload = sum(p["payload_bytes"] for b in quant_diags["blocks"] for p in b["proj"].values())
        meta = sum(p["meta_bytes"] for b in quant_diags["blocks"] for p in b["proj"].values())
        nbits = sum(p["bits"] * eligible_numel_of(model, b["layer"], name) for b in quant_diags["blocks"]
                    for name, p in b["proj"].items())
        rep.update({"packed_payload_bytes": payload, "packed_meta_bytes": meta,
                    "packed_eligible_bytes": payload + meta, "packed_total_bytes": unc + payload + meta,
                    "nominal_bits_per_eligible_weight": nbits / numel,
                    "effective_bits_per_eligible_weight": 8 * (payload + meta) / numel})
    return rep


def eligible_numel_of(model, l, p):
    return get_lin(model.model.layers[l], p).weight.numel()
