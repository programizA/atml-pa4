"""Task 2A: three ways to compute the SAME causal attention.

  A1 dense_attention     builds the full L x L score matrix per head.
  A2 tiled_attention     walks over key/value tiles with an online softmax, so
                          only a (block_q x block_k) tile of scores exists at a
                          time. Custom backward recomputes tiles (FlashAttention
                          style) instead of storing them. Written in Python, so
                          it is a correctness reference, NOT a fused kernel.
     tiled_attention_autograd  same forward, but lets autograd store every tile
                          (shows why a hand-written backward matters).
  A3 sdpa                 torch.nn.functional.scaled_dot_product_attention.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .common import peak_mem, reset_peak, sync, time_fn


# ----------------------------------------------------------------------------
# A1: dense reference
# ----------------------------------------------------------------------------
def safe_softmax(s: torch.Tensor) -> torch.Tensor:
    """Softmax over the last dim that subtracts the row max (stable) and returns
    all zeros, not NaN, for a row whose entries are all -inf (fully masked)."""
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    e = torch.exp(s - m)
    return e / e.sum(-1, keepdim=True).clamp_min(torch.finfo(e.dtype).tiny)


def dense_attention(q, k, v, causal: bool = True, mask: torch.Tensor | None = None, upcast: bool = True):
    """q,k,v: [B,H,L,d]. mask: bool, True = may attend. Scores are formed in the
    input dtype; softmax in FP32 when upcast=True (like most real kernels)."""
    d = q.shape[-1]
    s = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(d))
    L, S = q.shape[-2], k.shape[-2]
    if causal:
        cm = torch.ones(L, S, dtype=torch.bool, device=q.device).tril(S - L)
        mask = cm if mask is None else (mask & cm)
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    p = safe_softmax(s.float() if upcast else s)
    return p.to(v.dtype) @ v


# ----------------------------------------------------------------------------
# A2: tiled online-softmax attention
# ----------------------------------------------------------------------------
def _tiled_forward(q, k, v, block_q: int, block_k: int, causal: bool, return_lse: bool = False):
    """Exact causal attention, tile by tile.

    For each query tile we keep three running quantities per query row:
      m  = largest score seen so far
      l  = sum of exp(score - m) seen so far   (softmax denominator)
      o  = sum of exp(score - m) * V_j          (unnormalised output)
    When a new key tile arrives with a bigger maximum m', the old l and o were
    computed relative to the old m, so we rescale them by exp(m - m') before
    adding the new tile. At the end, output = o / l. All accumulators are FP32.
    """
    B, H, L, d = q.shape
    S = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    out = torch.empty_like(q)
    lse = torch.empty(B, H, L, device=q.device, dtype=torch.float32)
    off = S - L  # query i sees keys j <= i + off (off = 0 for self-attention)
    for qs in range(0, L, block_q):
        qe = min(qs + block_q, L)
        qb = q[:, :, qs:qe].float() * scale
        m = torch.full((B, H, qe - qs), float("-inf"), device=q.device)
        l = torch.zeros(B, H, qe - qs, device=q.device)
        o = torch.zeros(B, H, qe - qs, d, device=q.device)
        kend = min(S, qe + off) if causal else S
        for ks in range(0, kend, block_k):
            ke = min(ks + block_k, kend)
            s = qb @ k[:, :, ks:ke].float().transpose(-1, -2)
            if causal and ke - 1 > qs + off:   # tile crosses the diagonal
                rows = torch.arange(qs, qe, device=q.device)[:, None] + off
                cols = torch.arange(ks, ke, device=q.device)[None, :]
                s = s.masked_fill(cols > rows, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1))
            m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
            alpha = torch.exp(m - m_safe)
            p = torch.exp(s - m_safe[..., None])
            l = alpha * l + p.sum(-1)
            o = alpha[..., None] * o + p @ v[:, :, ks:ke].float()
            m = m_new
        out[:, :, qs:qe] = (o / l.clamp_min(1e-30)[..., None]).to(q.dtype)
        lse[:, :, qs:qe] = m + torch.log(l.clamp_min(1e-30))
    return (out, lse) if return_lse else out


class _TiledAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, block_q, block_k, causal):
        out, lse = _tiled_forward(q, k, v, block_q, block_k, causal, return_lse=True)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.cfg = (block_q, block_k, causal)
        return out

    @staticmethod
    def backward(ctx, dout):
        """FlashAttention-style backward: recompute each score tile from Q, K and
        the saved log-sum-exp (lse), so P_ij = exp(s_ij - lse_i) is exact without
        storing P. With D_i = sum_d dO_id * O_id:
            dV += P^T dO,  dP = dO V^T,  dS = P * (dP - D),  dQ += dS K * scale,  dK += dS^T Q * scale."""
        q, k, v, out, lse = ctx.saved_tensors
        block_q, block_k, causal = ctx.cfg
        B, H, L, d = q.shape
        S = k.shape[-2]
        off = S - L
        scale = 1.0 / math.sqrt(d)
        dq = torch.zeros(B, H, L, d, device=q.device)
        dk = torch.zeros(B, H, S, d, device=q.device)
        dv = torch.zeros(B, H, S, d, device=q.device)
        D = (dout.float() * out.float()).sum(-1)
        for qs in range(0, L, block_q):
            qe = min(qs + block_q, L)
            qb = q[:, :, qs:qe].float()
            dob = dout[:, :, qs:qe].float()
            kend = min(S, qe + off) if causal else S
            for ks in range(0, kend, block_k):
                ke = min(ks + block_k, kend)
                kb, vb = k[:, :, ks:ke].float(), v[:, :, ks:ke].float()
                s = (qb @ kb.transpose(-1, -2)) * scale
                if causal and ke - 1 > qs + off:
                    rows = torch.arange(qs, qe, device=q.device)[:, None] + off
                    cols = torch.arange(ks, ke, device=q.device)[None, :]
                    s = s.masked_fill(cols > rows, float("-inf"))
                p = torch.exp(s - lse[:, :, qs:qe, None])
                dv[:, :, ks:ke] += p.transpose(-1, -2) @ dob
                dp = dob @ vb.transpose(-1, -2)
                ds = p * (dp - D[:, :, qs:qe, None])
                dq[:, :, qs:qe] += (ds @ kb) * scale
                dk[:, :, ks:ke] += (ds.transpose(-1, -2) @ qb) * scale
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None


def tiled_attention(q, k, v, block_q: int = 128, block_k: int = 128, causal: bool = True):
    return _TiledAttnFn.apply(q, k, v, block_q, block_k, causal)


def tiled_attention_autograd(q, k, v, block_q: int = 128, block_k: int = 128, causal: bool = True):
    return _tiled_forward(q, k, v, block_q, block_k, causal)


# ----------------------------------------------------------------------------
# A3: PyTorch SDPA and backend detection
# ----------------------------------------------------------------------------
def sdpa(q, k, v, causal: bool = True):
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def sdpa_backend_support(dtype, L=256, B=2, H=4, d=64, device="cuda") -> dict:
    """Try each SDPA backend explicitly; record success or the error text."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    q, k, v = (torch.randn(B, H, L, d, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
    res = {}
    for name in ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"]:
        be = getattr(SDPBackend, name, None)
        if be is None:
            res[name] = "not in this torch build"
            continue
        try:
            with sdpa_kernel([be]):
                o = sdpa(q, k, v)
                o.sum().backward()
            res[name] = "ok"
        except Exception as e:  # noqa: BLE001
            res[name] = f"unsupported: {str(e).splitlines()[0][:160]}"
    return res


def detect_dispatched_kernel(dtype, L=1024, B=2, H=4, d=64, device="cuda") -> dict:
    """Run default SDPA under the profiler and read the CUDA kernel names."""
    q, k, v = (torch.randn(B, H, L, d, device=device, dtype=dtype) for _ in range(3))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]) as prof:
        sdpa(q, k, v); sync()
    names = sorted({e.key for e in prof.key_averages() if any(t in e.key.lower() for t in
                    ("flash", "fmha", "efficient", "attention", "cudnn", "softmax", "bmm", "gemm"))})
    low = " ".join(names).lower()
    guess = ("flash" if "flash" in low else "efficient (mem-efficient / cutlass fmha)" if ("fmha" in low or "efficient" in low)
             else "cudnn" if "cudnn" in low else "math (unfused bmm+softmax)")
    return {"kernel_names": names[:25], "dispatched": guess}


# ----------------------------------------------------------------------------
# Correctness and benchmarks
# ----------------------------------------------------------------------------
IMPLS = {"dense": dense_attention, "tiled": tiled_attention, "tiled_autograd": tiled_attention_autograd, "sdpa": sdpa}


def make_qkv(B, H, L, d, dtype, device, seed=6304, scale=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    t = [(torch.randn(B, H, L, d, generator=g) * scale) for _ in range(4)]
    q, k, v, do = (x.to(device=device, dtype=dtype) for x in t)
    return q, k, v, do


def compare_to_reference(impl: str, B, H, L, d, dtype, device, **kw) -> dict:
    """Output and gradient error vs the dense FP32 reference on identical tensors."""
    q, k, v, do = make_qkv(B, H, L, d, torch.float32, device)
    qr, kr, vr = (x.clone().requires_grad_(True) for x in (q, k, v))
    ref = dense_attention(qr, kr, vr)
    ref.backward(do)
    qi, ki, vi = (x.to(dtype).clone().requires_grad_(True) for x in (q, k, v))
    out = IMPLS[impl](qi, ki, vi, **kw)
    out.backward(do.to(dtype))
    res = {"impl": impl, "dtype": str(dtype).split(".")[-1], "L": L, **{f"cfg_{a}": b for a, b in kw.items()}}

    def err(a, b):
        a, b = a.float(), b.float()
        return {"max_abs": (a - b).abs().max().item(), "rel_fro": ((a - b).norm() / b.norm()).item(),
                "finite": bool(torch.isfinite(a).all())}
    res["out"] = err(out, ref)
    for n, g, r in (("dq", qi.grad, qr.grad), ("dk", ki.grad, kr.grad), ("dv", vi.grad, vr.grad)):
        res[n] = err(g, r)
    return res


def causality_check(impl: str, L=256, t=100, device="cpu", dtype=torch.float32, **kw) -> float:
    """Change keys/values after position t; outputs at positions <= t must not move."""
    q, k, v, _ = make_qkv(1, 2, L, 32, dtype, device)
    o1 = IMPLS[impl](q, k, v, **kw)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, t + 1:] += 5 * torch.randn_like(k2[:, :, t + 1:])
    v2[:, :, t + 1:] += 5 * torch.randn_like(v2[:, :, t + 1:])
    o2 = IMPLS[impl](q, k2, v2, **kw)
    return (o1[:, :, :t + 1] - o2[:, :, :t + 1]).abs().max().item()


def edge_cases(device, dtype=torch.float16) -> dict:
    """(i) extreme scores: q,k scaled by 100 so q.k exceeds the FP16 range;
       (ii) a fully masked row with an explicit mask."""
    out = {}
    q, k, v, _ = make_qkv(1, 2, 128, 64, torch.float32, device, scale=100.0)
    ref = dense_attention(q.double(), k.double(), v.double()).float()
    for name, fn in (("dense_fp16_scores", lambda: dense_attention(q.to(dtype), k.to(dtype), v.to(dtype))),
                     ("tiled_fp16_inputs", lambda: tiled_attention(q.to(dtype), k.to(dtype), v.to(dtype))),
                     ("sdpa_fp16", lambda: sdpa(q.to(dtype), k.to(dtype), v.to(dtype)))):
        try:
            o = fn().float()
            out[f"extreme_scores/{name}"] = {"finite": bool(torch.isfinite(o).all()),
                                             "max_abs_err_vs_fp64": (o - ref).abs().nan_to_num(float("inf")).max().item()}
        except Exception as e:  # noqa: BLE001
            out[f"extreme_scores/{name}"] = {"error": str(e)[:120]}
    q, k, v, _ = make_qkv(1, 1, 8, 16, torch.float32, device)
    mask = torch.ones(8, 8, dtype=torch.bool, device=device)
    mask[3] = False
    o = dense_attention(q, k, v, causal=True, mask=mask)
    naive = torch.softmax((q @ k.transpose(-1, -2) / 4).masked_fill(~(mask & torch.ones_like(mask).tril()), float("-inf")), -1) @ v
    out["all_masked_row"] = {"safe_softmax_row_is_zero": bool((o[0, 0, 3] == 0).all()),
                             "naive_softmax_row_has_nan": bool(torch.isnan(naive[0, 0, 3]).any())}
    return out


def theoretical_storage(L, B=2, H=4, d=64, bq=128, bk=128, dtype_bytes=2) -> dict:
    return {"dense_scores_bytes": B * H * L * L * 4, "dense_probs_bytes": B * H * L * L * dtype_bytes,
            "tiled_tile_bytes": B * H * bq * bk * 4, "tiled_stats_bytes": B * H * L * 4 * 2,
            "inputs_qkv_bytes": 3 * B * H * L * d * dtype_bytes}


def benchmark(impl: str, B, H, L, d, dtype, device="cuda", reps=10, warmup=3, **kw) -> dict:
    """Forward-only (no grad) and forward+backward latency and peak memory.
    Peak memory is reported above the memory already held by the inputs."""
    res = {"impl": impl, "dtype": str(dtype).split(".")[-1], "L": L, "B": B, "H": H, "d": d, "reps": reps, **kw}
    fn = IMPLS[impl]
    try:
        q, k, v, do = make_qkv(B, H, L, d, dtype, device)
        q.requires_grad_(True); k.requires_grad_(True); v.requires_grad_(True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            fn(q, k, v, **kw)
        sync()
        res["fwd_peak_alloc_bytes"] = torch.cuda.max_memory_allocated() - base
        res["fwd_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()

        def fwd():
            with torch.no_grad():
                fn(q, k, v, **kw)
        res["fwd_ms"] = time_fn(fwd, reps=reps, warmup=warmup)

        def fwdbwd():
            q.grad = k.grad = v.grad = None
            fn(q, k, v, **kw).backward(do)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fwdbwd()
        sync()
        res["fwdbwd_peak_alloc_bytes"] = torch.cuda.max_memory_allocated() - base
        res["fwdbwd_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        res["fwdbwd_ms"] = time_fn(fwdbwd, reps=reps, warmup=warmup)
        res["status"] = "ok"
    except torch.cuda.OutOfMemoryError:
        res["status"] = "OOM"
    except RuntimeError as e:
        res["status"] = f"error: {str(e).splitlines()[0][:150]}"
    finally:
        torch.cuda.empty_cache()
    return res
