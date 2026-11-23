"""Task 1 resource measurements: prefill latency (512 / 2048 tokens), 64-token
decode latency, and peak allocated GPU memory.

Important: pruned weights are zeros inside dense FP16 matrices and quantized
weights are dequantized back to FP16 ("fake quantization"). Both run the same
dense FP16 kernels as the baseline, so these timings are expected to match the
baseline. That is the point of measuring them: theoretical savings (fewer
nonzeros, fewer bits) are not realized without sparse / low-bit kernels.
"""
from __future__ import annotations

import torch

from .common import peak_mem, reset_peak, time_fn


@torch.no_grad()
def latency_suite(model, vocab_size: int, device=None, reps: int = 5, warmup: int = 2,
                  prefill_lens=(512, 2048), decode_prompt=512, decode_tokens=64, seed=6304) -> dict:
    device = device or next(model.parameters()).device
    model.eval()
    g = torch.Generator().manual_seed(seed)
    out = {"batch_size": 1, "dtype": str(next(model.parameters()).dtype)}
    for L in prefill_lens:
        ids = torch.randint(0, vocab_size, (1, L), generator=g).to(device)
        reset_peak()
        out[f"prefill_{L}"] = time_fn(lambda: model(input_ids=ids, use_cache=False), reps=reps, warmup=warmup)
        out[f"prefill_{L}"].update(peak_mem())
    ids = torch.randint(0, vocab_size, (1, decode_prompt), generator=g).to(device)
    fixed = torch.randint(0, vocab_size, (decode_tokens,), generator=g).to(device)

    def decode():
        # The prefill is outside the timed region; we time only the decode steps.
        o = model(input_ids=ids, use_cache=True)
        cache = o.past_key_values
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        import time
        t0 = time.perf_counter()
        for t in range(decode_tokens):
            o = model(input_ids=fixed[t:t + 1][None], past_key_values=cache, use_cache=True)
            cache = o.past_key_values
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000

    for _ in range(warmup):
        decode()
    reset_peak()
    times = [decode() for _ in range(reps)]
    import numpy as np
    out[f"decode_{decode_tokens}_after_{decode_prompt}"] = {
        "unit": "ms for all decode steps (prefill excluded)", "reps": reps, "mean": float(np.mean(times)),
        "std": float(np.std(times, ddof=1)), "per_token_ms": float(np.mean(times) / decode_tokens), "all": times,
        **peak_mem()}
    return out
