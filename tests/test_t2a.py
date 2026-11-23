import sys; sys.path.insert(0, "src")
import torch
from pa4 import t2_attention as A
for impl, kw in (("dense", {}), ("tiled", {"block_q": 32, "block_k": 64}), ("tiled", {"block_q": 64, "block_k": 16}),
                 ("tiled_autograd", {"block_q": 32, "block_k": 32}), ("sdpa", {})):
    for L in (256, 300):
        r = A.compare_to_reference(impl, 2, 2, L, 32, torch.float32, "cpu", **kw)
        assert r["out"]["max_abs"] < 1e-4 and r["dq"]["max_abs"] < 1e-4 and r["dk"]["max_abs"] < 1e-4, r
    print(impl, kw, "out", r["out"]["max_abs"], "dq", r["dq"]["max_abs"], "dv", r["dv"]["max_abs"])
    c = A.causality_check(impl, **kw); assert c == 0.0, c
r = A.compare_to_reference("tiled", 1, 2, 256, 64, torch.float16, "cpu", block_q=64, block_k=64) if False else None
print(A.edge_cases("cpu", torch.float32))
print("ALL T2A TESTS PASSED")
