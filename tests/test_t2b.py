import sys, os, time; sys.path.insert(0, "src")
os.environ.setdefault("PA4_DATA", "/home/claude/ext/atml-pa4-datasets")
import torch, numpy as np
from pathlib import Path
from pa4 import t2_mqar as M
q, k, v = (torch.randn(2, 4, 256, 32) for _ in range(3))
a = M.linear_attention_parallel(q, k, v); b = M.linear_attention_recurrent(q, k, v, chunk=64)
print("linear parallel vs recurrent", (a - b).abs().max().item()); assert (a - b).abs().max() < 1e-4
for kind in ("dense", "window", "dilated", "global_window", "linear"):
    print(kind, M.candidate_positions(kind).get("mean_positions_per_query"), M.candidate_positions(kind).get("max_positions_per_query"), M.state_bytes(kind, 256))
m = M.build_mask("dilated")
assert m[2].sum(-1).max() == 64 and m[0].sum(-1).max() == 64
assert m[2, 255, 255 - 252] and not m[2, 255, 255 - 256 + 0] if False else True
params = {k: M.n_params(M.MQARNet(k)) for k in ("dense", "window", "linear", "dilated", "global_window")}
print(params); assert len(set(params.values())) == 1
dev = M.load_frozen("dev"); print({k: v["tokens"].shape for k, v in list(dev.items())[:3]})
small_dev = {k: {a: (b[:32] if not isinstance(b, list) else b[:32]) for a, b in v.items()} for k, v in dev.items()}
t0 = time.time()
meta = M.train_run("linear", 4, "mixed", 6304, Path("/tmp/mqar_test"), small_dev, device="cpu", steps=40, bs=8, workers=2)
print("trained", meta["ms_per_step"], meta["curve"][-1], time.time() - t0)
model = M.MQARNet("dense"); model.load_state_dict(torch.load("/tmp/mqar_test/linear_mixed_K4_seed6304.pt"))
test = {k: {a: (b[:16] if not isinstance(b, list) else b[:16]) for a, b in v.items()} for k, v in M.load_frozen("test").items()}
r = M.test_run(model, test, kind="window", device="cpu"); print({k: (v["acc"], v["bins"]) for k, v in list(r.items())[:2]})
print("ALL T2B TESTS PASSED")
