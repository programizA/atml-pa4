import sys, math, copy
sys.path.insert(0, "src"); sys.path.insert(0, "tests")
import torch, numpy as np
from tiny import tiny_qwen
from pa4 import t1_compress as C

dev = "cpu"
m = tiny_qwen(layers=3, hidden=256, heads=4, kv=2, inter=512)  # head_dim 64, din multiple of 128
calib = torch.randint(0, 512, (16, 64))
acc = C.param_accounting(m); print(acc)
assert acc["tied_embedding_lm_head"]
snap = C.snapshot(m)

# packing roundtrip + analytic bytes
for b in (2, 3, 4, 8):
    W = torch.randn(33, 256)
    q, s, z, din = C.quantize_codes(W, b)
    P = C.pack_bits(q, b); assert torch.equal(C.unpack_bits(P, b, q.shape[1]), q)
    assert P.numel() == C.packed_matrix_bytes(33, 256, b)["payload"]
    err = (C.dequantize(q, s, z, din) - W).abs().max().item()
    step = ((W.view(33,2,128).amax(-1)-W.view(33,2,128).amin(-1))/(2**b-1)).max().item()
    assert err <= step * 0.51 + 1e-3, (b, err, step)
print("quantizer ok")

# uniform magnitude 50%: exact sparsity, per row
d = C.run_layerwise(m, calib, C.make_prune_fn("magnitude", 0.5), bs=8, device=dev)
rep = C.storage_report(m); print("mag50", rep["achieved_sparsity"]); assert abs(rep["achieved_sparsity"] - 0.5) < 1e-12
for _, _, lin in C.eligible(m):
    assert ((lin.weight == 0).sum(1) == lin.weight.shape[1] // 2).all()
C.restore(m, snap)

d = C.run_layerwise(m, calib, C.make_prune_fn("wanda", 0.75, diag_hist=True), bs=8, device=dev)
print("wanda75 err blocks", [round(b["block_rel_out_err"], 4) for b in d["blocks"]], d["blocks"][0]["proj"]["q_proj"])
C.restore(m, snap)
d = C.run_layerwise(m, calib, C.make_prune_fn("wanda24", 0.5), bs=8, device=dev)
assert abs(C.storage_report(m)["achieved_sparsity"] - 0.5) < 1e-12
for _, _, lin in C.eligible(m):
    assert ((lin.weight.view(lin.weight.shape[0], -1, 4) != 0).sum(-1) == 2).all()
C.restore(m, snap)

# P3 allocation exactness
st = C.dense_statistics(m, calib, device=dev); print("owl", st["owl_outlier_ratio"], "BI", st["block_influence"])
sizes = {(l, p): lin.weight.numel() for l, p, lin in C.eligible(m)}
N = sum(sizes.values())
for S in (0.5, 0.75):
    s_l = C.allocate_block_sparsity(st["owl_outlier_ratio"], S, 0.1)
    assert abs(s_l.mean() - S) < 1e-9 and s_l.min() >= 0.1 - 1e-12 and s_l.max() <= 0.85 + 1e-12, s_l
    counts = C.integer_counts(s_l, sizes, round(S * N))
    C.run_layerwise(m, calib, C.make_prune_fn("wanda", counts), bs=8, device=dev)
    z = sum(int((lin.weight == 0).sum()) for _, _, lin in C.eligible(m))
    assert z == round(S * N), (z, S * N)
    print("P3", S, s_l.round(3))
    C.restore(m, snap)

# RTN + AWQ
base_logits = m(calib[:2]).logits
for b in (4, 3):
    d = C.run_layerwise(m, calib, C.make_rtn_fn(lambda l, p: b), bs=8, device=dev)
    r1 = C.storage_report(m, d); C.restore(m, snap)
    units = {}
    d2 = C.run_layerwise(m, calib, C.make_awq_fn(lambda l, p: b, n_store=8, keep_units=units), bs=8, device=dev)
    r2 = C.storage_report(m, d2)
    print(b, "RTN err", np.mean([x["block_rel_out_err"] for x in d["blocks"]]), "AWQ err",
          np.mean([x["block_rel_out_err"] for x in d2["blocks"]]), "fold err", [x["fp_fold_rel_err"] for x in d2["blocks"]],
          "alpha", d2["blocks"][0]["alpha"])
    assert r1["packed_total_bytes"] == r2["packed_total_bytes"]
    assert all(x["fp_fold_rel_err"] < 1e-8 for x in d2["blocks"])
    print("bits/w", r2["nominal_bits_per_eligible_weight"], r2["effective_bits_per_eligible_weight"])
    # unit swap consistency: load all units into fresh model == AWQ model
    m2 = tiny_qwen(layers=3, hidden=256, heads=4, kv=2, inter=512); m2.load_state_dict(snap)
    for (l, u), t in units.items(): C.load_unit_(m2, l, t)
    assert torch.allclose(m2(calib[:2]).logits, m(calib[:2]).logits, atol=1e-5)
    C.restore(m, snap)

# knapsack
cost = {u: {2: 3.0 + i, 3: 1.0 + i / 3, 4: 0.3, 8: 0.0} for i, u in enumerate(range(6))}
nb = {u: {b: b * 100 for b in (2, 3, 4, 8)} for u in range(6)}
a = C.mckp_lagrange(cost, nb, 6 * 400); print("mckp", a, sum(nb[u][a[u]] for u in a))
print("ALL T1 TESTS PASSED")
