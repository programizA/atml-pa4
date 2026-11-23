import sys, time; sys.path.insert(0, "src")
from pa4 import t3_spec as SP
t = time.time()
for g in (1, 2):
    r = SP.toy_chi2(100_000, gamma=g); print("correct  gamma", g, "chi2", round(r["chi2"], 2), "p", round(r["p_value"], 4), "accept", round(r["acceptance_rate"], 3), round(time.time() - t), "s")
    assert not r["reject_at_0.01"]
r = SP.toy_chi2(100_000, gamma=2, wrong_residual=True); print("WRONG residual chi2", round(r["chi2"], 1), "p", r["p_value"]); assert r["reject_at_0.01"]
r = SP.toy_chi2(100_000, sampler="target"); print("target-only chi2", round(r["chi2"], 2), "p", round(r["p_value"], 4)); assert not r["reject_at_0.01"]
print("TOY OK", round(time.time() - t), "s")
