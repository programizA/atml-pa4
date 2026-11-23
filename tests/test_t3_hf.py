import sys; sys.path.insert(0, "src"); sys.path.insert(0, "tests")
import torch
from tiny import tiny_qwen
from pa4 import t3_spec as SP
T = tiny_qwen(seed=1, layers=2, hidden=128, heads=4, kv=2, inter=256, vocab=300)
D = tiny_qwen(seed=2, layers=1, hidden=64, heads=2, kv=1, inter=128, vocab=300)
with torch.no_grad():  # make the draft a noisy copy-ish so acceptance is non-trivial: scale logits
    pass
prompt = list(range(5, 25))
g = torch.Generator().manual_seed(0)
# 1) identical draft -> every proposal accepted, bonus every full round
st = SP.speculative(SP.HFState(T), SP.HFState(T), prompt, 4, 23, set(), g, timed=False)
print("self-draft:", st.accepted, st.examined, st.bonus, len(st.out), st.rounds)
assert st.accepted == st.examined == st.proposed and len(st.out) == 23
# 2) different draft, cache consistency after many rollbacks
for gamma in (1, 2, 4):
    t, d = SP.HFState(T), SP.HFState(D)
    st = SP.speculative(t, d, prompt, gamma, 37, set(), g, timed=False)
    seq = prompt + st.out
    assert len(st.out) == 37 and t.tokens == seq[:len(t.tokens)] and d.tokens == seq[:len(d.tokens)]
    # feed the remainder and compare against a fresh forward over the full sequence
    for s, m in ((t, T), (d, D)):
        rest = seq[len(s.tokens):]
        lg = s.feed(rest)[-1]
        ref = m(torch.tensor([seq])).logits[0, -1].float()
        assert (lg - ref).abs().max() < 1e-4, (lg - ref).abs().max()
    print("gamma", gamma, "acc/exam", st.accepted, "/", st.examined, "rounds", st.rounds, "target passes/token", round(st.target_passes / len(st.out), 3), "draft passes", st.draft_passes)
# 3) EOS: make half the vocabulary EOS -> stop right after the first EOS
eos = set(range(150))
for gamma in (2, 4):
    st = SP.speculative(SP.HFState(T), SP.HFState(D), prompt, gamma, 30, eos, g, timed=False)
    assert st.eos and st.out[-1] in eos and all(x not in eos for x in st.out[:-1]), st.out
st = SP.target_only(SP.HFState(T), prompt, 30, eos, g, timed=False); assert st.eos and st.out[-1] in eos
# 4) one-token rounds and final truncation
st = SP.speculative(SP.HFState(T), SP.HFState(D), prompt, 4, 1, set(), g, timed=False); assert len(st.out) == 1 and st.proposed == 0
st = SP.speculative(SP.HFState(T), SP.HFState(D), prompt, 4, 6, set(), g, timed=False); assert len(st.out) == 6
print(st.as_dict()["t"], {k: v for k, v in st.as_dict().items() if k in ("n_out", "accepted_over_examined", "target_passes_per_token")})
m = SP.align_metrics(T(torch.tensor([prompt])).logits[0], D(torch.tensor([prompt])).logits[0])
assert abs((1 - m["tv"]) - m["exp_accept"]).max() < 1e-6
print("break-even", SP.break_even_alpha(4, 0.3, 1.1), "proj", SP.projected_speedup(0.7, 4, 0.3, 1.1))
print("HF SAMPLER TESTS PASSED")
