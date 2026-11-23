"""Task 3: exact speculative sampling (Leviathan et al. 2023).

Both models are wrapped in a tiny "language-model state" interface:
    state.feed(tokens) -> logits for the next token after each fed token
    state.crop(n)      -> keep only the first n cached tokens
    state.tokens       -> the token ids currently in the cache
so the SAME sampler code runs on a toy Markov chain (where the exact output
distribution is known) and on real Hugging Face models with KV caches.

One round with proposal length gamma
  1. draft proposes x_1..x_g, each sampled from q_i = draft distribution
  2. target scores [pending, x_1..x_g] in ONE forward pass -> p_1..p_{g+1}
  3. for i = 1..g: accept x_i with probability min(1, p_i(x_i) / q_i(x_i));
     on the first rejection, sample y from norm(max(0, p_i - q_i)) and stop
  4. if all g were accepted, sample a bonus token from p_{g+1}
  5. roll both caches back to the longest prefix that matches the emitted text
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .common import sync


# ----------------------------------------------------------------------------
# Model states
# ----------------------------------------------------------------------------
class HFState:
    def __init__(self, model):
        from transformers import DynamicCache
        self.model = model
        self.cache = DynamicCache(config=model.config)
        self.tokens: list[int] = []
        self.passes = 0

    @torch.no_grad()
    def feed(self, toks: list[int]) -> torch.Tensor | None:
        if not toks:
            return None
        n0, k = len(self.tokens), len(toks)
        dev = self.model.device
        out = self.model(input_ids=torch.tensor([toks], device=dev), past_key_values=self.cache,
                         position_ids=torch.arange(n0, n0 + k, device=dev)[None],
                         cache_position=torch.arange(n0, n0 + k, device=dev), use_cache=True)
        self.tokens.extend(toks)
        self.passes += 1
        return out.logits[0].float()

    def crop(self, n: int):
        self.cache.crop(n)
        del self.tokens[n:]


class MarkovState:
    """First-order Markov LM over a small vocabulary. probs[a] is the next-token
    distribution after token a (row BOS gives the first token)."""

    def __init__(self, probs: np.ndarray):
        self.logp = torch.log(torch.as_tensor(probs, dtype=torch.float64).clamp_min(0))
        self.tokens: list[int] = []
        self.passes = 0

    def feed(self, toks):
        if not toks:
            return None
        self.tokens.extend(toks)
        self.passes += 1
        return self.logp[torch.as_tensor(toks, dtype=torch.long)]

    def crop(self, n):
        del self.tokens[n:]


def _sync_state(state, seq: list[int]) -> list[int]:
    """Cache rollback/advance: keep the longest common prefix of the cached tokens
    and the true sequence, but never the final token (it must be fed next so that
    its logits are produced). Returns the tokens still to be fed."""
    lcp = 0
    for a, b in zip(state.tokens, seq):
        if a != b:
            break
        lcp += 1
    keep = min(lcp, len(seq) - 1)
    state.crop(keep)
    return seq[keep:]


# ----------------------------------------------------------------------------
# Sampling helpers
# ----------------------------------------------------------------------------
def probs_from_logits(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    return torch.softmax(logits.double() / temperature, -1)


def sample(p: torch.Tensor, gen: torch.Generator) -> int:
    return int(torch.multinomial(p, 1, generator=gen).item())


def uniform(gen: torch.Generator, device) -> float:
    return float(torch.rand((), generator=gen, device=device).item())


@dataclass
class GenStats:
    out: list = field(default_factory=list)
    rounds: int = 0
    proposed: int = 0
    examined: int = 0
    accepted: int = 0
    bonus: int = 0
    target_passes: int = 0
    draft_passes: int = 0
    eos: bool = False
    truncated: bool = False
    accepted_per_round: list = field(default_factory=list)
    t: dict = field(default_factory=lambda: {"prefill": 0.0, "draft": 0.0, "verify": 0.0, "accept": 0.0, "rollback": 0.0})

    def as_dict(self):
        d = {k: v for k, v in self.__dict__.items() if k not in ("out",)}
        d["n_out"] = len(self.out)
        d["mean_accepted_prefix_per_verification"] = float(np.mean(self.accepted_per_round)) if self.accepted_per_round else None
        d["accepted_over_examined"] = self.accepted / self.examined if self.examined else None
        d["accepted_over_proposed"] = self.accepted / self.proposed if self.proposed else None
        d["target_passes_per_token"] = self.target_passes / max(1, len(self.out))
        return d


class _T:
    def __init__(self, stats, key, timed):
        self.s, self.k, self.timed = stats, key, timed

    def __enter__(self):
        if self.timed:
            sync()
        self.t0 = time.perf_counter()

    def __exit__(self, *a):
        if self.timed:
            sync()
        self.s.t[self.k] += (time.perf_counter() - self.t0) * 1000


# ----------------------------------------------------------------------------
# Samplers
# ----------------------------------------------------------------------------
def target_only(target, prompt: list[int], max_new: int, eos: set, gen: torch.Generator,
                temperature: float = 1.0, timed: bool = True) -> GenStats:
    st = GenStats()
    dev = gen.device
    with _T(st, "prefill", timed):
        target.feed(prompt[:-1])
    last = prompt[-1]
    with _T(st, "verify", timed):          # here: ordinary decode steps
        while len(st.out) < max_new:
            p = probs_from_logits(target.feed([last])[-1], temperature)
            st.target_passes += 1
            last = sample(p.to(dev) if p.device != dev else p, gen)
            st.out.append(last)
            if last in eos:
                st.eos = True
                break
    st.truncated = not st.eos and len(st.out) >= max_new
    return st


def speculative(target, draft, prompt: list[int], gamma: int, max_new: int, eos: set, gen: torch.Generator,
                temperature: float = 1.0, timed: bool = True, wrong_residual: bool = False) -> GenStats:
    """Exact speculative sampling. wrong_residual=True replaces the positive
    residual by p (a deliberately INCORRECT sampler, used as a negative control)."""
    st = GenStats()
    dev = gen.device
    with _T(st, "prefill", timed):
        target.feed(prompt[:-1])
        draft.feed(prompt[:-1])
    t_pend, d_pend = [prompt[-1]], [prompt[-1]]
    while len(st.out) < max_new:
        g = min(gamma, max_new - len(st.out) - 1)      # never propose past the length cap
        props, qs = [], []
        with _T(st, "draft", timed):
            if g > 0:
                logits = draft.feed(d_pend)[-1]
                st.draft_passes += 1
                for i in range(g):
                    q = probs_from_logits(logits, temperature)
                    x = sample(q.to(dev) if q.device != dev else q, gen)
                    props.append(x); qs.append(q)
                    if x in eos or i + 1 == g:
                        break
                    logits = draft.feed([x])[-1]
                    st.draft_passes += 1
        with _T(st, "verify", timed):
            tl = target.feed(t_pend + props)
            st.target_passes += 1
        with _T(st, "accept", timed):
            base = len(t_pend) - 1
            new, acc, rejected = [], 0, False
            for i, x in enumerate(props):
                p = probs_from_logits(tl[base + i], temperature)
                q = qs[i]
                st.examined += 1
                ratio = (p[x] / q[x]).item() if q[x] > 0 else float("inf")
                if uniform(gen, dev) < min(1.0, ratio):
                    acc += 1
                    new.append(x)
                    if x in eos:
                        break
                else:
                    r = p.clone() if wrong_residual else (p - q.to(p.device)).clamp_min(0)
                    r = r / r.sum() if r.sum() > 0 else p
                    new.append(sample(r.to(dev) if r.device != dev else r, gen))
                    rejected = True
                    break
            if not rejected and (not new or new[-1] not in eos):
                pb = probs_from_logits(tl[base + len(props)], temperature)
                new.append(sample(pb.to(dev) if pb.device != dev else pb, gen))
                st.bonus += 1 if props else 0          # with no proposals this is a plain target step
        st.rounds += 1
        st.proposed += len(props)
        st.accepted += acc
        st.accepted_per_round.append(acc)
        for x in new:                                   # EOS / length truncation
            if len(st.out) >= max_new:
                break
            st.out.append(x)
            if x in eos:
                st.eos = True
                break
        if st.eos:
            break
        with _T(st, "rollback", timed):
            seq = prompt + st.out
            t_pend = _sync_state(target, seq)
            d_pend = _sync_state(draft, seq)
    st.truncated = not st.eos and len(st.out) >= max_new
    return st


# ----------------------------------------------------------------------------
# Toy Markov test with an exactly known joint distribution
# ----------------------------------------------------------------------------
BOS = 3
TOY_P = np.array([[0.70, 0.20, 0.10, 0.0], [0.15, 0.25, 0.60, 0.0], [0.30, 0.30, 0.40, 0.0], [0.50, 0.30, 0.20, 0.0]])
TOY_Q = np.array([[0.20, 0.30, 0.50, 0.0], [0.60, 0.20, 0.20, 0.0], [0.10, 0.80, 0.10, 0.0], [0.20, 0.20, 0.60, 0.0]])


def toy_joint(P, length=3):
    """Exact probability of each length-3 sequence under the Markov chain."""
    seqs, probs = [], []
    for a in range(3):
        for b in range(3):
            for c in range(3):
                seqs.append((a, b, c))
                probs.append(P[BOS, a] * P[a, b] * P[b, c])
    return seqs, np.array(probs)


def toy_chi2(n: int = 100_000, gamma: int = 2, seed: int = 6304, wrong_residual: bool = False, sampler="spec") -> dict:
    from scipy.stats import chisquare
    gen = torch.Generator().manual_seed(seed)
    seqs, p = toy_joint(TOY_P)
    index = {s: i for i, s in enumerate(seqs)}
    counts = np.zeros(len(seqs))
    acc = exam = 0
    for _ in range(n):
        if sampler == "spec":
            st = speculative(MarkovState(TOY_P), MarkovState(TOY_Q), [BOS], gamma, 3, set(), gen, timed=False,
                             wrong_residual=wrong_residual)
            acc += st.accepted; exam += st.examined
        else:
            st = target_only(MarkovState(TOY_P), [BOS], 3, set(), gen, timed=False)
        counts[index[tuple(st.out)]] += 1
    exp = n * p
    assert exp.min() >= 10
    chi = chisquare(counts, exp)
    return {"sampler": sampler, "gamma": gamma, "wrong_residual": wrong_residual, "n": n, "chi2": float(chi.statistic),
            "dof": len(seqs) - 1, "p_value": float(chi.pvalue), "reject_at_0.01": bool(chi.pvalue < 0.01),
            "min_expected": float(exp.min()), "acceptance_rate": acc / exam if exam else None,
            "joint": [{"seq": "".join(map(str, s)), "target_prob": float(pp), "empirical": float(c / n)}
                      for s, pp, c in zip(seqs, p, counts)]}


# ----------------------------------------------------------------------------
# Distribution-alignment metrics between target p and draft q (full vocabulary)
# ----------------------------------------------------------------------------
@torch.no_grad()
def align_metrics(tlogits: torch.Tensor, dlogits: torch.Tensor, temperature: float = 1.0) -> dict:
    """Per-position forward KL(p||q), reverse KL(q||p), TV, greedy agreement and
    expected one-token acceptance 1 - TV. Inputs [n, V]."""
    tlogits, dlogits = tlogits.detach(), dlogits.detach()
    lp = torch.log_softmax(tlogits.float() / temperature, -1)
    lq = torch.log_softmax(dlogits.float() / temperature, -1)
    p, q = lp.exp(), lq.exp()
    fkl = (p * (lp - lq)).sum(-1)
    rkl = (q * (lq - lp)).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    agree = (tlogits.argmax(-1) == dlogits.argmax(-1)).float()
    return {"fkl": fkl.cpu().numpy(), "rkl": rkl.cpu().numpy(), "tv": tv.cpu().numpy(), "greedy_agree": agree.cpu().numpy(),
            "exp_accept": (1 - tv).cpu().numpy()}


def projected_speedup(alpha: float, gamma: int, c: float, v: float) -> float:
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma: int, c: float, v: float):
    """Smallest alpha in [0,1] with 1 + sum_{j<=gamma} alpha^j > gamma*c + v (None if none)."""
    need = gamma * c + v
    if 1 + gamma <= need:
        return None
    lo, hi = 0.0, 1.0
    if 1 > need:
        return 0.0
    for _ in range(100):
        m = (lo + hi) / 2
        if 1 + sum(m ** j for j in range(1, gamma + 1)) > need:
            hi = m
        else:
            lo = m
    return hi
