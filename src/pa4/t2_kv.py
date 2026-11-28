"""Task 2C: compressing the KV cache of Qwen2.5-1.5B-Instruct under one matched
byte budget (the size of a uniform INT4 channel-wise-K / token-wise-V cache).

Pipeline for one prompt and one method
--------------------------------------
  prompt = [context tokens | question suffix]          (split at "QUESTION_BEGIN")
  1. prefill the context once -> FP16 cache (shared by all methods)
  2. question-aware scores (once): run the suffix through the model, catch each
     layer's query vectors, and compute FP32 softmax attention against the cached,
     already-rotated context keys; then crop the suffix back out of the cache
  3. compress the context part of a copy of the cache (method-specific)
  4. prefill the suffix on the compressed cache with ABSOLUTE rotary positions
     (S, S+1, ...) and PHYSICAL cache positions (P, P+1, ...), P = compressed length
  5. greedy decoding (up to 8 tokens), and teacher-forced scoring of the gold code

Byte accounting comes from the real packed tensors (bit-packed payload, FP16
scale + FP16 offset per 64-element group, FP16 residual tokens, int16 indices).
For attention we dequantize back to FP16 ("fake quantization"), so allocated GPU
memory is NOT reduced; we report packed bytes and allocated memory separately.
"""
from __future__ import annotations

import copy
import math
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .common import DATA_ROOT, read_jsonl, sync

GROUP = 64
SINK, RECENT = 8, 64
POOL_KERNEL = 7           # SnapKV default max-pool kernel (fixed a priori, not tuned)
IDX_BYTES = 2             # int16 position index (contexts are < 32768 tokens)
MAX_NEW = 8
METHODS = ["full", "sink_recent", "qa_evict", "int4_token", "int4_kivi", "hybrid_int2"]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_cases():
    return read_jsonl(DATA_ROOT / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")


def prepare_case(tok, case: dict) -> dict:
    """Chat-template the prompt once, then split the SAME token sequence at the
    first token that touches "QUESTION_BEGIN". Map the gold evidence character
    span to token indices (evaluation only; never shown to a policy)."""
    msgs = [{"role": "user", "content": case["user_text"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    assert ids == tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True), "template tokenization mismatch"
    offs = enc["offset_mapping"]
    base = text.index(case["user_text"])
    q_char = base + case["user_text"].index("QUESTION_BEGIN")
    split = next(i for i, (s, e) in enumerate(offs) if e > q_char)
    ev_s, ev_e = base + case["evidence_char_start"], base + case["evidence_char_end"]
    evidence = [i for i, (s, e) in enumerate(offs) if s < ev_e and e > ev_s and e > s]
    assert evidence and max(evidence) < split, "evidence must lie in the context part"
    ans = tok(case["code"], add_special_tokens=False)["input_ids"]
    return {"id": case["id"], "ctx": ids[:split], "suf": ids[split:], "S": split, "total_len": len(ids),
            "evidence": evidence, "answer_ids": ans, "code": case["code"], "position": case["position"],
            "distractors": case["distractors"], "target_tokens": case["target_tokens"]}


CODE_RE = re.compile(r"\d{5}")


def extract_code(text: str) -> str | None:
    """Fixed, deterministic extractor: the first run of exactly five digits."""
    m = re.search(r"(?<!\d)\d{5}(?!\d)", text)
    return m.group(0) if m else None


# ----------------------------------------------------------------------------
# Cache helpers
# ----------------------------------------------------------------------------
def kv(cache, l):
    return cache.layers[l].keys, cache.layers[l].values


def set_kv(cache, l, k, v):
    cache.layers[l].keys, cache.layers[l].values = k, v


def clone_cache(cache):
    return copy.deepcopy(cache)


@torch.no_grad()
def forward(model, ids, cache, abs_start: int, phys_start: int, keep_logits: int = 1):
    """Feed `ids` with absolute rotary positions and physical cache positions."""
    n = len(ids)
    dev = model.device
    x = torch.as_tensor(ids, device=dev)[None]
    pos = torch.arange(abs_start, abs_start + n, device=dev)[None]
    cpos = torch.arange(phys_start, phys_start + n, device=dev)
    out = model(input_ids=x, past_key_values=cache, position_ids=pos, cache_position=cpos, use_cache=True,
                logits_to_keep=keep_logits)
    return out.logits[0].float()


# ----------------------------------------------------------------------------
# Quantization (asymmetric, FP16 scale + FP16 offset per 64-element group)
# ----------------------------------------------------------------------------
def pack_codes(q: torch.Tensor, b: int) -> torch.Tensor:
    """Pack uint8 codes along the last dim (length divisible by 8/b) into bytes."""
    per = 8 // b
    q = q.reshape(*q.shape[:-1], q.shape[-1] // per, per).to(torch.uint8)
    out = torch.zeros(q.shape[:-1], dtype=torch.uint8, device=q.device)
    for i in range(per):
        out |= q[..., i] << (b * i)
    return out


def unpack_codes(p: torch.Tensor, b: int) -> torch.Tensor:
    per = 8 // b
    mask = (1 << b) - 1
    return torch.stack([(p >> (b * i)) & mask for i in range(per)], -1).reshape(*p.shape[:-1], p.shape[-1] * per)


def quant_lastdim(x: torch.Tensor, b: int):
    """Groups are the last dimension (size 64). Returns codes, fp16 scale/offset, dequantized fp16."""
    xf = x.float()
    mn, mx = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    scale = ((mx - mn) / (2 ** b - 1)).clamp(min=1e-6).half()
    off = mn.half()
    q = torch.round((xf - off.float()) / scale.float()).clamp(0, 2 ** b - 1).to(torch.uint8)
    xhat = (q.float() * scale.float() + off.float()).to(x.dtype)
    return q, scale, off, xhat


def quantize_block(K: torch.Tensor, V: torch.Tensor, b: int, layout: str):
    """K, V: [nKV, n, d] with n a multiple of 64.
    layout 'kivi'  : K groups = 64 consecutive TOKENS of one channel; V groups = 64 features of one token
    layout 'token' : K and V groups = 64 consecutive features of one token.
    Returns dequantized K, V and a byte/packed-tensor record."""
    nkv, n, d = K.shape
    assert n % GROUP == 0 and d % GROUP == 0
    if layout == "kivi":
        Kg = K.view(nkv, n // GROUP, GROUP, d).transpose(-1, -2)            # [nkv, g, d, 64]
        qk, sk, ok, kh = quant_lastdim(Kg, b)
        Khat = kh.transpose(-1, -2).reshape(nkv, n, d)
    else:
        Kg = K.view(nkv, n, d // GROUP, GROUP)
        qk, sk, ok, kh = quant_lastdim(Kg, b)
        Khat = kh.reshape(nkv, n, d)
    Vg = V.view(nkv, n, d // GROUP, GROUP)
    qv, sv, ov, vh = quant_lastdim(Vg, b)
    Vhat = vh.reshape(nkv, n, d)
    pk, pv = pack_codes(qk, b), pack_codes(qv, b)
    meta = (sk.numel() + ok.numel() + sv.numel() + ov.numel()) * 2
    return Khat, Vhat, {"payload": pk.numel() + pv.numel(), "meta": meta, "groups": qk[..., 0].numel() + qv[..., 0].numel(),
                        "packed": (pk, sk, ok, pv, sv, ov)}


def bytes_formula(L: int, b: int, n_layers: int, nkv: int, d: int) -> int:
    """M_b(L) from the handout: complete 64-token groups at b bits + 4 bytes of
    metadata per group, the trailing L mod 64 tokens in FP16."""
    return 2 * n_layers * nkv * d * ((L // GROUP) * (GROUP * b // 8 + 4) + 2 * (L % GROUP))


# ----------------------------------------------------------------------------
# Question-aware importance (SnapKV-inspired, simplified fixed policy)
# ----------------------------------------------------------------------------
@torch.no_grad()
def question_scores(model, cache, ctx_len: int, suf: list[int]) -> torch.Tensor:
    """Importance [n_layers, nKV, ctx_len]: attention mass that the question
    tokens put on each context position, summed over question tokens and over
    the query heads sharing a KV head, then max-pooled (kernel 7).
    The cache is cropped back to ctx_len afterwards."""
    layers = model.model.layers
    cfg = model.config
    nH, nKV = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = cfg.hidden_size // nH
    out = [None] * len(layers)
    hooks = []

    def mk(l, attn):
        def hook(mod, args, kwargs):
            h = kwargs["hidden_states"]
            cos, sin = kwargs["position_embeddings"]
            s = h.shape[1]
            q = attn.q_proj(h).view(1, s, nH, hd).transpose(1, 2)
            k_s = attn.k_proj(h).view(1, s, nKV, hd).transpose(1, 2)
            q, k_s = apply_rotary_pos_emb(q, k_s, cos, sin)
            K_ctx = cache.layers[l].keys[:, :, :ctx_len]                       # already rotated
            Kall = torch.cat([K_ctx, k_s], 2).float()                         # [1, nKV, ctx+s, hd]
            Kall = Kall.repeat_interleave(nH // nKV, dim=1)
            sc = (q.float() @ Kall.transpose(-1, -2)) / math.sqrt(hd)         # [1, nH, s, ctx+s]
            causal = torch.ones(s, s, dtype=torch.bool, device=h.device).tril()
            sc[..., ctx_len:] = sc[..., ctx_len:].masked_fill(~causal, float("-inf"))
            p = sc.softmax(-1)[..., :ctx_len].sum(2)                           # [1, nH, ctx]
            p = p.view(nKV, nH // nKV, ctx_len).sum(1)                         # [nKV, ctx]
            out[l] = F.max_pool1d(p[None], POOL_KERNEL, stride=1, padding=POOL_KERNEL // 2)[0]
        return hook
    for l, layer in enumerate(layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(mk(l, layer.self_attn), with_kwargs=True))
    try:
        forward(model, suf, cache, abs_start=ctx_len, phys_start=ctx_len)
    finally:
        for h in hooks:
            h.remove()
    cache.crop(ctx_len)
    return torch.stack(out)


# ----------------------------------------------------------------------------
# Compression methods (operate on the context part of the cache, in place)
# ----------------------------------------------------------------------------
class CacheState:
    """Remembers what is needed after compression: physical length, quantization
    layout for the KIVI-style FP16 residual rule, and the live byte count."""

    def __init__(self, method, S, n_layers, nkv, d):
        self.method, self.S, self.nl, self.nkv, self.d = method, S, n_layers, nkv, d
        self.phys = S
        self.quant = None          # (bits, layout) for quantized methods
        self.res_start = None      # first physical position still in the FP16 residual
        self.ctx_bytes = 0
        self.appended_fp16 = 0     # suffix/generated positions still FP16
        self.appended_quant_bytes = 0
        self.flushes = 0
        self.retained = None       # per (layer, head) FP16-retained positions (eviction/hybrid)

    @property
    def pos_bytes(self):          # FP16 K+V bytes of one position across all layers/heads
        return 4 * self.d * self.nl * self.nkv

    def live_bytes(self):
        return self.ctx_bytes + self.appended_fp16 * self.pos_bytes + self.appended_quant_bytes


@torch.no_grad()
def compress(method: str, cache, S: int, scores: torch.Tensor | None, budget: int) -> CacheState:
    nl = len(cache.layers)
    k0, _ = kv(cache, 0)
    nkv, d = k0.shape[1], k0.shape[3]
    st = CacheState(method, S, nl, nkv, d)
    per = 4 * d                                     # bytes per position per (layer, head)
    if method == "full":
        st.ctx_bytes = nl * nkv * S * per
        return st
    if method == "sink_recent":
        k = (budget - 16) // (nl * nkv * per)       # 16 bytes: two [start, end) ranges
        k = min(k, S)
        assert k >= SINK + RECENT
        keep = torch.cat([torch.arange(SINK), torch.arange(S - (k - SINK), S)]).to(k0.device)
        for l in range(nl):
            K, V = kv(cache, l)
            set_kv(cache, l, K[:, :, keep].contiguous(), V[:, :, keep].contiguous())
        st.phys = k
        st.ctx_bytes = nl * nkv * k * per + 16
        st.retained = keep.cpu().numpy()            # shared by every layer and head
        return st
    if method in ("int4_token", "int4_kivi"):
        layout = "kivi" if method == "int4_kivi" else "token"
        n = (S // GROUP) * GROUP
        tot = 0
        for l in range(nl):
            K, V = kv(cache, l)
            Kh, Vh, info = quantize_block(K[0, :, :n], V[0, :, :n], 4, layout)
            K, V = K.clone(), V.clone()
            K[0, :, :n], V[0, :, :n] = Kh, Vh
            set_kv(cache, l, K, V)
            tot += info["payload"] + info["meta"]
        tot += nl * nkv * (S - n) * per           # FP16 residual tail
        st.ctx_bytes = tot
        st.quant, st.res_start = (4, layout), n
        return st
    if method == "qa_evict":
        k = min(S, budget // (nl * nkv * (per + IDX_BYTES)))
        st.retained = []
        for l in range(nl):
            K, V = kv(cache, l)
            idx = select_positions(scores[l], S, k)                          # [nkv, k]
            g = idx[None, :, :, None].expand(1, nkv, k, d)
            set_kv(cache, l, K.gather(2, g).contiguous(), V.gather(2, g).contiguous())
            st.retained.append(idx.cpu().numpy())
        st.phys = k
        st.ctx_bytes = nl * nkv * k * (per + IDX_BYTES)
        return st
    if method == "hybrid_int2":
        k = hybrid_k(S, budget, nl, nkv, d)
        st.retained = []
        tot = 0
        for l in range(nl):
            K, V = kv(cache, l)
            idx = select_positions(scores[l], S, k)                          # FP16 positions per head
            K, V = K.clone(), V.clone()
            for h in range(nkv):
                low = np.setdiff1d(np.arange(S), idx[h].cpu().numpy())       # sorted complement
                n = (len(low) // GROUP) * GROUP                              # complete INT2 groups
                if n:
                    li = torch.as_tensor(low[:n], device=K.device)
                    Kh, Vh, info = quantize_block(K[0, h:h + 1, li], V[0, h:h + 1, li], 2, "kivi")
                    K[0, h, li], V[0, h, li] = Kh[0], Vh[0]
                    tot += info["payload"] + info["meta"]
                tot += (len(low) - n) * per                                  # FP16 residual of the complement
            set_kv(cache, l, K, V)
            st.retained.append(idx.cpu().numpy())
        tot += nl * nkv * k * (per + IDX_BYTES)
        st.ctx_bytes = tot
        assert tot <= budget, (tot, budget)
        return st
    raise ValueError(method)


def select_positions(score_l: torch.Tensor, S: int, k: int) -> torch.Tensor:
    """Per KV head: 8 sink + 64 most recent positions always, then the k-72
    highest-scoring remaining positions. Returns sorted indices [nkv, k]."""
    nkv = score_l.shape[0]
    forced = torch.zeros(S, dtype=torch.bool, device=score_l.device)
    forced[:SINK] = True
    forced[S - RECENT:] = True
    s = score_l.clone().float()
    s[:, forced] = float("inf")
    idx = s.topk(k, dim=-1).indices
    return idx.sort(-1).values


def hybrid_k(S, budget, nl, nkv, d) -> int:
    """Largest number k of FP16 positions (per layer and head) such that
    FP16 payload + int16 indices + INT2 groups (with metadata) + FP16 residual of
    the remaining S-k positions fits the budget. Scanned exactly (not monotone)."""
    best = None
    for k in range(SINK + RECENT, S + 1):
        rest = S - k
        b = nl * nkv * (k * (4 * d + IDX_BYTES) + 2 * d * ((rest // GROUP) * (GROUP * 2 // 8 + 4) + 2 * (rest % GROUP)))
        if b <= budget:
            best = k
    assert best is not None
    return best


@torch.no_grad()
def maybe_flush(cache, st: CacheState):
    """KIVI-style residual rule for quantized methods: once 64 FP16 tokens have
    accumulated after the last complete group, quantize them as one group."""
    if st.quant is None:
        return
    b, layout = st.quant
    while st.phys - st.res_start >= GROUP:
        a, e = st.res_start, st.res_start + GROUP
        for l in range(st.nl):
            K, V = kv(cache, l)
            Kh, Vh, info = quantize_block(K[0, :, a:e], V[0, :, a:e], b, layout)
            K[0, :, a:e], V[0, :, a:e] = Kh, Vh
        n_ctx_tail = max(0, st.S - a)               # context tail tokens leave the FP16 residual
        n_app = GROUP - n_ctx_tail
        st.ctx_bytes -= n_ctx_tail * st.pos_bytes
        st.appended_fp16 -= n_app
        st.appended_quant_bytes += (bytes_formula(GROUP, b, st.nl, st.nkv, st.d))
        st.res_start = e
        st.flushes += 1


# ----------------------------------------------------------------------------
# One method on one prompt
# ----------------------------------------------------------------------------
@torch.no_grad()
def run_method(model, tok, prep: dict, method: str, ctx_cache, scores, budget: int, ref: dict | None,
               eos_ids: set[int], max_new: int = MAX_NEW) -> dict:
    S = prep["S"]
    t = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cache = clone_cache(ctx_cache)
    sync(); t0 = time.perf_counter()
    st = compress(method, cache, S, scores, budget)
    sync(); t["compress_ms"] = (time.perf_counter() - t0) * 1000
    ctx_bytes_at_compression = st.ctx_bytes
    # Suffix prefill on the compressed cache
    sync(); t0 = time.perf_counter()
    logits = forward(model, prep["suf"], cache, abs_start=S, phys_start=st.phys)[-1]
    sync(); t["suffix_prefill_ms"] = (time.perf_counter() - t0) * 1000
    st.phys += len(prep["suf"]); st.appended_fp16 += len(prep["suf"])
    maybe_flush(cache, st)
    first_logits = logits
    # Teacher-forced pass on a copy (gold code tokens)
    tf_cache, tf_st = clone_cache(cache), copy.copy(st)
    nll, tf_logits = 0.0, [first_logits]
    lg = first_logits
    for j, a in enumerate(prep["answer_ids"]):
        nll -= torch.log_softmax(lg, -1)[a].item()
        if j + 1 < len(prep["answer_ids"]):
            lg = forward(model, [a], tf_cache, abs_start=S + len(prep["suf"]) + j, phys_start=tf_st.phys)[-1]
            tf_st.phys += 1; tf_st.appended_fp16 += 1
            maybe_flush(tf_cache, tf_st)
            tf_logits.append(lg)
    del tf_cache
    # Greedy generation
    gen = []
    lg = first_logits
    sync(); t0 = time.perf_counter()
    for i in range(max_new):
        nxt = int(lg.argmax())
        gen.append(nxt)
        if nxt in eos_ids or i + 1 == max_new:
            break
        lg = forward(model, [nxt], cache, abs_start=S + len(prep["suf"]) + i, phys_start=st.phys)[-1]
        st.phys += 1; st.appended_fp16 += 1
        maybe_flush(cache, st)
    sync(); t["decode_ms"] = (time.perf_counter() - t0) * 1000
    text = tok.decode(gen, skip_special_tokens=True)
    pred = extract_code(text)
    res = {"id": prep["id"], "method": method, "S": S, "total_len": prep["total_len"], "position": prep["position"],
           "distractors": prep["distractors"], "target_tokens": prep["target_tokens"], "gen_text": text, "gen_ids": gen,
           "pred": pred, "correct": int(pred == prep["code"]), "answer_nll_sum": nll,
           "answer_nll_mean": nll / len(prep["answer_ids"]), "ctx_bytes": ctx_bytes_at_compression,
           "ctx_bytes_fraction_of_fp16": ctx_bytes_at_compression / (st.pos_bytes * S), "budget": budget,
           "live_bytes_end": st.live_bytes(), "shared_decode_component_bytes": (len(prep["suf"]) + len(gen) - 1) * st.pos_bytes,
           "phys_ctx_len": (st.phys - len(prep["suf"]) - (len(gen) - 1)), "flushes": st.flushes, **t,
           "decode_ms_per_token": t["decode_ms"] / max(1, len(gen) - 1) if len(gen) > 1 else None,
           "finite_logits": bool(torch.isfinite(first_logits).all())}
    if torch.cuda.is_available():
        res["peak_alloc_bytes"] = int(torch.cuda.max_memory_allocated())
    # Evidence retention (FP16-retained positions, averaged over layers and heads)
    if st.retained is not None:
        ev = np.array(prep["evidence"])
        if isinstance(st.retained, np.ndarray):
            res["evidence_retained"] = float(np.isin(ev, st.retained).mean())
        else:
            res["evidence_retained"] = float(np.mean([np.isin(ev, r[h]).mean() for r in st.retained for h in range(len(r))]))
            res["evidence_retained_any_head_layer0"] = float(np.isin(ev, np.unique(st.retained[0])).mean())
    # Divergence from the FP16 reference
    lp = torch.stack([torch.log_softmax(x, -1) for x in tf_logits])
    if ref is None:                    # this IS the FP16 reference
        res["_tf_logprobs"] = lp
        res.update({"kl_post_prefill": 0.0, "kl_teacher_forced_mean": 0.0, "ref_correct": res["correct"]})
    else:
        rl = ref["_tf_logprobs"]
        kl = (rl.exp() * (rl - lp)).sum(-1)                               # KL(p_fp16 || p_method)
        res["kl_post_prefill"] = kl[0].item()
        res["kl_teacher_forced_mean"] = kl.mean().item()
        res["ref_correct"] = ref["correct"]
    return res


# ----------------------------------------------------------------------------
# C1 validation
# ----------------------------------------------------------------------------
@torch.no_grad()
def validate_reference(model, tok, prep: dict, eos_ids, n_gen: int = 6) -> dict:
    """(a) one full forward vs split prefill (context, then suffix);
       (b) split prefill + incremental decode vs one forward over prompt+generation;
       (c) 100% retention through the eviction path reproduces ordinary generation;
       (d) eviction == masking: dropping context positions from the cache gives the
           same suffix logits as a full forward with a 4D mask hiding those positions."""
    ids = prep["ctx"] + prep["suf"]
    S, s = prep["S"], len(prep["suf"])
    out = {}
    full = model(input_ids=torch.tensor([ids], device=model.device), logits_to_keep=s).logits[0].float()
    cache = DynamicCache(config=model.config)
    forward(model, prep["ctx"], cache, 0, 0)
    split = forward(model, prep["suf"], cache, S, S, keep_logits=s)
    out["a_full_vs_split_max_abs"] = (full - split).abs().max().item()
    out["a_argmax_equal"] = bool((full.argmax(-1) == split.argmax(-1)).all())
    # (b) + ordinary generation
    gen_ref = model.generate(torch.tensor([ids], device=model.device), max_new_tokens=n_gen, do_sample=False, repetition_penalty=1.0,
                             pad_token_id=tok.eos_token_id)[0, len(ids):].tolist()
    lg = split[-1]; gen = []; step_logits = [lg]
    for i in range(n_gen):
        nxt = int(lg.argmax()); gen.append(nxt)
        lg = forward(model, [nxt], cache, S + s + i, S + s + i)[-1]; step_logits.append(lg)
    whole = model(input_ids=torch.tensor([ids + gen], device=model.device), logits_to_keep=n_gen + 1).logits[0].float()
    out["b_incremental_vs_full_max_abs"] = (torch.stack(step_logits) - whole).abs().max().item()
    out["b_generation_equals_generate"] = gen == gen_ref
    # (c) 100% retention via gather path
    c2 = DynamicCache(config=model.config)
    forward(model, prep["ctx"], c2, 0, 0)
    for l in range(len(c2.layers)):
        K, V = kv(c2, l)
        idx = torch.arange(S, device=K.device)[None, :, None].expand(K.shape[1], S, 1)
        g = idx[None].expand(1, K.shape[1], S, K.shape[3])
        set_kv(c2, l, K.gather(2, g).contiguous(), V.gather(2, g).contiguous())
    lg = forward(model, prep["suf"], c2, S, S)[-1]; gen2 = []
    for i in range(n_gen):
        nxt = int(lg.argmax()); gen2.append(nxt)
        lg = forward(model, [nxt], c2, S + s + i, S + s + i)[-1]
    out["c_full_retention_generation_equal"] = gen2 == gen_ref
    # (d) eviction == masking (shared drop set, every 3rd position after the sinks)
    drop = torch.arange(SINK, S - RECENT, 3)
    keep = torch.tensor(sorted(set(range(S)) - set(drop.tolist())))
    c3 = DynamicCache(config=model.config)
    forward(model, prep["ctx"], c3, 0, 0)
    for l in range(len(c3.layers)):
        K, V = kv(c3, l)
        set_kv(c3, l, K[:, :, keep.to(K.device)].contiguous(), V[:, :, keep.to(K.device)].contiguous())
    ev_logits = forward(model, prep["suf"], c3, S, len(keep), keep_logits=s)
    n = S + s
    m = torch.ones(n, n, dtype=torch.bool).tril()
    m[S:, drop] = False                                   # suffix queries cannot see dropped keys
    mask4d = torch.zeros(1, 1, n, n, dtype=model.dtype)
    mask4d.masked_fill_(~m, torch.finfo(model.dtype).min)
    ref_logits = model(input_ids=torch.tensor([ids], device=model.device), attention_mask=mask4d.to(model.device),
                       logits_to_keep=s).logits[0].float()
    out["d_evict_vs_mask_max_abs"] = (ev_logits - ref_logits).abs().max().item()
    out["d_argmax_equal"] = bool((ev_logits.argmax(-1) == ref_logits.argmax(-1)).all())
    # (e) what if positions were NOT preserved? (physical positions as rotary ids)
    c4 = DynamicCache(config=model.config)
    forward(model, prep["ctx"], c4, 0, 0)
    for l in range(len(c4.layers)):
        K, V = kv(c4, l)
        set_kv(c4, l, K[:, :, keep.to(K.device)].contiguous(), V[:, :, keep.to(K.device)].contiguous())
    wrong = forward(model, prep["suf"], c4, len(keep), len(keep), keep_logits=s)
    out["e_wrong_positions_max_abs_vs_mask_ref"] = (wrong - ref_logits).abs().max().item()
    out["all_finite"] = bool(torch.isfinite(full).all() and torch.isfinite(split).all())
    return out


# ----------------------------------------------------------------------------
# C5 packed-cache systems benchmark
# ----------------------------------------------------------------------------
@torch.no_grad()
def pack_cache(Ks, Vs, b, layout):
    """Quantize+pack a whole cache (lists of [B, nkv, L, d]); FP16 residual tail kept."""
    packed, nbytes = [], 0
    for K, V in zip(Ks, Vs):
        B, nkv, L, d = K.shape
        n = (L // GROUP) * GROUP
        layer = []
        for bi in range(B):
            _, _, info = quantize_block(K[bi, :, :n], V[bi, :, :n], b, layout)
            layer.append((info["packed"], K[bi, :, n:].clone(), V[bi, :, n:].clone()))
            nbytes += info["payload"] + info["meta"] + 2 * K[bi, :, n:].numel() * 2
        packed.append(layer)
    return packed, nbytes


@torch.no_grad()
def unpack_cache(packed, b, layout, nkv, d):
    Ks, Vs = [], []
    for layer in packed:
        kl, vl = [], []
        for (pk, sk, ok, pv, sv, ov), kr, vr in layer:
            qk = unpack_codes(pk, b).float()
            kh = (qk * sk.float() + ok.float()).half()
            if layout == "kivi":
                g = kh.shape[1]
                kh = kh.transpose(-1, -2).reshape(nkv, g * GROUP, d)
            else:
                kh = kh.reshape(nkv, -1, d)
            vh = (unpack_codes(pv, b).float() * sv.float() + ov.float()).half().reshape(nkv, -1, d)
            kl.append(torch.cat([kh, kr], 1)); vl.append(torch.cat([vh, vr], 1))
        Ks.append(torch.stack(kl)); Vs.append(torch.stack(vl))
    return Ks, Vs
