"""Tiny random Qwen2 models with the same architecture code paths (GQA, biases,
tied embeddings) for CPU tests. No downloads needed."""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

def tiny_qwen(seed=0, layers=2, hidden=128, heads=4, kv=2, inter=256, vocab=512, tie=True, dtype=torch.float32):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=kv, max_position_embeddings=8192,
                      tie_word_embeddings=tie, rms_norm_eps=1e-6, rope_theta=10000.0, use_sliding_window=False)
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).to(dtype).eval()
    # make weights less trivial: random biases on q/k/v like real Qwen2
    with torch.no_grad():
        for l in m.model.layers:
            for p in (l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj):
                p.bias.normal_(0, 0.02)
            l.input_layernorm.weight.uniform_(0.5, 1.5); l.post_attention_layernorm.weight.uniform_(0.5, 1.5)
    return m
