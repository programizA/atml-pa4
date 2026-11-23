# ATML PA4: compression, efficient attention and speculative decoding

Code, notebooks and saved results for the three tasks of PA4 (EE-5102 / CS-6304):

| notebook | task | GPU time (one T4) |
|---|---|---|
| `notebooks/T1_compression.ipynb` | pruning (magnitude, Wanda, non-uniform, 2:4) and weight-only quantization (RTN, AWQ-style, mixed precision) of Qwen2.5-1.5B | about 2 to 3 h |
| `notebooks/T2A_attention_operators.ipynb` | dense, tiled online-softmax and SDPA attention: accuracy, latency, memory | about 0.5 to 1 h |
| `notebooks/T2B_mqar.ipynb` | MQAR with dense, sliding-window, dilated, linear and an intervention model (42 training runs) | about 1 to 1.5 h |
| `notebooks/T2C_kv_cache.ipynb` | KV-cache eviction, INT4 layouts and an FP16/INT2 hybrid at one matched byte budget on Qwen2.5-1.5B-Instruct | about 0.5 to 1 h |
| `notebooks/T3_speculative_distillation.ipynb` | exact speculative sampling, off/on-policy LoRA distillation of Qwen2.5-0.5B-Instruct towards Qwen2.5-1.5B-Instruct | about 5 to 6 h |

All algorithm code lives in `src/pa4/` and is imported by the notebooks, so every notebook is a readable, step-by-step record of one task.

## Running on Kaggle

1. Push this repository to GitHub (public) and set `CODE_REPO` in the first cell of each notebook to its URL (`python scripts/make_notebooks.py` regenerates the notebooks if you edit `scripts/nb_*.py`).
2. On Kaggle: *New Notebook -> File -> Import Notebook*, choose a notebook, then *Settings*: Accelerator **GPU T4 x1**, **Internet on**.
3. *Save Version -> Save & Run All (Commit)*. This runs in the background (12 h limit per run). When it finishes, open the version's *Output* tab and download `results_taskX.zip`.
4. Unzip into this repository (`results/taskX/...`) and commit. Every number in the report should trace to a file in `results/`.

The first cell installs the pinned versions (`transformers==4.57.1`, `huggingface_hub==0.36.2`, `peft==0.17.1`), clones this repository and the course data repository, and runs `scripts/setup_data.py --public` (and `--prefix-banks` for Task 3). **Run Task 1 first**: it creates `results/local_source_revisions.json` (the Hugging Face commit lock). Commit that file before running the other notebooks so that every notebook uses the same dataset and model revisions.

Suggested order: T1 -> (commit lock) -> T2A, T2B, T2C (any order) -> T3.

## Reproducibility

* Seed 6304 everywhere (MQAR seeds 6304/6305/6306; distillation seeds 6304/6305). `environment.json` in every results folder records PyTorch, Transformers, PEFT, CUDA, GPU, precision, attention backend, model revisions and the data lock.
* Calibration / development / probe IDs, HellaSwag order IDs, MQAR training-stream offsets, KV encoded lengths and prefix banks are saved with the results.
* Task 1 allocation choices are frozen in `results/task1/selection_manifest.json` **before** any test evaluation runs (Phase A uses only calibration and development data).
* Timings: warmed up, CUDA-synchronized, unit and repetition count stored with each number.

## Tests (CPU, no downloads)

```bash
pip install -r requirements.txt torch
export PA4_DATA=/path/to/atml-pa4-datasets
python tests/test_t1.py && python tests/test_t2a.py && python tests/test_t2b.py && python tests/test_t2c.py
python tests/test_t3_toy.py && python tests/test_t3_hf.py
python tests/test_t1_e2e.py && python tests/test_t3_e2e.py
python tests/smoke_notebooks.py           # runs notebooks T1, T2B, T2C, T3 with tiny models
```

The tests use tiny randomly initialised Qwen2 models (same code paths: GQA, q/k/v biases, tied embeddings, RoPE) and a small BPE tokenizer with Qwen's chat template. They check, among other things: exact per-row sparsity and exact matched zero counts for P3; 2:4 structure; bit-packing round trips and packed byte counts; that AWQ scale folding leaves the FP16 function unchanged (relative error about 1e-13) before rounding; that the Q3 allocation fits the INT4/INT3 budgets; tiled attention outputs and gradients vs dense FP32 (about 1e-6); causality; linear attention parallel vs recurrent form; KV split-prefill and incremental decoding vs a single forward; that eviction with preserved rotary positions equals masking the same keys (about 1e-6); that every compressed cache fits the budget; the speculative sampler's chi-square test on 100,000 Markov sequences (and rejection of a deliberately wrong sampler); cache rollback consistency, EOS and length truncation; exact 256-token distillation updates.

## Method notes, deviations and limitations

**Task 1**
* Wanda and AWQ use sequential, block-by-block calibration (as in their official code): block l is calibrated on the outputs of the already-compressed blocks 0..l-1. Calibration: the 128 supplied C4 sequences. Output-error diagnostics and the AWQ search loss use the first 16 of them.
* Quantizer (fixed for Q1/Q2/Q3): asymmetric, group 128 along input columns, round-half-to-even, scale FP16 (2 bytes) and integer zero-point uint8 (1 byte) per group, payload bit-packed row-major, rows padded to whole bytes. Packed bytes are measured by actually packing the codes.
* AWQ-style: per-group scale search `s = mean|x|^alpha` (alpha in {0, 0.1, ..., 1}) for the four AutoAWQ Qwen2 scaling groups (input norm -> q,k,v; v -> o; post-attention norm -> gate,up; up -> down), loss measured on the inspected module output. All inverse scales are folded (no extra bytes); for grouped-query attention the o_proj scales are tied across the 6 query heads that share a KV head so the fold into v_proj is exact. **Not reproduced:** AWQ's weight-clipping search and the fused W4A16 inference kernels.
* P3: allocation unit = Transformer block; candidates = {OWL outlier ratio, ShortGPT block influence, isolated-block NLL increase} x lambda in {0.04, 0.08, 0.12, 0.16}, chosen by development NLL. Q3: unit = attention half or MLP half of a block; sensitivity = isolated-unit NLL increase on 32 calibration sequences, or a calibration-output-error proxy; allocation = multiple-choice knapsack (Lagrangian + greedy fill) under the packed-byte budget; the measure is chosen by development NLL. All unsuccessful candidates are saved.
* Pruned and fake-quantized models run dense FP16 kernels; latency and memory therefore match the baseline. Packed and sparse-format sizes are storage estimates, labelled as such. For quantized models the `achieved_sparsity` field counts weights that happen to round to exactly zero.

**Task 2**
* A2 tiled attention is a Python reference with a hand-written FlashAttention-style backward (recomputes tiles from the saved log-sum-exp); it is not a fused kernel. `tiled_autograd` shows the cost of letting autograd store every tile.
* MQAR: logits restricted to the 64 value IDs at query positions (chance 1/64). Window, dilated and intervention masks are explicit dense boolean masks with SDPA (correctness implementation, not sparse kernels). Linear attention is trained in its parallel (masked quadratic) form, which is mathematically identical to the recurrence (tested); the inference sweep uses the chunked recurrence with an O(d^2) state.
* B3 intervention (window + 32 global prefix positions) and its prediction are stated in the notebook before evaluation. It exploits the known location of keys in MQAR; it tests whether the window model's far-regime failure is purely an access-path limit.
* KV cache: question-aware selection is a simplified, fixed SnapKV-inspired policy (question-suffix attention summed over the question and the 6 query heads per KV head, max-pool 7), selected per layer and per KV head with int16 indices counted. Sink+recent is shared across layers and heads. Quantized values are dequantized to FP16 for attention, so allocated GPU memory is not reduced; packed bytes and GPU memory are reported separately. Zero-point handling: an FP16 offset (group minimum) and FP16 scale per 64-element group. KIVI-style residual rule: the trailing L mod 64 tokens plus appended question/generated tokens stay FP16 until 64 accumulate.

**Task 3**
* Sampler: batch size 1 (no padding inside the sampler); temperature 1, top-p 1. Per-section timers synchronize CUDA, which adds a small overhead that applies equally to the adjacent target-only runs.
* Distillation updates contain exactly 256 teacher-scored tokens; a response that crosses the boundary is split and its remainder is re-scored after the update. Off-policy uses one frozen teacher collection (1 response per GSM8K prompt, 12 per short-form prompt); its generation time counts towards off-policy cost.
* Standalone student accuracy uses temperature-1 sampling with 512 (math) / 32 (short) token caps and two seeds; it measures the draft as a model and is never inferred from speculative outputs.

## Attribution

Written for this assignment. No code was copied from the Wanda, AWQ/AutoAWQ, FlashAttention, KIVI, SnapKV or speculative-decoding repositories; the methods follow the cited papers. Libraries: PyTorch, Hugging Face Transformers, PEFT, Datasets, NumPy, SciPy, pandas, Matplotlib. Data: the course repository `AbDu11aHHH/atml-pa4-datasets` (its `setup_data.py` and `mqar_generator.py` are used unchanged), C4, WikiText-2, HellaSwag and GSM8K via Hugging Face.

References: Sun et al. 2024 (Wanda); Lin et al. 2024 (AWQ); Yin et al. 2024 (OWL); Men et al. 2025 (ShortGPT); Dong et al. 2020 (HAWQ-V2); Dao et al. 2022 (FlashAttention); Beltagy et al. 2020 (Longformer); Katharopoulos et al. 2020 (linear attention); Arora et al. 2024 (Zoology / MQAR); Li et al. 2024 (SnapKV); Liu et al. 2024 (KIVI); Leviathan et al. 2023 (speculative decoding); Zhou et al. 2024 (DistillSpec); Agarwal et al. 2024 (on-policy distillation); Hu et al. 2022 (LoRA).
