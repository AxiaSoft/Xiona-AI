# 03 — Neural Network Infrastructure

**Source:** `src/xiona/nn/{tokenizer,model,trainer,lora,export}.py`
**Primary classes:** `XionaTokenizer`, `XionaTransformer`, `TrainingConfig`, `LoRALinear`
**Status:** ✅ Available when `xiona-ai[nn]` installed (`onnx` extra for export/INT8)

## Responsibility
Independent model development from random initialization: custom multilingual tokenizer, modern decoder-only Transformer, real gradient training, parameter-efficient LoRA fine-tuning with exact weight merging, safetensors checkpointing, ONNX export, and INT8 quantization.

## Architecture (`XionaTransformer`)
- **RMSNorm** pre-normalization
- **Rotary Position Embeddings (RoPE)** with configurable `rope_theta`
- **Grouped-Query Attention (GQA)** (`n_heads` query heads, `n_kv_heads` key/value heads) with causal masking and incremental **KV-cache** decoding
- **SwiGLU** feed-forward network
- **Weight tying** between token embeddings and LM head (reported `unique_parameters` counts tied weights once)
- Strict checkpoint loading: missing/unexpected safetensors raise `ValueError` instead of silently leaving random weights

## Tokenizer (`XionaTokenizer`)
- HuggingFace `tokenizers` BPE with `ByteLevel` pre-tokenizer/decoder and **`initial_alphabet = ByteLevel.alphabet()` (all 256 bytes)**.
- Guarantees **100% lossless UTF-8 round-trip** for any script or unseen emoji/symbol (`🚀`, `∑`, CJK, Arabic diacritics), even outside the training corpus.
- Atomic special tokens: `<|pad|>`, `<|unk|>`, `<|bos|>`, `<|eos|>`, `<|im_start|>`, `<|im_end|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|memory|>`.
- API: `train(texts, vocab_size, min_frequency, output_dir)`, `save`, `load`, `encode`, `decode`, `evaluate_compression`.

## Training (`train_xiona_model`)
- `TrainingConfig`: `steps`, `batch_size`, `seq_len`, `learning_rate`, `warmup_steps`, `weight_decay`, `grad_clip`, `eval_interval`, `eval_batches`, `threads`, `mode` (`from_scratch` | `lora` | `full_finetune`), `lora_rank`, `lora_alpha`, `model_arch`.
- Packed token streams, AdamW + linear warmup / cosine decay, gradient clipping, periodic held-out validation (`loss`, `perplexity`).
- Provenance tagging: random init → `XIONA_FROM_SCRATCH`; adapting an existing XIONA checkpoint → `XIONA_FINE_TUNED` (records `base_model`).

## LoRA (`lora.py`)
`inject_lora(model, rank, alpha, targets)` freezes base weights and wraps projection matrices in `LoRALinear` (`W + (alpha/r) * B @ A`). `merge_and_strip_lora(model)` folds `ΔW` back into base weights; verified numerically identical (`<1e-5` max logit difference).

## Export & Quantization (`export.py`)
- `export_to_onnx(export_dir)` exports dynamic-sequence causal LM logits (`input_ids` → `logits`) and immediately runs ONNX Runtime to verify max `|onnx_logits - torch_logits|`.
- `quantize_onnx_int8(onnx_path)` applies ORT dynamic weight quantization (`QInt8`/`MatMulInteger`).
- _Limitation:_ ONNX v1 graph does not expose external past-KV tensors yet; use `TorchXionaBackend` or convert checkpoints for KV-cached production decoding.

## Measured Benchmark (reference VM)
- 809,728 unique params (`d_model=128, n_layers=4`), 80 steps: held-out val loss **6.3426 → 0.2098** (PPL **568.29 → 1.23**) in **2.65 s** (**7,717 tokens/s**).
- Greedy output after training: `Local AI runs models on your own device without cloud APIs.`
- ONNX numerical max |diff|: **5e-06**; size FP32 **3.741 MB** → INT8 **1.305 MB**.

## Tests
`tests/test_tokenizer_and_nn.py` (5 tests) + `tests/test_api.py::test_full_approved_learning_to_native_inference_cycle`.
