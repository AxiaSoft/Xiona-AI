# XIONA Component Documentation Index

Each document maps 1:1 to an implemented package under `src/xiona/`, listing verified constructor/method signatures, data flow, hardware/profile behavior, enablement steps, and test coverage.

| # | Component | Source package | Status on reference VM (2 vCPU / 1.9 GiB) |
|---:|---|---|---|
| 01 | [AI Core Engine](01-ai-core-engine.md) | `core/orchestrator.py` | ✅ Active |
| 02 | [Language Processing Engine](02-language-processing-engine.md) | `language/` | ✅ Active |
| 03 | [Neural Network Infrastructure](03-neural-network-infrastructure.md) | `nn/` | ✅ Active (CPU) |
| 04 | [Reasoning and Planning Engine](04-reasoning-engine.md) | `reasoning/` | ✅ Active |
| 05 | [Continuous Learning Engine](05-continuous-learning-engine.md) | `learning/` | ✅ Active (XIONA-native SFT / DPO data / LoRA / full FT) |
| 06 | [Long-Term Memory Engine](06-long-term-memory-engine.md) | `memory/` | ✅ Active (FAISS exact + lexical fallback) |
| 07 | [Multilingual Support Layer](07-multilingual-processing-engine.md) | `multilingual/` | ✅ Active (12 languages, heuristic detection) |
| 08 | [Image Generation Engine](08-image-generation-engine.md) | `multimodal/image_engine.py` | ⚠️ Optional weights absent (`diffusers`); style compiler active |
| 09 | [Speech Recognition Engine (STT)](09-speech-recognition-engine.md) | `multimodal/stt_engine.py` | ⚠️ Optional weights absent (`faster-whisper` / `whisper.cpp`) |
| 10 | [Text-to-Speech Engine (TTS)](10-text-to-speech-engine.md) | `multimodal/tts_engine.py` | ⚠️ Optional voices absent (`piper` ONNX) |
| 11 | [Model Management System](11-model-management-system.md) | `inference/` | ✅ Active (`llama_cpp`, `torch_xiona`, `onnxruntime_xiona`) |
| 12 | [Hardware Optimization Engine](12-hardware-optimization-engine.md) | `hardware/` | ✅ Active (Profile A auto-selected) |
| 13 | [Security and Privacy Layer](13-security-privacy-layer.md) | `security/` | ✅ Active |
| — | [Image Understanding Engine (Vision)](multimodal-vision-understanding.md) | `multimodal/vision_engine.py` | ⚠️ Optional weights absent (VLM GGUF + `mmproj`) |

Also see:
- [System Architecture & Data Flow](../ARCHITECTURE.md)
- [HTTP / SSE API Reference](../API.md)
- [Test, UI & Benchmark Guide](../TESTING.md)
- [Latest Measured Benchmark Report](../BENCHMARK_RESULTS.md)
