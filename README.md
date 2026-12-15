# GPU Doctor

[![CI](https://github.com/ruslanudintsev-ai/gpu-doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/ruslanudintsev-ai/gpu-doctor/actions/workflows/ci.yml)

Diagnose slow local LLM inference and VRAM bottlenecks on Windows.

## Why

Ollama or another local runtime often runs far slower than expected, and it is unclear whether drivers, CUDA, context size or VRAM are to blame. GPU Doctor inspects the GPU, VRAM, CUDA and runtime configuration, detects partial CPU offload, benchmarks tokens per second and suggests concrete settings (context size, KV cache quantization, offload).

## Status

Early-stage scaffold. The roadmap, API and implementation are being shaped in public.

## License

MIT — see [LICENSE](LICENSE).
