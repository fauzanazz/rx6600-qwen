# rx6600-qwen (`qwen35vk`)

Custom Vulkan compute inference engine in C++20 and GLSL for running **Qwen3.5-35B-A3B** (hybrid Gated DeltaNet + Full Attention + 256-expert MoE) on an **8 GB VRAM AMD RX 6600** (Windows, driven from WSL2 or native Windows).

For the full pipeline, shader inventory, and VRAM budget layout, see [`docs/architecture.md`](docs/architecture.md).

## Key Features

- **Pure Vulkan compute** with dynamic `vulkan-1.dll` loading (`VK_NO_PROTOTYPES`) — zero Vulkan SDK runtime dependency.
- **Zero-dependency C++20 core**: built-in GGUF v3 mmap loader + BPE tokenizer ([`src/gguf.hpp`](src/gguf.hpp)), CPU/GPU quantized kernels ([`src/quants.hpp`](src/quants.hpp)), and Winsock2 OpenAI-compatible HTTP/SSE server ([`src/http_server.hpp`](src/http_server.hpp)).
- **GPU graph execution** ([`src/gpu_graph.hpp`](src/gpu_graph.hpp)): pre-allocated descriptor sets, single-token decode and batched prefill (`PREFILL_B = 256`), int8-activated GEMM paths, and optional `Q4_64` fast dense weight repacking (`--fast-q4`).
- **8 GB VRAM budget management**: pins dense core weights and shared experts in VRAM, allocates remaining budget to a per-layer GPU LRU routed-expert cache (with optional offline frequency calibration via `--calibrate-cache` / `--cache-map`), and dynamically grows full-attention KV cache on demand up to `--ctx` (tested up to 256K).
- **OpenAI API + WSL2 bridge**: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE, tool calls, reasoning content, prefix caching), plus [`wsl_proxy.py`](wsl_proxy.py) for zero-firewall WSL2-to-Windows forwarding.

## Repository Layout

| Path | Purpose |
| --- | --- |
| [`src/main.cpp`](src/main.cpp) | CLI entrypoint, self-tests, calibration, batch/prefix benchmarks, server launch |
| [`src/qwen35_engine.hpp`](src/qwen35_engine.hpp) | GGUF loading, VRAM expert cache allocation, CPU reference / fallback path |
| [`src/gpu_graph.hpp`](src/gpu_graph.hpp) | Full-GPU decode & batched prefill graph, hybrid CPU/GPU MoE routing, KV growth |
| [`src/vk_backend.hpp`](src/vk_backend.hpp) | Vulkan instance/device/buffer/pipeline management and GPU timestamp profiler |
| [`src/http_server.hpp`](src/http_server.hpp) | OpenAI-compatible HTTP/SSE server, chat template, tool-call parser, prefix cache |
| [`src/gguf.hpp`](src/gguf.hpp) | GGUF v3 mmap reader and BPE tokenizer |
| [`src/quants.hpp`](src/quants.hpp) | CPU dequantization (`F32`, `F16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_S`) |
| [`src/iq3s_grid.hpp`](src/iq3s_grid.hpp) | `IQ3_S` lookup grid for CPU dequantization |
| [`src/unicode_cats.hpp`](src/unicode_cats.hpp) | Unicode character category tables for tokenizer pre-tokenization |
| [`src/vk_unit_test.cpp`](src/vk_unit_test.cpp) | Standalone Vulkan quantized matvec unit test |
| [`shaders/`](shaders/) | GLSL 4.60 compute shaders (`.comp`, `.glsl`) compiled to SPIR-V |
| [`wsl_proxy.py`](wsl_proxy.py) | WSL2 `127.0.0.1:8085` → Windows `127.0.0.1:8086` HTTP/SSE bridge |
| [`scripts/`](scripts/) | Profiling ([`scripts/prof_run.sh`](scripts/prof_run.sh)), replay ([`scripts/replay.py`](scripts/replay.py)), and sweep ([`scripts/sweep.py`](scripts/sweep.py)) helpers |

## Build (Cross-Compile from WSL2 to Windows x64)

The engine targets Windows x64 (`x86_64-windows-gnu`) using `zig c++` (Zig 0.14.0) and `glslangValidator` (GLSL 4.60 → SPIR-V), with Vulkan headers under `tools/vktools/include`.

1. **Compile GLSL compute shaders to SPIR-V**:

```bash
mkdir -p build
for s in shaders/*.comp; do
  ./tools/vktools/glslang/bin/glslangValidator -V --target-env vulkan1.2 -Ishaders \
    "$s" -o "build/$(basename "${s%.comp}.spv")"
done
```

2. **Compile `qwen35vk.exe`** (and optional `vk_unit_test.exe`):

```bash
./tools/vktools/zig/zig c++ -target x86_64-windows-gnu -std=c++20 -O3 -mavx2 -mfma -mf16c \
  -Itools/vktools/include -Isrc \
  src/main.cpp -o build/qwen35vk.exe -lws2_32

./tools/vktools/zig/zig c++ -target x86_64-windows-gnu -std=c++20 -O3 -mavx2 -mfma -mf16c \
  -Itools/vktools/include -Isrc \
  src/vk_unit_test.cpp -o build/vk_unit_test.exe
```

## Usage

### OpenAI-Compatible Server (Recommended RX 6600 Settings)

```bash
./build/qwen35vk.exe \
  --model models/Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf \
  --shaders build \
  --serve --host 127.0.0.1 --port 8086 \
  --gpu-graph --fast-q4 --top-k 8 \
  --ctx 262144 --vram-limit-mb 6048 --threads 10 --no-self-test
```

To reach the Windows server from WSL2 without Windows Firewall rules, run the proxy in WSL2:

```bash
python3 wsl_proxy.py 8085
# Forwards http://127.0.0.1:8085 -> http://127.0.0.1:8086 via Windows curl.exe
```

### CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--model <path>` | *(required)* | Path to Qwen3.5 GGUF model file |
| `--shaders <dir>` | `build` | Directory containing compiled `.spv` shaders |
| `--serve` | off | Start OpenAI-compatible HTTP server |
| `--host <addr>` | `127.0.0.1` | Server bind address |
| `--port <n>` | `8085` | Server bind port |
| `--gpu-graph` | off | Enable full-GPU graph execution (decode + batched prefill) |
| `--fast-q4` | off | Repack selected dense projections into `Q4_64` for higher bandwidth |
| `--vram-limit-mb <n>` | `6200` | Soft VRAM budget in MiB (leaves headroom for Windows WDDM) |
| `--ctx <n>` | `2048` | Max context length (KV cache starts at `min(ctx, 8192)` and grows dynamically) |
| `--threads <n>` | `8` | CPU worker threads for cold MoE experts and dequantization |
| `--top-k <n>` | model default | Override active routed experts per token |
| `--moe-cpu-thr <f>` | `0.15` | Hybrid MoE CPU offload threshold in GPU graph |
| `--gpu-only-experts` | off | Restrict routed experts to GPU-cached slots only |
| `--drop-layers <n>` | `0` | Skip last `n` layers (diagnostic) |
| `--calibrate-cache <path>` | *(none)* | Run 256-expert calibration pass and write frequency map |
| `--cache-map <path>` | `models/expert_freq.bin` | Pre-calibrated expert frequency map to pin hot experts in VRAM |
| `--prompt <text>` / `--prompt-file <path>` | `"The capital of France is"` | CLI generation prompt |
| `--n-predict <n>` | `32` | Tokens to generate in CLI mode |
| `--dump-logits <path>` | *(none)* | Dump final logits binary for parity checks |
| `--self-test-only` / `--no-self-test` | off | Run only GPU-vs-CPU shader self-test, or skip it at startup |
| `--test-batch-equiv` | off | Verify `forward_batch` vs `forward_token` numerical equivalence and benchmark prefill |
| `--test-prefix-cache` | off | Verify prefix cache hit and rollback parity |
| `--test-kv-grow` | off | Exercise dynamic KV cache growth up to `--ctx` |

### Debug Environment Variables

- `QWENVK_PROF=1`: enable per-pass GPU timestamp profiling (`vk_backend.hpp`), used by [`scripts/prof_run.sh`](scripts/prof_run.sh).
- `QWENVK_SEQ_PREFILL=1`: force sequential `forward_token` prefill as a numerical reference.
- `QWENVK_DUMP_PROMPT=<path>` / `QWENVK_DUMP_LOGITS=<path>`: dump tokenized prompt IDs or prefill logits from HTTP requests.
