# Qwen3.5-35B-A3B on AMD RX 6600 (8 GB VRAM)

**rx6600-qwen** (`qwen35vk`) is a custom Vulkan compute inference engine in C++20 and GLSL. It runs **Qwen3.5-35B-A3B** (hybrid Gated DeltaNet + Full Attention + 256-expert MoE, IQ3_XS GGUF) on an **8 GB AMD Radeon RX 6600** at 47-50 tok/s decode, with up to 256K context and an OpenAI-compatible API. It runs on Windows, natively or driven from WSL2.

For the full pipeline, shader inventory, and VRAM budget layout, see [`docs/architecture.md`](docs/architecture.md).

## Benchmarks

RX 6600 (8 GB, gfx1032), Ryzen 5 5600X (6C/12T), 32 GB RAM, Windows. Model `Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf` (16 GB), server defaults (`--moe-cpu-thr 0.15 --moe-swap 4 --threads 8`).

| Metric | Result |
| --- | --- |
| Decode, short context | 47-50 tok/s |
| Decode at 12K / 23K / 52K context | 42.7 / 43.9 / 40.6 tok/s |
| Prefill, 11.6K-token prompt | 18.7 s (619 tok/s) |
| Prefill, 51.6K-token prompt | 80 s (643-647 tok/s) |
| Max context | 256K tokens (KV cache grows on demand) |
| VRAM used | ~6.0 GB (6048 MiB limit) |
| Routed experts in VRAM | 79 of 256 per layer; the CPU computes the rest |

## FAQ

### Can the RX 6600 run Qwen3.5-35B-A3B?

Yes. The 16 GB model does not fit in 8 GB of VRAM, so the engine keeps the dense weights, the shared experts and the most used routed experts in VRAM, and computes the other routed experts on the CPU. The host working set is about 17.4 GiB, so use 32 GB of system RAM.

### How fast is Qwen 3.5 35B A3B on an 8 GB GPU?

47-50 tok/s decode on short prompts, 40-44 tok/s at 12K-52K context, and 620-645 tok/s prefill. See [Benchmarks](#benchmarks).

### Which model file does it use?

`Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf` (GGUF v3). The engine has its own GGUF loader and tokenizer; its token IDs match llama.cpp.

### Does it work with coding agents?

Yes. `--serve` exposes `/v1/chat/completions` with streaming, tool calls and prefix caching; it is used with the `pi` coding agent.

### Does it run on other 8 GB GPUs (RX 6600 XT, RX 6650 XT, RX 7600)?

Not tested. The engine needs only Vulkan, so other 8 GB cards may work with the same `--vram-limit-mb`.

## Key Features

- **Pure Vulkan compute** with dynamic `vulkan-1.dll` loading (`VK_NO_PROTOTYPES`) — zero Vulkan SDK runtime dependency.
- **Zero-dependency C++20 core**: built-in GGUF v3 mmap loader + BPE tokenizer ([`src/gguf.hpp`](src/gguf.hpp)), CPU/GPU quantized kernels ([`src/quants.hpp`](src/quants.hpp)), and Winsock2 OpenAI-compatible HTTP/SSE server ([`src/http_server.hpp`](src/http_server.hpp)).
- **GPU graph execution** ([`src/gpu_graph.hpp`](src/gpu_graph.hpp)): pre-allocated descriptor sets, single-token decode and batched prefill (`PREFILL_B = 1024`), int8-activated GEMM paths, and optional `Q4_64` fast dense weight repacking (`--fast-q4`).
- **8 GB VRAM budget management**: pins dense core weights and shared experts in VRAM, allocates remaining budget to a per-layer GPU LRU routed-expert cache (with optional offline frequency calibration via `--calibrate-cache` / `--cache-map`), and dynamically grows full-attention KV cache on demand up to `--ctx` (tested up to 256K).
- **OpenAI API + WSL2 bridge**: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE, tool calls, prefix caching; thinking text is returned inline in `content` as `<think>…</think>`, not as `reasoning_content`), plus [`wsl_proxy.py`](wsl_proxy.py) for zero-firewall WSL2-to-Windows forwarding.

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
| [`scripts/`](scripts/) | Build ([`scripts/build.sh`](scripts/build.sh)), profiling ([`scripts/prof_run.sh`](scripts/prof_run.sh)), replay ([`scripts/replay.py`](scripts/replay.py)), and sweep ([`scripts/sweep.py`](scripts/sweep.py)) helpers |

## Build (Cross-Compile from WSL2 to Windows x64)

The engine targets Windows x64 (`x86_64-windows-gnu`) using `zig c++` (Zig 0.14.0) and `glslangValidator` (GLSL 4.60 → SPIR-V), with Vulkan headers under `tools/vktools/include`.

1. **Compile all shaders (incl. the five `gemm_i8` variants) and `qwen35vk.exe`** in one step:

```bash
scripts/build.sh        # shaders + exe
scripts/build.sh exe    # exe only
```

2. **Manual equivalent** (and optional `vk_unit_test.exe`):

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
  --model C:/Users/mfauz/qwen35-vk-engine/models/Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf \
  --shaders build \
  --serve --host 127.0.0.1 --port 8086 \
  --gpu-graph --fast-q4 --top-k 8 \
  --ctx 262144 --vram-limit-mb 6048 --threads 8 --no-self-test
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
| `--top-k <n>` | model default (8) | Lower the number of routed experts per token; `0` or values above 8 keep the default |
| `--moe-cpu-thr <f>` | `0.15` | GPU graph: when the top-K router weight on uncached experts passes this value, the CPU computes those experts (the smallest uncached ones are dropped while the dropped weight stays `<=` the value); `0` = exact routing, `>= 1` disables the CPU path |
| `--moe-swap <n>` | `4` | GPU graph decode with `--moe-cpu-thr < 1`: after each token, up to `n` layers replace their weakest VRAM expert with their strongest uncached one (EMA of the exact router weight, half-life 64 tokens, swap at 1.2x); `0` = static cache |
| `--gpu-only-experts` | off | CPU path only (no effect with `--gpu-graph`): restrict routed experts to GPU-cached slots |
| `--drop-layers <n>` | `0` | Skip up to `n` middle linear-attention layers (`2 <= l <= L-3`; full-attention layers stay) — diagnostic |
| `--calibrate-cache <path>` | *(none)* | Run an exact 256-expert calibration prefill on a built-in corpus (or on `--prompt-file`), write the frequency map (`n_layers × 256` `float32`), exit. Works with and without `--gpu-graph` |
| `--cache-map <path>` | `models/expert_freq.bin` | Pre-calibrated expert frequency map to pin hot experts in VRAM |
| `--prompt <text>` / `--prompt-file <path>` | `"The capital of France is"` | CLI generation prompt |
| `--n-predict <n>` | `32` | Tokens to generate in CLI mode |
| `--dump-logits <path>` | *(none)* | Dump final logits binary for parity checks |
| `--self-test-only` / `--no-self-test` | off | Run only GPU-vs-CPU shader self-test, or skip it at startup |
| `--test-batch-equiv` | off | Needs `--gpu-graph`. Verify `forward_batch` vs `forward_token` equivalence, benchmark prefill, exit (4 = fail) |
| `--test-prefix-cache` | off | Needs `--gpu-graph`. Verify prefix cache hit and rollback parity, exit (5 = fail) |
| `--test-kv-grow` | off | Needs `--gpu-graph`. Grow the KV cache up to `--ctx` after half a prompt, with every uncached expert on the CPU (unless `--moe-cpu-thr` >= 1); check that the cached KV bytes are unchanged and that the next logits match a two-step reference (same top-1, plus cos > 0.999 when no expert slots were dropped), exit (6 = fail) |
| `--test-moe-kl` | off | Needs `--gpu-graph`. Teacher-forced hybrid MoE quality on the first 256 prompt tokens: mean KL and top-1 agreement of `--moe-cpu-thr` 1.0 / 0.3 / 0.2 / 0.15 / 0.1 / 0.05 against exact routing (0), exit |

Exit codes and per-flag details: see [`src/README.md`](src/README.md#interface).

### Debug Environment Variables

- `QWENVK_PROF=1`: enable per-pass GPU timestamp profiling (`vk_backend.hpp`), used by [`scripts/prof_run.sh`](scripts/prof_run.sh).
- `QWENVK_SEQ_PREFILL=1`: force sequential `forward_token` prefill as a numerical reference.
- `QWENVK_NO_HOSTSYNC=1`: hybrid MoE decode uses the fence-based handoff (two submits per CPU layer) instead of the in-submit GPU-host handoff (`shaders/moe_hostsync.comp`); A/B and fallback test.
- `QWENVK_DUMP_PROMPT=<path>` / `QWENVK_DUMP_LOGITS=<path>`: dump tokenized prompt IDs or prefill logits from HTTP requests.

## Subdirectories & System Boundaries

- src: [`src/README.md`](src/README.md) - the `qwen35vk` engine: GGUF/tokenizer, Vulkan backend, engine, GPU graph, HTTP server, CLI, and GPU unit test.
- scripts: [`scripts/README.md`](scripts/README.md) - build script plus profiling, replay and prompt-length sweep helpers that talk to the server through the proxy.
- debug: [`debug/README.md`](debug/README.md) - chat template reference and the [`debug/toktest/README.md`](debug/toktest/README.md) tokenizer parity check.
- shaders: [`shaders/`](shaders/) - GLSL compute kernels; no contract file. `matvec_*` / `fused_swiglu_*` `.spv` files are required by [`src/vk_backend.hpp:VkBackend::init`](src/vk_backend.hpp); the others load into `op_pipes` by file name and `--gpu-graph` needs them. See the shader inventory in [`docs/architecture.md`](docs/architecture.md).

```mermaid
flowchart LR
    Client["Client in WSL2"] -->|"HTTP :8085"| Proxy["wsl_proxy.py"]
    Proxy -->|"curl.exe → :8086"| Server["qwen35vk.exe (Windows)"]
    Server -->|"mmap"| GGUF[("GGUF model file")]
    Server -->|"Vulkan"| GPU[("RX 6600 VRAM")]
    Server -->|"reads .spv"| Build[("build/")]
```

## Local Interface & Invariants

- [`wsl_proxy.py`](wsl_proxy.py) — `python3 wsl_proxy.py [listen_port]` (default 8085). Listens on `127.0.0.1` and forwards `GET` and `POST` to `http://127.0.0.1:8086` by running `/mnt/c/Windows/System32/curl.exe`; answers `OPTIONS` itself with `204` and CORS headers.
- [`wsl_proxy.py:ProxyHandler._forward`](wsl_proxy.py) treats a body containing `"stream":true` (spaces removed) as SSE and relays it in 256-byte reads; otherwise it returns curl's output as `application/json` with status `200`, or `502` when curl fails. Upstream HTTP status codes are not passed through.
- The proxy accepts `Content-Length` and chunked request bodies; the target port 8086 is fixed in `TARGET_BASE`.

## Global Invariants

- The binary targets Windows x64 only: [`src/vk_backend.hpp:VkBackend::init`](src/vk_backend.hpp) loads `vulkan-1.dll`, and [`src/http_server.hpp:run_openai_server`](src/http_server.hpp) has a body only under `_WIN32` (elsewhere it returns at once).
- The engine supports one model architecture (Qwen3.5 MoE: 40 layers, 256 experts, top-8) and fixes several dimensions in code; see [`src/README.md`](src/README.md#invariants).
- Shader file names are an interface between [`shaders/`](shaders/), the build ([`scripts/build.sh`](scripts/build.sh)) and [`src/vk_backend.hpp:VkBackend::init`](src/vk_backend.hpp). Renaming a shader breaks pipeline lookup.
- `GpuGraph::PREFILL_B` in [`src/gpu_graph.hpp`](src/gpu_graph.hpp) sets the prefill chunk size and the prefill VRAM scratch; the `reserve_vram_mb` formula in `src/main.cpp` must follow it. The batch shaders take B as a push constant and have no fixed cap.
- `tools/`, `build/`, `models/`, `toktest_tmp/`, logs and binaries are git-ignored; a fresh clone needs the toolchain and model supplied locally.

## Global Side Effects

- Large GPU memory use up to `--vram-limit-mb` and a read-only mmap of the multi-GB model file.
- A TCP listener on `--host:--port` (engine) and on `127.0.0.1:<listen_port>` (proxy); the proxy starts one Windows `curl.exe` process per request.
- [`scripts/prof_run.sh`](scripts/prof_run.sh) force-kills every `qwen35vk.exe` process on the Windows host.

## System Verification

No test runner exists. On the Windows host with the GPU:

- Run: `scripts/build.sh`
- Run: `./build/qwen35vk.exe --model <model.gguf> --shaders build --self-test-only`
- Run: `./build/qwen35vk.exe --model <model.gguf> --shaders build --gpu-graph --test-batch-equiv`
- Run: `./build/qwen35vk.exe --model <model.gguf> --shaders build --gpu-graph --test-prefix-cache`
