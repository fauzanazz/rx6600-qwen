# src — `qwen35vk` engine

## Overview

Header-only C++20 engine plus two entry points. It loads a Qwen3.5-35B-A3B GGUF file, uploads dense weights to an AMD GPU through Vulkan, keeps routed experts memory-mapped on the CPU with a per-layer GPU cache, and serves an OpenAI-compatible HTTP API. The build target is Windows x64 (`vulkan-1.dll`, Winsock2).

Layering (each file includes only the files below it):

| Layer | File | Role |
| --- | --- | --- |
| Entry | [`main.cpp`](main.cpp) | CLI, self-tests, calibration, benchmarks, server launch |
| Entry | [`vk_unit_test.cpp`](vk_unit_test.cpp) | Standalone GPU matvec vs CPU check |
| Server | [`http_server.hpp`](http_server.hpp) | HTTP/SSE server, chat template, tool-call XML, prefix cache |
| Graph | [`gpu_graph.hpp`](gpu_graph.hpp) | Full-GPU decode + batched prefill, hybrid CPU/GPU MoE, KV growth |
| Engine | [`qwen35_engine.hpp`](qwen35_engine.hpp) | Weight upload, expert cache sizing, CPU reference forward, hook points |
| Backend | [`vk_backend.hpp`](vk_backend.hpp) | Vulkan device, buffers, pipelines, batched dispatch, profiler |
| Model I/O | [`gguf.hpp`](gguf.hpp), [`quants.hpp`](quants.hpp), [`iq3s_grid.hpp`](iq3s_grid.hpp), [`unicode_cats.hpp`](unicode_cats.hpp) | GGUF mmap, BPE tokenizer, CPU dequant/dot |

GLSL kernels live in [`../shaders/`](../shaders/) and load at runtime as `.spv` from the `--shaders` directory.

## Interface

### CLI ([`main.cpp:main`](main.cpp))

- Flags: `--model` (required), `--shaders` (default `build`), `--prompt`, `--prompt-file`, `--n-predict` (32), `--ctx` (2048), `--vram-limit-mb` (6200), `--threads` (8), `--dump-logits`, `--self-test-only`, `--no-self-test`, `--serve`, `--host` (`127.0.0.1`), `--port` (8085), `--top-k`, `--gpu-only-experts`, `--gpu-graph`, `--fast-q4`, `--drop-layers`, `--calibrate-cache`, `--cache-map` (`models/expert_freq.bin`), `--moe-cpu-thr` (0.15), `--moe-swap` (4), `--test-kv-grow`, `--test-batch-equiv`, `--test-prefix-cache`, `--test-moe-kl`, `--ppl`/`--ppl-ctx` (512)/`--ppl-chunks` (-1)/`--kld-base` (perplexity + KL-divergence eval matching llama-perplexity; see docs/QWEN4_PORT.md Quality).
- Exit codes: `0` success; `1` usage error or any `std::exception`; `2` GPU self-test failed; `3` NaN/Inf logits; `4` `--test-batch-equiv` failed; `5` `--test-prefix-cache` failed; `6` `--test-kv-grow` failed.

### HTTP API ([`http_server.hpp:run_openai_server`](http_server.hpp))

- `OPTIONS *` → `204` with CORS headers.
- `GET /health` → `{"status":"ok","engine":"qwen35vk"}`.
- `GET /v1/models` (also `/models`) → one model, id `qwen3.5-35b-a3b`.
- `POST /v1/chat/completions` (also `/chat/completions`) → non-stream JSON or SSE `chat.completion.chunk` events ending with `data: [DONE]`. Usage reports `prompt_tokens_details.cached_tokens`.
- Any other path → `404 {"error":"not_found"}`.
- Request keys read by [`http_server.hpp:MiniJson::parse_chat_request`](http_server.hpp): `model`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `repeat_penalty` / `repetition_penalty`, `stream`, `messages[]` (with `tool_calls`), `tools[]`. Other keys are skipped.
- `finish_reason`: `length` by default, `stop` on EOS, `tool_calls` when [`http_server.hpp:parse_tool_calls_xml`](http_server.hpp) finds calls.
- KV cache out of GPU memory ([`vk_backend.hpp:KvGrowError`](vk_backend.hpp)): during prefill → `503 {"error":{"message":…,"type":"server_error"}}`; during decode → the response ends early with `finish_reason: "length"`. The server keeps running in both cases.

### C++ types and functions

- [`gguf.hpp:GgufFile`](gguf.hpp) — `open(path)` mmaps and parses GGUF v2/v3; `req(name)` returns a `TensorInfo` or throws; `encode` is a byte-level BPE tokenizer that matches the llama.cpp QWEN35 pre-tokenizer; `decode_token` maps an id to bytes.
- [`gguf.hpp:GgmlType`](gguf.hpp), [`gguf.hpp:TensorInfo`](gguf.hpp), [`gguf.hpp:ModelConfig`](gguf.hpp) — tensor type enum, tensor descriptor (`dims[0]` = inner), model hyperparameters.
- [`quants.hpp:dequantize_row`](quants.hpp), [`quants.hpp:vec_dot`](quants.hpp) — CPU dequant and quant-row·fp32 dot for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_S` (AVX2 fast paths for `F32`, `Q4_K`, `IQ3_S`).
- [`vk_backend.hpp:VkBackend`](vk_backend.hpp) — `init(shader_dir, vram_limit_mb)`, `create_buffer` / `destroy_buffer` (VRAM-accounted), `upload_to_offset` / `download_from_offset` (64 MiB staging), `matvec`, batch API `begin_batch` → `cmd_dispatch` / `cmd_barrier` → `submit_batch` → `wait_batch`, or `submit_async` → `wait_slot` (two command-buffer slots in flight; `drain` waits for both), `op_pipes` (optional kernels by `.spv` basename), `print_memory_budget`.
- [`vk_backend.hpp:VkBuf`](vk_backend.hpp), [`vk_backend.hpp:MatvecPC`](vk_backend.hpp), [`vk_backend.hpp:FusedSwigluPC`](vk_backend.hpp) — buffer handle and push-constant blocks.
- [`qwen35_engine.hpp:Qwen35Engine`](qwen35_engine.hpp) — `load`, `forward_token`, `forward_prefill`, `reset_state`, `run_gpu_self_test`, `save_recurrent_state` / `restore_recurrent_state`; hook points `custom_forward`, `custom_prefill`, `custom_reset`, `custom_save_state`, `custom_restore_state`; knobs `active_top_k`, `gpu_only_experts`, `skip_cpu_state`, `track_exp_freq`, `reserve_vram_mb`.
- [`qwen35_engine.hpp:ThreadPool`](qwen35_engine.hpp) — persistent parallel-for (`start`, `launch`, `wait`).
- [`gpu_graph.hpp:GpuGraph`](gpu_graph.hpp) — `init(eng, ctx_cap, use_fast_q4, n_drop, cache_map_path)`, `forward_token`, `forward_batch`, `grow_kv_cache`, `reset_state`, `save_recurrent_state` / `restore_recurrent_state`, `moe_cpu_thr`. [`main.cpp:main`](main.cpp) installs these into the engine hooks when `--gpu-graph` is set.
- [`gpu_graph.hpp:quantize_tensor_q4_fast`](gpu_graph.hpp) — GGUF row → `Q4_64` (9 × `uint32` per 64 weights) for `--fast-q4`.
- [`http_server.hpp:PrefixCache`](http_server.hpp) — `prefill(eng, tokens, logits, sys_end_pos)` reuses the longest common prefix through recurrent-state checkpoints; returns the reused token count.
- [`http_server.hpp:build_qwen35_chat_tokens`](http_server.hpp) — renders messages and tools into Qwen3.5 chat-template token ids; ends with the `assistant\n<think>\n` generation prompt.
- [`http_server.hpp:sample_token`](http_server.hpp) — greedy when `temperature <= 1e-4`, else top-k 64 + top-p.

## Invariants

- Layer kind is fixed: layer `l` is full attention when `(l + 1) % full_attn_interval == 0` (10 of 40), else Gated DeltaNet linear attention ([`qwen35_engine.hpp:Qwen35Engine::load`](qwen35_engine.hpp)).
- `norm_zero_centered` comes from `|mean(output_norm.weight)| < 0.35`; `ssm_a_is_neg_exp` comes from `blk.0.ssm_a[0] < 0` ([`qwen35_engine.hpp:Qwen35Engine::load`](qwen35_engine.hpp)).
- GGUF header must be `GGUF` magic, version 2 or 3; tensor data starts at `align_up(header_end, general.alignment)` (default 32) ([`gguf.hpp:GgufFile`](gguf.hpp)).
- Row length must be a multiple of the type block size (32 for `Q8_0`, 256 for K-quants and `IQ3_S`); extra elements are dropped ([`gguf.hpp:TensorInfo`](gguf.hpp), [`quants.hpp:dequantize_row`](quants.hpp)).
- Packed block sizes are `static_assert`ed: `Q8_0`=34, `Q4_K`=144, `Q5_K`=176, `Q6_K`=210, `IQ3_S`=110 bytes ([`quants.hpp:BlockQ8_0`](quants.hpp)).
- [`iq3s_grid.hpp:iq3s_grid`](iq3s_grid.hpp) must stay identical to the table in [`../shaders/iq3s_grid.glsl`](../shaders/iq3s_grid.glsl).
- `VkBackend::init` throws when `vulkan-1.dll` is missing, no physical device exists, a required entry point is missing, or the GPU lacks `VK_KHR_shader_integer_dot_product`. `matvec_{f32,q8_0,q4_k,q5_k,q6_k,iq3_s}.spv` and `fused_swiglu_{q8_0,q4_k,iq3_s}.spv` must exist at init; other `.spv` files load into `op_pipes` only if present ([`vk_backend.hpp:VkBackend::init`](vk_backend.hpp)). `--gpu-graph` then looks up ~30 of them with `op_pipes.at`, so a missing one throws `std::out_of_range` (exit 1); only `matvec_q4_fast` is optional there ([`gpu_graph.hpp:GpuGraph::forward_token`](gpu_graph.hpp), [`gpu_graph.hpp:GpuGraph::forward_batch`](gpu_graph.hpp)).
- `create_buffer` throws `VRAM limit exceeded` when tracked device-local allocation would pass `--vram-limit-mb` ([`vk_backend.hpp:VkBackend::create_buffer`](vk_backend.hpp)).
- Push-constant range is 64 bytes; C++ push-constant structs must match shader layouts ([`vk_backend.hpp:VkBackend::init`](vk_backend.hpp)).
- A batch has at most 32 matvec and 16 fused descriptor sets; the indices are not bounds-checked ([`vk_backend.hpp:VkBackend`](vk_backend.hpp)). `cmd_copy_staged` throws on 64 MiB staging overflow.
- `GpuGraph::PREFILL_B = 1024` is the largest prefill chunk; the batch shaders take B as a push constant and have no fixed cap. `forward_batch` splits input into equal chunks of at most `PREFILL_B` (at least two when the hybrid prefill is pipelined) ([`gpu_graph.hpp:GpuGraph::PREFILL_B`](gpu_graph.hpp)).
- The `reserve_vram_mb` formula in [`main.cpp:main`](main.cpp) is `276 MiB base + KV (10 layers × 2 (K, V) × min(ctx, 8192) × 72 uint32) + prefill scratch ((PREFILL_B − 64) × ~64300 floats)`, minus 320 MiB (floored at 0) under `--fast-q4`; it must track the buffer sizes in [`gpu_graph.hpp:GpuGraph::init`](gpu_graph.hpp).
- KV cache starts at `min(ctx, 8192)` tokens and grows only up to `graph_max_ctx`; `grow_kv_cache` keeps `min(valid_tokens, old kv_cap)` tokens and may shrink expert caches, never below 8 slots per layer ([`gpu_graph.hpp:GpuGraph::grow_kv_cache`](gpu_graph.hpp)). Free memory is the smaller of the `--vram-limit-mb` room and the driver budget (`VK_EXT_memory_budget`) minus 128 MiB. If the grow cannot fit even at 8 slots, it throws `KvGrowError` before it frees the old buffer. If the allocation itself fails, it retries once at 8 slots, then restores the old KV size and contents and throws `KvGrowError`; dropped expert slots stay dropped.
- Expert cache size: `slots_per_layer = min(n_experts, avail / (n_layers * slot_bytes))`, `avail = vram_limit - vram_allocated - reserve_vram_mb` ([`qwen35_engine.hpp:Qwen35Engine::load`](qwen35_engine.hpp)).
- `run_moe` uses fixed stack arrays: `n_experts <= 256`, `n_experts_used <= 8`; `--top-k` applies only when `0 < top_k <= n_experts_used` ([`qwen35_engine.hpp:Qwen35Engine`](qwen35_engine.hpp)).
- `--moe-cpu-thr >= 1` disables the hybrid CPU expert path in the GPU graph. With a lower value, prefill of `PIPE_MIN_TOKENS` (64) or more tokens runs its chunks as up to 4 lanes in [`gpu_graph.hpp:GpuGraph::forward_batch`](gpu_graph.hpp): while the GPU runs one lane's layer, a CPU worker thread computes another lane's uncached experts, and up to two layer steps are in flight. Shorter prefill (and decode without host sync) costs one GPU round trip per layer (route-record readback) plus one more for each layer with CPU experts ([`gpu_graph.hpp:GpuGraph::hyb_mid`](gpu_graph.hpp), [`gpu_graph.hpp:GpuGraph::hyb_end`](gpu_graph.hpp)). Decode with host sync keeps one submit per token: [`../shaders/moe_hostsync.comp`](../shaders/moe_hostsync.comp) publishes each layer's route record to host memory and spins inside the command buffer for the CPU result ([`gpu_graph.hpp:GpuGraph::hs_host_loop`](gpu_graph.hpp)). Host sync needs `VK_AMD_device_coherent_memory` and Vulkan memory-model device scope ([`vk_backend.hpp:VkBackend::has_host_sync`](vk_backend.hpp)); without them, or with `QWENVK_NO_HOSTSYNC`, decode uses the fence path. A GPU wait gives up after `HS_MAX_ITER` polls (0.2-0.5 s, below the 2 s Windows TDR); that token then skips its remaining CPU results and prints a `[HYBRID] warning`. Dropped uncached weight per token-layer stays `<= moe_cpu_thr`.
- With `--moe-cpu-thr < 1`, init re-encodes every uncached IQ3_S expert matrix to `BlockQ4S` and every uncached IQ3_XXS matrix to the Q4X code in the same block layout (both lossless; Qwen3.5 ~9.2 GiB RAM, Qwen4 ~9.0 GiB, 5-10 s) and touches the other uncached expert pages once ([`gpu_graph.hpp:GpuGraph::prepare_cpu_experts`](gpu_graph.hpp)); KV growth does the same for experts it evicts from VRAM.
- `--moe-swap N` (decode only, needs `--moe-cpu-thr < 1`): the route records feed an EMA score per (layer, expert). After each decode token, [`gpu_graph.hpp:GpuGraph::swap_decide`](gpu_graph.hpp) picks up to `N` layers whose best uncached expert scores more than 1.2x their worst cached one, at most one pending swap per layer. A worker thread ([`gpu_graph.hpp:GpuGraph::swap_worker`](gpu_graph.hpp)) copies the incoming expert from the GGUF to host staging and re-encodes the outgoing one to `BlockQ4S` during the next token; the token after that records the staging copy and the `exp_map` update ([`gpu_graph.hpp:GpuGraph::swap_apply`](gpu_graph.hpp)). `grow_kv_cache` cancels pending swaps ([`gpu_graph.hpp:GpuGraph::swap_cancel`](gpu_graph.hpp)). The swaps stay across requests; prefill uses the swapped cache but never swaps.
- CPU experts use int8 activations (`Q8_K`) with AVX2 dots ported from ggml ([`quants.hpp:vec_dot_q8k`](quants.hpp), [`quants.hpp:RowDot`](quants.hpp)); the down projection uses 8-row tiles ([`quants.hpp:dotn_q8k_rows8`](quants.hpp)). [`cpu_dot_test.cpp`](cpu_dot_test.cpp) checks them against a float reference (build and run line: [`docs/HANDOFF.md`](../docs/HANDOFF.md#verification-recipes)).
- `ThreadPool::launch` must be followed by `wait()` before the next `launch` (single caller); idle workers spin for 3 ms before they sleep ([`qwen35_engine.hpp:ThreadPool`](qwen35_engine.hpp)).
- `--drop-layers N` skips only linear-attention layers with `2 <= l <= L-3`; all full-attention layers stay ([`gpu_graph.hpp:GpuGraph::init`](gpu_graph.hpp)).
- Recurrent checkpoints must be exactly `buf_conv_st.size + buf_ssm_st.size` bytes; `restore_recurrent_state` silently ignores a size mismatch ([`gpu_graph.hpp:GpuGraph::restore_recurrent_state`](gpu_graph.hpp)).
- `PrefixCache` holds at most 8 checkpoints (`MAX_CKPTS`) and on overflow evicts the second-oldest, so the first checkpoint stays. It saves a checkpoint at each 2048-token boundary (`STRIDE`), at `sys_end_pos` (if `>= 64`), at the prompt end and after generation; never below position 64. It never reuses the final prompt token ([`http_server.hpp:PrefixCache`](http_server.hpp), [`http_server.hpp:run_openai_server`](http_server.hpp)).
- Prefix reuse needs `--gpu-graph`: without the `custom_save_state` / `custom_restore_state` hooks, `PrefixCache::prefill` does a full prefill each request and reports 0 cached tokens ([`qwen35_engine.hpp:Qwen35Engine::has_prefix_cache_support`](qwen35_engine.hpp)).
- `--calibrate-cache` collects expert frequencies in `run_moe` (CPU path) or in `GpuGraph::hyb_mid` with `moe_cpu_thr` forced to 0 (`--gpu-graph`); [`main.cpp:main`](main.cpp) exits 1 if nothing was recorded. The map file is `n_layers × 256` `float32`; [`gpu_graph.hpp:GpuGraph::init`](gpu_graph.hpp) silently falls back to router-weight L2-norm ranking when `--cache-map` is missing or the wrong size.
- `--test-*` flags, `--fast-q4`, `--drop-layers`, `--cache-map`, `--moe-cpu-thr` and `QWENVK_SEQ_PREFILL` act only with `--gpu-graph`; `--gpu-only-experts` acts only without it ([`main.cpp:main`](main.cpp)). `--top-k` can only lower K below `n_experts_used`.
- Prompts with `>= max_ctx` tokens are cut from the front to `max_ctx - 64` tokens ([`http_server.hpp:run_openai_server`](http_server.hpp)).
- When streaming with tools, text that could start `<tool_call>` is held back so raw tool XML never reaches the client ([`http_server.hpp:run_openai_server`](http_server.hpp)).
- The server answers one connection at a time (single accept loop, `Connection: close`); receive timeout 5 s, send timeout 30 s ([`http_server.hpp:run_openai_server`](http_server.hpp)).
- Self-test pass criteria: engine `cos > 0.99999` and `max_err < 1e-3` ([`qwen35_engine.hpp:Qwen35Engine::run_gpu_self_test`](qwen35_engine.hpp)); unit test `cos > 0.999999` and `max_err < 1e-3` ([`vk_unit_test.cpp:test_type`](vk_unit_test.cpp)).

## Side Effects

- Memory-maps the GGUF file read-only (`MapViewOfFile` on Windows, `mmap` on POSIX); tensor pointers point into the mapping ([`gguf.hpp:GgufFile::open`](gguf.hpp)).
- Loads `vulkan-1.dll` and reads `.spv` files from `--shaders` ([`vk_backend.hpp:VkBackend::init`](vk_backend.hpp)).
- Allocates device-local VRAM for weights, expert caches, KV cache, state and scratch, plus persistently mapped host-visible buffers; no teardown path exists, the driver frees all at process exit ([`vk_backend.hpp:VkBackend::create_buffer`](vk_backend.hpp)).
- Blocking queue submits with fence waits for every upload, download and batch, except the pipelined hybrid prefill (two batches in flight); uploads, downloads, `copy_device_buffer`, `matvec` and `forward_token` / `forward_batch` call `drain` first ([`vk_backend.hpp:VkBackend::drain`](vk_backend.hpp)).
- Starts `--threads` worker threads ([`qwen35_engine.hpp:ThreadPool::start`](qwen35_engine.hpp)); decode runs cold experts on them. The first pipelined hybrid prefill starts a second pool (`prefill_pool`, `max(--threads, cores − 2)` threads) that one CPU worker thread uses for the cold experts ([`gpu_graph.hpp:GpuGraph::run_cpu_experts`](gpu_graph.hpp)).
- Opens a TCP listener on `--host:--port` via Winsock2 ([`http_server.hpp:run_openai_server`](http_server.hpp)).
- Reads `--prompt-file` and `--cache-map`; writes `--dump-logits` and `--calibrate-cache` (binary `float32`) ([`main.cpp:main`](main.cpp), [`gpu_graph.hpp:GpuGraph::init`](gpu_graph.hpp)).
- Environment variables: `QWENVK_PROF` enables per-dispatch GPU timestamps and `[PROF]` logs ([`vk_backend.hpp:VkBackend`](vk_backend.hpp)); `QWENVK_SEQ_PREFILL` forces per-token prefill ([`main.cpp:main`](main.cpp)); `QWENVK_NO_HOSTSYNC` forces the fence-based hybrid MoE decode handoff ([`gpu_graph.hpp:GpuGraph::init`](gpu_graph.hpp)); `QWENVK_DUMP_PROMPT=<path>` writes prompt token ids as `int32`, `QWENVK_DUMP_LOGITS=<path>` writes prefill logits as `float32` for each request ([`http_server.hpp:run_openai_server`](http_server.hpp)).
- Logs to stdout with tags `[ENGINE]`, `[VK]`, `[GPU-GRAPH]`, `[SELF-TEST]`, `[SERVER]`, `[REQ n]`, `[PROF]`; errors to stderr.

## Verification

No test runner exists. Build with [`../scripts/build.sh`](../scripts/build.sh) (`vk_unit_test.exe` needs the manual command in the [root README](../README.md#build-cross-compile-from-wsl2-to-windows-x64)), then run on the Windows host with the GPU:

- Run: `./build/vk_unit_test.exe` (reads shaders from `build`; exit 0 = all types pass)
- Run: `./build/qwen35vk.exe --model <model.gguf> --shaders build --self-test-only` (exit 2 = shader mismatch)
- Run: `./build/qwen35vk.exe --model <model.gguf> --shaders build --gpu-graph --test-batch-equiv` (exit 4 = batch/decode mismatch)
- Run: `./build/qwen35vk.exe --model <model.gguf> --shaders build --gpu-graph --test-prefix-cache` (exit 5 = prefix-cache mismatch)
