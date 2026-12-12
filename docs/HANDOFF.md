# Handoff — qwen35vk (2026-12-12)

## Goal

Run `Qwen/Qwen3.5-35B-A3B` (IQ3_XS GGUF) and, since 2026-12-12, `Qwen4-35B-A3B` (`qwen4exp`, UD-IQ3_XXS GGUF), both text only, on an AMD RX 6600 (8 GB) with this custom Vulkan engine, and use them as coding-agent models in `pi`. The user wants speed (targets: 100 tok/s decode, 1000 tok/s prefill), a 256K context, and quality close to llama.cpp. Qwen3.5 stays supported; new work goes to Qwen4, and the live server serves Qwen4. Qwen4 port notes, quality tables and the optimization log: [`QWEN4_PORT.md`](QWEN4_PORT.md).

User rules: keep important files in `~/github/rx6600-qwen/`, never in `/tmp`. Commit only when the user asks. The user writes in Indonesian or English.

## Environment

- Windows host: Ryzen 5 5600X (6C/12T, AVX2), 32 GB RAM, RX 6600 (gfx1032). Driven from WSL2; WSL has no ROCm and no `/dev/kfd`, so the engine is a **Windows** exe (Vulkan), cross-compiled from WSL.
- Repo: `~/github/rx6600-qwen`, branch `main`; all commits are pushed to GitHub.
- Models (keep them on `C:`: the Windows exe would read a WSL path through 9P, which is slow for a 16 GB mmap):
  - Qwen4: `C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` (2 shards; pass the first).
  - Qwen3.5 (16 GB): `C:/Users/mfauz/qwen35-vk-engine/models/Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf`. The old folder `/mnt/c/Users/mfauz/qwen35-vk-engine` is otherwise superseded; do not edit code there.
- Toolchain (git-ignored): `tools/vktools/{zig,glslang,include}`.

## Build and run

```bash
cd ~/github/rx6600-qwen
scripts/build.sh            # all shaders + build/qwen35vk.exe (~22 s); "exe" = exe only
BUILD_DIR=build_dev scripts/build.sh   # the same into build_dev/ (dev builds; the live server runs build/)
```

Live services (`o2ctl services list`; `o2ctl` exists only in the agent bash tool, not in eval `sh()`). Services started in an earlier agent session showed `exited` in the next one, so expect to restart them in a new session.

- `qwen35vk-proxy` — `python3 wsl_proxy.py 8085`: WSL `127.0.0.1:8085` → Windows `127.0.0.1:8086` (uses Windows `curl.exe`).
- `qwen35vk-server` — started from the repo; serves **Qwen4** since 2026-12-12:

```bash
./build/qwen35vk.exe --model C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  --shaders build --serve --host 127.0.0.1 --port 8086 --gpu-graph --top-k 8 \
  --ctx 262144 --vram-limit-mb 5300 --threads 8 --no-self-test
```

Qwen4 notes: the code default `--moe-cpu-thr` is 0.12 for `qwen4exp` (0.15 for Qwen3.5), and `--fast-q4` has no effect on Qwen4. The limit is 5300 MiB, not 6048, because of the VRAM budget (restart rule 6): at 5300 the server caches 50 experts per layer and allocates 5259 MiB.

Qwen3.5 server (the earlier live config; stop the Qwen4 server first, same port; 6048 MiB also needs the budget):

```bash
./build/qwen35vk.exe --model C:/Users/mfauz/qwen35-vk-engine/models/Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf \
  --shaders build --serve --host 127.0.0.1 --port 8086 --gpu-graph --fast-q4 --top-k 8 \
  --ctx 262144 --vram-limit-mb 6048 --threads 8 --no-self-test --moe-cpu-thr 0.15
```

For Qwen3.5, `--moe-cpu-thr 0.15` is the code default (correct on the probes; with the default `--moe-swap 4`: 47–48 tok/s decode on 513 tokens after a pause, 42.7 / 43.9 / 40.6 tok/s at 12K / 23K / 52K context). `--moe-cpu-thr 1.0` skips the CPU work but gives wrong answers on some prompts (see "Hybrid MoE"); `0.10` is closer to exact. Use `--threads 8` (threads sweep below).

`pi` uses provider `qwen35vk` in `~/.pi/agent/models.json` (`http://127.0.0.1:8085/v1`, reasoning on, 262144 context) with two models, `qwen4-35b-a3b` and `qwen3.5-35b-a3b`. The server ignores the request's `model` field, so both names reach the model the server loaded; `/v1/models` reports that one. No default model is set; select it with `pi --model qwen35vk/qwen4-35b-a3b`.

The Qwen4 entry has a `thinkingLevelMap`: `off`→`off`, `low`→`low`, `medium`→`high`, `high`→`high`, `xhigh`→`xhigh`, `minimal` hidden. The Qwen4 chat template accepts only `xhigh`, `high`, `low` and `off` (default `high`). Without the map, `pi` sends its default `medium`, the server answers HTTP 400 "Unexpected reasoning effort medium", and `pi` shows "Stream ended without finish_reason" (the proxy always answers 200 in stream mode).

Restart rules (all learned the hard way):

1. Stop the service, then `/mnt/c/Windows/System32/taskkill.exe /F /IM qwen35vk.exe`, then wait ~4 s. A killed process holds VRAM for a few seconds; a start before that fails with `vkAllocateMemory -2`.
2. Start servers as `o2ctl` services. Processes detached with `&` die with the parent shell.
3. Env vars reach the Windows exe only through `WSLENV=NAME1:NAME2 NAME1=... ./build/qwen35vk.exe`.
4. The Windows command line has a 32K limit; use `--prompt-file` for long CLI prompts.
5. If `lld-link: Permission denied` appears, the exe is still running; kill it and rebuild.
6. Other Windows apps share the 8 GB (on 2026-12-12 `dwm.exe` held ~3 GB; Steam, Chrome, Discord and Edge WebView held ~1.2 GB more). The startup line `[VK] Heap[0] DEVICE_LOCAL: usage=... / budget=...` shows what is left. `vkAllocateMemory -2` at startup with no old `qwen35vk.exe` running means `--vram-limit-mb` is above that budget (6048 failed against a 5750 MiB budget); lower the limit.

## Current performance — Qwen4 (2026-12-12, details in `QWEN4_PORT.md` "Optimization log")

| Metric | Value |
|---|---|
| Decode (256 tokens after `bench_prime.txt`, `toktest_tmp/goal_bench.sh decode`) | 31.1 tok/s median of 3 at `--vram-limit-mb 6048` (64 cached experts/layer); 28.6 and 30.8 tok/s (2 runs) at 5300 (50/layer) |
| Prefill (`long12k.txt`, 11586 tokens, `goal_bench.sh prefill`) | 534 tok/s median of 3 at 6048; 462–485 tok/s at 5300 (one outlier run at 342) |
| Live server at 5300, `pi` traffic | decode 28–30 tok/s; 1.4K-token prompts prefill at 380–419 tok/s; the prefix cache reuses the earlier turn (17–18 new tokens) |
| Quality vs llama.cpp F16 (`debug/ppl/run_ours.sh`, ctx 512, 20 chunks) | wikitext KLD 0.0426 (limit 0.0484), same top token 91.3%; code-corpus KLD 0.0110, same top token 97.8% |

Limits found by the optimization goal (25 attempts, 9 novel techniques kept): decode is GPU-bound (dense weight reads alone take ~18.5 ms per token, a ~54 tok/s ceiling); prefill is bound by the CPU experts and the GPU kernels at the same time.

## Qwen3.5 performance (`--moe-cpu-thr 0.15 --moe-swap 4`)

| Metric | Value |
|---|---|
| Decode | 47–48 tok/s short ctx (513 tokens); 42.7 / 43.9 / 40.6 tok/s at 12K / 23K / 52K context (257 tokens) |
| Prefill (fresh prompt, `toktest_tmp/bench.sh`, `--threads 8` like the live server) | TTFT 18.7 s @11.6K (619 tok/s), 79.8–80.3 s @51.6K (643–647 tok/s, 4 runs). The CPU computes uncached experts for 88–94% of the token-layers and is the limit: at 51.6K the CPU worker is busy 65 s of 80 s, and the host waits 48 s on GPU fences in total (mostly while the CPU worker runs) |
| `--test-batch-equiv` | `cos=0.984`, top-1 match. 4.5K-token prefill logits vs the `QWENVK_SEQ_PREFILL` reference: KL 1.5e-5, same top-1 |
| VRAM | ~6006 MiB of 6048 limit; 79/256 experts per layer cached (freq-calibrated, `models/expert_freq.bin`; the `PREFILL_B = 1024` scratch took 4 slots from the 83 cached before) |

Prefill changes since the 112.7 s @51.6K measurement: wave32 batched attention with double-buffered fp16 V tiles and a transposed P·V pass (`shaders/op_full_attn_batch.comp`), KV growth in one pass, an LDS-tiled `gemm_f32` for the router and `ssm_ab` GEMMs, an 8-row CPU down-projection tile (`dotn_q8k_rows8` in `src/quants.hpp`, Q4S and Q4_K experts), up to 4 lanes with one CPU worker thread and its own thread pool (`prefill_pool`), and two GPU steps in flight (`VkBackend::submit_async`).

Optimizations already done this session: command-buffer batching (1 submit per token), fused SwiGLU, subgroup-parallel + split-K decode attention, batched prefill with int8 GEMMs (`gemm_i8.comp`, `gemm_q4_i8`), int8 QK prefill attention, 3-pass GDN (`op_gdn_prep_batch` / `op_gdn_step_batch` CW=64 / `op_gdn_out_batch`), MoE prepass, prefix caching with recurrent-state checkpoints, dynamic KV growth to 256K, parallel router top-K (`op_router_topk.comp`), vec4 F32 matvec (`matvec_f32.comp`), GQA-shared decode attention (`op_full_attn.comp`: one workgroup per KV head; per 256-position block, thread t scores position t for the 8 Q heads, then thread d accumulates output dim d over the block's V rows; split-K into up to 40 chunks of about 64 or more positions). Microbench at 52K positions: 710 µs (subgroup kernel) → 420 µs per layer. Prefill: two-lane pipelined hybrid MoE with `PREFILL_B = 1024` (`forward_batch`), lazy-rescale batched attention (`op_full_attn_batch.comp`), multi-token Q4S / Q4_K CPU dots, parallel CPU quantize and accumulate: TTFT 81.5 → 22.7 s at 11.6K and 274 → 113 s at 51.6K.

Correctness fixes this session (keep them): exact qwen35 pre-tokenizer (`src/gguf.hpp`, `src/unicode_cats.hpp`; token IDs match llama.cpp on 5 cases incl. a 14,812-token pi prompt), chat template renders tool JSON like the official `tojson`, server echoes the prefilled `<think>\n` opener, repetition penalty is opt-in (default 1.0 like llama.cpp), `parse_tool_calls_xml` closes the arguments object (it returned `{"path":"..."` without `}`, so `pi` rejected every tool call).

## Hybrid MoE (option B, `--moe-cpu-thr`) — status after the speed pass (measured on Qwen3.5)

**Root cause of the quality regression** (proven): the GPU graph routes only among the experts cached in VRAM (83 per layer then, 79 now). On a 33-token chat prompt, 39% of the true top-8 router weight went to uncached experts on average. This gave the "How can …" / broken-text replies in pi. `--moe-cpu-thr 0.15` fixes it: the CPU computes the uncached experts of the tokens that need them.

**Design** (`src/gpu_graph.hpp`, `shaders/op_router_topk.comp`, `shaders/moe_hostsync.comp`): `op_router_topk` computes the exact top-K per token. If the uncached share is <= thr it routes among the cached experts (as before); otherwise the cached experts keep their true weight, the smallest uncached experts are dropped while the dropped weight stays <= thr, and the rest are marked for the CPU in a 32-float route record per token (layout in the shader). The CPU computes those experts (`run_cpu_experts`) while the GPU runs the cached ones, then the GPU adds the CPU result to `h`.

- Prefill of 64 or more tokens (`forward_batch`): the chunks (at least two) run as up to `NLANE` (4) lanes, one layer apart, admitted one per round. Each round visits the lanes oldest first; a step waits for that lane's earlier steps and its last CPU job, then submits its attention + GPU MoE and the readback of `hnorm` + route records (`hyb_readback`) with `submit_async`, so up to two steps are in flight in the two command-buffer slots of `VkBackend`. When a step retires (its fence), the host reads its route records and queues the lane's CPU experts to one CPU worker thread (`run_cpu_experts` into `buf_cpu_add[z]`, FIFO, on `prefill_pool`). The lane's next step adds them to `h` (`op_add`). `h` of a lane that is not on the GPU is parked in `buf_h_park[z]`. Each command buffer starts with a full memory barrier, so the GPU still runs the steps in submit order; an older lane is always ahead, so the KV and recurrent state of a layer are written before the next chunk reads them. With the same chunk split the logits are bitwise equal to the one-in-flight schedule.
- Shorter prefill, and decode without host sync: `hyb_mid` ends the submit and reads back `hnorm` + the route records; `hyb_end` submits the GPU MoE, runs the CPU experts at the same time, waits, then records `op_add`. Two fence round trips per CPU layer.
- Decode with host sync (default when the device has `VK_AMD_device_coherent_memory` + memory-model device scope): one submit per token. `moe_hostsync.comp` mode 0 copies each layer's record + `hnorm` into GPU-uncached host memory (`buf_hs_out`) and releases a sequence flag; the host (`hs_host_loop`) spins on that flag, computes the CPU experts and releases the result in the BAR (`buf_hs_in`); mode 1 spins on the GPU until then, mode 2 adds it to `h`. A GPU wait gives up after `HS_MAX_ITER` polls (0.2–0.5 s, below the 2 s Windows TDR); that token then skips its remaining CPU results and prints `[HYBRID] warning`. `QWENVK_NO_HOSTSYNC=1` forces the fence path.
- CPU expert weights: with thr < 1, init re-encodes every uncached IQ3_S expert matrix to `BlockQ4S` (`prepare_cpu_experts`, `src/quants.hpp`): a lossless 4-bit form (`q = (v + 15) / 2`, per-32 scale `2*scale+1`) whose int8 dot needs no grid lookups. Cost: ~9.2 GiB RAM (working set 17.4 GiB instead of 15.4 GiB on a 32 GB host) and ~5 s startup. Other uncached expert pages (Q4_K / Q8_0 down and gate parts) are touched once. KV growth re-runs this for experts it evicts from VRAM.

**Speed, measured on `toktest_tmp/bench.sh`** (`bench_prime.txt`, 30-token prompt, `--ctx 262144`, `--threads 8`, 129-token decode, two runs each):

| Metric | thr 1.0 | thr 0.15 first session | thr 0.15, fence handoff (`QWENVK_NO_HOSTSYNC=1`) | thr 0.15, host sync (current) |
|---|---|---|---|---|
| Decode, 129 tokens | 47.1 tok/s | 6.0 tok/s (64 tok) | 30.7 tok/s | 40.4 tok/s |
| Decode, 513 tokens | 46.2 tok/s | — | — | 37.4 tok/s (CPU on 91% of token-layers, CPU experts 7.4 ms/token) |
| Submits per decode token | 1 | ~70 | ~74 | 1 |
| Batch prefill 128 / 512 / 2048 tok (`--test-batch-equiv`) | — / — / 865 tok/s | — / — / 46 tok/s | same as host sync (prefill never uses it) | 314–321 / 283–293 / 251–252 tok/s |
| `--test-batch-equiv` cos / top-1 | 0.99275 / match | — | same | 0.98954 / match |

Decode varies with CPU clock: back-to-back runs give 37–40 tok/s (CPU expert time 735–960 ms per 128 tokens); right after CPU-heavy runs (e.g. `--test-batch-equiv`) it is 37–38. Measure after a 30 s pause.

What gave the gain, in order:

1. CPU expert math in int8: `hnorm` and SwiGLU activations are quantized to `Q8_K`; `vec_dot_q8k` is the ggml AVX2 IQ3_S / Q4_K × Q8_K dot (`src/quants.hpp`). `RowDot` unpacks a row once when several tokens use the same expert (prefill). Checked by `src/cpu_dot_test.cpp` (AVX2 and scalar).
2. `ThreadPool` (`src/qwen35_engine.hpp`): workers spin 3 ms before they sleep, and the caller works too. Decode launches about 60 short jobs per token; the condition-variable wake-up cost more than the jobs.
3. Greedy drop of the smallest uncached experts (see Design): ~33% fewer CPU expert-tokens.
4. The GPU MoE is submitted before the CPU experts start, so both run at the same time.
5. Route decision on the GPU (`op_router_topk` writes the record): the host no longer recomputes top-K from 257 logits per layer, and host sync can hand the record over without a readback.
6. In-submit host sync (`moe_hostsync.comp`): 30.7 → 40.4 tok/s. Probes (`toktest_tmp/syncprobe.cpp`, `tlprobe.cpp`) showed a fence round trip costs ~90–100 µs and a timeline-semaphore ping-pong ~85 µs, but a GPU↔host spin on device-uncached memory ~17–27 µs. The GPU must read the host's result in a dispatch after its wait (with a barrier between): a load in the waiting dispatch can hit a stale L0 line.
7. Pre-faulting the uncached expert pages at init: decode took ~690K first-touch page faults per 128 tokens of the 16 GB mapping, about half the CPU layer time (~33 → ~38 tok/s).
8. Q4S copies (eager, at init): CPU expert time 914 → 737 ms per 128 tokens, decode 38.4 → 40.3 tok/s. The first try re-encoded lazily on first use and was 10–25% slower (page faults + cold copies); eager re-encode while dropping the GGUF pages fixed that. Prefill unpacks each Q4S row once per expert with AVX2 (`RowDot::set_q4s`): 2048-token batch prefill 236 tok/s with IQ3_S rows → 251 tok/s (a scalar unpack gave 157). With unpacked rows forced, Q4S and IQ3_S logits are bitwise equal; normal runs differ only by float summation order (prefill logits KL 4e-5, same argmax).
9. Threads sweep (64-token decode, host sync, pre-faulted): 5 → 39.0, 6 → 40.0, 8 → 40.2, 10 → 37.0 tok/s. 8 is best on the 6-core / 12-thread CPU.

`--calibrate-cache` works with `--gpu-graph` (exact routing forced, uses batch prefill, `--prompt-file` replaces the corpus). A map recalibrated on code+prose text gave slower decode (29.5 vs 32.2 tok/s) and worse code KL (0.033 vs 0.031) but better prose KL (0.045 vs 0.050) than the shipped `models/expert_freq.bin`; it was not kept.

**Quality** (`--test-moe-kl`, teacher-forced, 256 tokens, mean KL vs exact / top-1 agreement, shipped `models/expert_freq.bin`; rows marked * measured on the final binary, the others on the first-session build):

| thr | code text | prose text |
|---|---|---|
| 1.0 (cache only) * | 0.170 / 84.8% | 0.356 / 71.5% |
| 0.15 without drop | 0.021 / 94.9% | 0.026 / 94.5% |
| 0.15 with drop (current code) * | 0.030 / 93.4% | 0.045 / 92.2% |
| 0.10 with drop * | 0.017 / 96.5% | 0.032 / 92.6% |
| 0.05 with drop | 0.009 / 97.3% | 0.013 / 94.1% |

The drop trades some quality for speed; `--moe-cpu-thr 0.10` with drop is about as close to exact as 0.15 was without it. Host-sync decode gives the same 129 tokens as the fence path (byte-identical output).

Probe vs llama.cpp (token 353 with p=1.0): thr 0.15 with drop gives 353 p=1.000 on both pi prompts; thr 1.0 gives 628 p=0.93 on the "short" prompt (wrong).

**Tried and rejected:** spin-polling the fence in `wait_batch` (no gain); timeline semaphores for the handoff (~85 µs per ping-pong, no better than fences).

**Expert swapping** (`--moe-swap N`, default 4, decode only; `swap_decide` / `swap_worker` / `swap_apply` in `src/gpu_graph.hpp`): the VRAM cache follows the text. Each route record adds the exact top-K weights to an EMA score per (layer, expert), half-life 64 tokens. After each decode token, up to N layers whose best uncached expert scores more than 1.2x their worst cached one get a swap (at most one pending per layer). During the next token a worker thread copies the incoming expert from the GGUF to host staging and re-encodes the outgoing one to Q4S; the token after that records the staging copy and the `exp_map` update. KV growth cancels pending swaps. Swaps stay across requests; prefill uses the swapped cache but does not swap.

Policy choice: replay of real routing traces (`QWENVK_DUMP_ROUTES=<file>` dumps them; `toktest_tmp/routesim.py`, `sim2.py`–`sim4.py`) gave CPU expert-tokens per decode token of 79–113 for the static cache and 32–53 for 4 swaps with the 2-token lag (pi trace 42). 8 swaps saved a few more but kept the worker busy ~90% of the time.

| 513-token decode, thr 0.15, 30 s pause before each run | swap 0 | swap 4 |
|---|---|---|
| `bench_prime.txt` | 41.4 tok/s, CPU on 91% of token-layers, 112 CPU expert-tokens/token | 43.7 / 44.0 tok/s, 63–64%, 55 |
| `kl_code.txt` as prompt | 40.1 tok/s, 87%, 114 | 42.3 tok/s, 50%, 38 |
| `kl_prose.txt` as prompt | 42.7 tok/s, 80%, 80 | 42.9 tok/s, 47%, 36 |

129 tokens with swap 4: 44.5 tok/s. Earlier the same day, runs without the pause gave 35–39 tok/s for both settings: the machine state moves decode by about ±10%, so compare settings back to back after a pause. With swaps at 0.15, `--test-moe-kl` gives code KL 0.029 / top-1 93.4% and prose 0.037 / 90.2% (static cache: 0.030 / 0.045). `--test-batch-equiv`: cos 0.9900, same top-1. Its batch prefill numbers (578 / 610 / 464 tok/s for 128 / 512 / 2048 tokens) come after the sequential phase has swapped the cache to the same text, so they overstate a cold prefill. `--test-kv-grow` passes.

Swap overhead is not the limit: with temporary toggles that skipped the staging copy or all worker work, decode stayed at 37–39 tok/s, inside the noise of the base runs (35–39).

**Where the time goes now** (513-token decode at 0.15, `--moe-swap 4`, per token): ~23 ms. The host waits ~16–18 ms for the GPU (`sync`) and computes CPU experts ~2.4–3.9 ms; the swap worker uses ~12 ms of its own thread. Prose shows the limit: swaps cut CPU ms per token from 4.8 to 2.4, but `sync` grew by 1.9 ms, so decode stayed at 42.7–42.9 tok/s. In most layers the GPU's own work (shared expert + cached experts, then the next layer) now ends after the CPU, so the GPU is the main limit; thr 1.0 (no CPU work) gave 47 tok/s. Next ideas, by expected gain: (a) faster GPU decode kernels (the ~21 ms GPU floor reads ~1.8 GB per token, ~38% of the 224 GB/s VRAM bandwidth); (b) cut CPU time per CPU layer (~0.15 ms, bandwidth-bound Q4S reads), which still sets the GPU wait in CPU-heavy layers; (c) for prefill, stream the needed uncached experts to the GPU instead of computing them on the CPU.

## Verification recipes

- Qwen4 speed: `toktest_tmp/goal_bench.sh decode|prefill [runs=3] [pause_s=30] [extra flags]` (git-ignored; exe and shaders from `${BUILD_DIR:-build_dev}`, `--vram-limit-mb 6048`, `THR` overrides 0.12); prints each run and the median tok/s.
- Qwen4 quality: `TAG=<tag> bash debug/ppl/run_ours.sh q4-wiki-cfg <bin_dir>` and `q4-code-cfg`; read the `[KLD-RESULT]` line in `debug/ppl/ours_q4_wiki_<tag>.log` / `ours_q4_code_<tag>.log`. The llama.cpp F16 bases `debug/ppl/base_q4_*_f16.bin` are git-ignored. Paired A/B per chunk: `toktest_tmp/t8/kld_ab.sh <tag> <bin_dir>`, then `python3 toktest_tmp/t8/paired_kld.py <a.log> <b.log>`.
- Chat template: `bash debug/template/run_tests.sh` (Qwen4 renders vs the jinja reference through `uv`, Qwen3.5 renders vs `base_out/`, token IDs vs `llama_tok`; `llama_tok` is git-ignored and built from `llama_tok.cpp` against llama.cpp).
- Qwen3.5 regression after engine changes: `toktest_tmp/q35_preport/run.sh <bin_dir> <out_dir>`; `lg12k_1.bin` must be bitwise equal to `toktest_tmp/q35_preport/lg12k_1.bin`, and the prime64 `[OUTPUT]` text must be identical.
- Live HTTP: through port 8085, check `/v1/models`, a plain and a streamed chat, a tool call and a tool-result round trip; then `pi --no-session --model qwen35vk/qwen4-35b-a3b -p "<tool task>"`, also with the `:off` and `:xhigh` suffixes.
- Qwen3.5 kernel parity: add `--test-batch-equiv` to the server command without `--serve`; expect `cos ≈ 0.984` at `--moe-cpu-thr 0.15`, same top-1.
- Quality vs llama.cpp: service `llama-ref` = `./baseline/llama-server.exe -m <gguf> --host 127.0.0.1 --port 8086 -ngl 99 --n-cpu-moe 28 -c 20480 -t 10 --jinja` (stop qwen35vk first; same port). Compare `/completion` `n_probs` with our `--prompt-file <f> --n-predict 1 --dump-logits <out.bin>`; probe prompts live in `toktest_tmp/probe_*.txt`, outputs `toktest_tmp/pl_*.bin`.
- Real pi traffic: `python3 scripts/replay.py <tag> "Hi" "Bisa apa aja" ...` (needs `debug/pi_req.json`).
- Kernel time: `scripts/prof_run.sh` (`QWENVK_PROF=1`, ~12.8K-token prefill).
- Debug env switches: `QWENVK_PROF`, `QWENVK_DUMP_PROMPT=<file>` (prompt token IDs), `QWENVK_DUMP_LOGITS=<file>` (prefill logits), `QWENVK_SEQ_PREFILL=1` (prefill through decode kernels, slow reference), `QWENVK_NO_HOSTSYNC=1` (fence-based hybrid MoE decode handoff).
- Host-sync parity: run the same `--n-predict 129` decode with and without `WSLENV=QWENVK_NO_HOSTSYNC QWENVK_NO_HOSTSYNC=1`; the generated text must be byte-identical.
- Hybrid MoE quality: `toktest_tmp/bench.sh 0.15 1 --test-moe-kl --prompt-file <text>` (the later `--prompt-file` wins) (KL table above; texts `toktest_tmp/kl_code.txt`, `toktest_tmp/kl_prose.txt`).
- Hybrid MoE speed: `toktest_tmp/bench.sh <thr> <n_predict> [extra flags]`; read the `[HYBRID decode|prefill|batch|bench]` lines (token-layers sent to the CPU, dropped expert-tokens, syncs, ms per stage).
- Expert swapping A/B: `sleep 30; toktest_tmp/bench.sh 0.15 513 --moe-swap 4` vs `--moe-swap 0`, alternating; the `[HYBRID decode]` line shows `swaps=` and `swap-worker=` ms.
- CPU int8 dots (IQ3_S / Q4_K in place, `RowDot` unpacked, Q4S in place and unpacked, 8-row tiles): `tools/vktools/zig/zig c++ -std=c++20 -O2 -mavx2 -mfma -mf16c -Isrc src/cpu_dot_test.cpp -o build/cpu_dot_test && build/cpu_dot_test`, then the same with `-mno-avx2`; exit 0 = all OK.
- Perplexity / KLD tables for Qwen4 and Qwen3.5: `QWEN4_PORT.md` "Quality".

## Repo state

Committed and pushed on `main`: the Qwen3.5 work (docs/scripts setup, hybrid MoE, decode and prefill kernels) and the Qwen4 port (`64bbaf1` engine, `7735d99` debug harnesses, `7c40dc3` docs, `9fd6e29` template baselines); see `git log`. Not committed: `2026-12-09_DRIFT_REPORT.md` (a report from the earlier docs session). Git-ignored but needed by the recipes: `toktest_tmp/` (bench scripts, prompts, regression references, sync probes, route simulators), `debug/ppl/base_*_f16.bin` (llama.cpp F16 logits), `models/expert_freq*.bin` (expert maps), `baseline/` (llama.cpp builds), `ref/` (llama.cpp sources). Scratch: `toktest_tmp/t8/pre25/` (16 MB throwaway copy from the optimization goal; safe to delete), `build_dev/`, `build_b128/`, `backup_src_b64/`, `backup/*.pre_hybrid`. Leftovers in the old folder: `build_prev/`, service `qwen35vk-oldshader` (failed), `/tmp/*.comp` scratch.
