# scripts — build, benchmark and debug helpers

## Overview

Build script plus ad-hoc helpers for profiling and parity checks against a running `qwen35vk` server. The helpers hard-code the repo path `/home/mfauz/github/rx6600-qwen`. All requests go to `http://127.0.0.1:8085`, which is the WSL2 side of [`../wsl_proxy.py`](../wsl_proxy.py); the engine itself listens on 8086 in this setup.

## Interface

- [`build.sh`](build.sh) — `scripts/build.sh [exe]`. Compiles every `shaders/*.comp` to `build/<name>.spv` with `glslangValidator -V --target-env vulkan1.2`, compiles `gemm_i8.comp` five times with defines (`gemm_i8_{q8_0,q4_k,iq3_s}`, `swiglu_i8_{q8_0,q4_k}`), then builds `build/qwen35vk.exe` with `zig c++ -target x86_64-windows-gnu -O3 -mavx2 -mfma -mf16c -lws2_32`. Argument `exe` skips the shaders.
- [`prof_run.sh`](prof_run.sh) — no arguments; optional env `QWEN_GGUF` (default `C:/Users/mfauz/qwen35-vk-engine/models/Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf`). Stops service `qwen35vk-prof` and any `qwen35vk.exe`, starts the server with `QWENVK_PROF=1` on port 8086 with the recommended RX 6600 flags, waits up to 60 s for `GET /v1/models` on 8085, sends one ~30 000-char prompt (salted, `max_tokens: 1`) built from `src/*.hpp`, prints the last 21 `PROF]` / `REQ` log lines, then kills the server.
- [`replay.py`](replay.py) — `python3 scripts/replay.py <tag> <msg>...`. Replays the system prompt and tools from `debug/pi_req.json` with each `<msg>` as the user turn (`temperature 0`, `max_tokens 250`, non-stream); prints `reasoning_content` (if any), `content` and `tool_calls`, each truncated.
- [`sweep.py`](sweep.py) — `python3 scripts/sweep.py <tag>`. Sends prompts of 3000, 14000, 26000, 31000 and 52000 chars from `src/*.hpp` (`max_tokens: 1`, seeded salt); after each, copies `toktest_tmp/lg.bin` to `toktest_tmp/lg_<tag>_<n_chars>.bin`.

## Invariants

- [`build.sh`](build.sh) needs the vendored toolchain in `tools/vktools/` (`glslang/bin/glslangValidator`, `zig/zig`, `include/`); `.gitignore` excludes it, so a fresh clone must supply it. It skips plain `gemm_i8.comp`; the five variant names are loaded by [`../src/vk_backend.hpp:VkBackend::init`](../src/vk_backend.hpp) and looked up in [`../src/gpu_graph.hpp:GpuGraph::forward_batch`](../src/gpu_graph.hpp).
- The proxy on 8085 must be running; [`prof_run.sh`](prof_run.sh) starts the engine on 8086 but polls 8085.
- [`sweep.py`](sweep.py) only produces new data when the server was started with `QWENVK_DUMP_LOGITS=<repo>/toktest_tmp/lg.bin` (see [`../src/http_server.hpp:run_openai_server`](../src/http_server.hpp)); otherwise it copies a stale file or fails.
- [`replay.py`](replay.py) needs `debug/pi_req.json`, which `.gitignore` excludes; capture it locally first.
- [`prof_run.sh`](prof_run.sh) uses an unseeded salt, so each run measures cold prefill. [`sweep.py`](sweep.py) seeds its salt with `n_chars`, so a second run against the same server process hits the prefix cache; restart the server between sweeps.

## Side Effects

- [`build.sh`](build.sh): creates `build/` and writes `.spv` files and `qwen35vk.exe` there.
- [`prof_run.sh`](prof_run.sh): runs `o2ctl services stop` and `taskkill.exe /F /IM qwen35vk.exe` (kills every running engine), starts a background server, writes `debug/prof_srv.log`.
- [`sweep.py`](sweep.py): writes `toktest_tmp/lg_<tag>_<n>.bin`.
- [`prof_run.sh`](prof_run.sh), [`replay.py`](replay.py), [`sweep.py`](sweep.py): HTTP POSTs to `127.0.0.1:8085/v1/chat/completions` (timeouts 600 s, 900 s, 3000 s).

## Verification

- Run: `scripts/build.sh` (prints `shaders ok` and `build/qwen35vk.exe ok`)
- Run: `bash scripts/prof_run.sh` (expects `[PROF]` lines in the output)
