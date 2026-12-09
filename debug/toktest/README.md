# toktest — tokenizer parity check

## Overview

Compares the token ids from the `qwen35vk` tokenizer ([`../../src/gguf.hpp:GgufFile::encode`](../../src/gguf.hpp)) with a reference tokenizer server for each test case.

## Interface

- [`cmp.py`](cmp.py) — no arguments. For each name in [`cases.json`](cases.json), reads `<name>.txt` and `<name>.bin` from `/home/mfauz/github/rx6600-qwen/toktest_tmp/` (git-ignored), gets reference ids from `POST /tokenize`, and prints `MATCH <n> tokens` or `DIFF` with the first mismatch index and 5 detokenized tokens around it from each side.
- [`tok.cpp:main`](tok.cpp) — `tok.exe <model.gguf> <in1.txt> <out1.bin> [<in2.txt> <out2.bin> ...]`. Prints the special-token count, then writes the ids of each input as little-endian `int32`.
- [`cases.json`](cases.json) — case names: `pi_prompt`, `template`, `cpp`, `glsl`, `edge`.

## Invariants

- The reference server at `http://127.0.0.1:8085` must expose llama.cpp-style `POST /tokenize` and `POST /detokenize`. `qwen35vk` does not serve these paths (404), so run a llama.cpp `llama-server` with the same GGUF there.
- `.txt` inputs are read as UTF-8 with no newline translation; `.bin` files must come from [`tok.cpp`](tok.cpp) for the same `.txt`.

## Side Effects

- [`tok.cpp`](tok.cpp): memory-maps the GGUF file, writes the `.bin` outputs.
- [`cmp.py`](cmp.py): HTTP POSTs to `127.0.0.1:8085`, prints to stdout.

## Verification

- Build: `./tools/vktools/zig/zig c++ -target x86_64-windows-gnu -std=c++20 -O2 -Isrc debug/toktest/tok.cpp -o debug/toktest/tok.exe`
- Run: `python3 debug/toktest/cmp.py` (every case prints `MATCH`)
