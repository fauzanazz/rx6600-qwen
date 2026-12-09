# debug

## Overview

Local debug inputs and parity tools. [`chat_template.jinja`](chat_template.jinja) is the Qwen3.5 chat template that [`../src/http_server.hpp:build_qwen35_chat_tokens`](../src/http_server.hpp) reproduces by hand. `pi_req.json`, `llama_prompt.txt`, logs and `.bin` captures are local-only (`.gitignore`).

## Subdirectories & Boundaries

- toktest: [`./toktest/README.md`](toktest/README.md) - tokenizer parity check of `GgufFile::encode` against a llama.cpp reference server.
