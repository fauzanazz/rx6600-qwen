# Architecture

`qwen35vk` is a specialized Vulkan compute engine for **Qwen3.5-35B-A3B** (40 layers, `hidden=2048`, 30 Gated DeltaNet linear-attention layers + 10 full-attention layers, 256 routed MoE experts + 1 shared expert per layer), engineered to fit and run interactively within an **8 GB VRAM** budget on an AMD RX 6600.

## Execution Flow

```mermaid
flowchart TD
    Req["HTTP / CLI Request"] --> Tok["GGUF BPE Tokenizer (src/gguf.hpp)"]
    Tok --> PC["PrefixCache (src/http_server.hpp)"]
    PC -->|"Prefill (>1 tok)"| Batch["GpuGraph::forward_batch (PREFILL_B=1024)"]
    PC -->|"Decode (1 tok)"| Dec["GpuGraph::forward_token"]
    Batch --> Layers["40 Transformer Layers (Vulkan Compute)"]
    Dec --> Layers
    Layers -->|"3 of 4 layers (30)"| GDN["Gated DeltaNet (Conv1D + Recurrence)"]
    Layers -->|"1 of 4 layers (10)"| Attn["Full Attention + Dynamic KV Cache"]
    GDN --> MoE["MoE Block (Router + Shared Expert + Top-K Routed)"]
    Attn --> MoE
    MoE -->|"Hot experts"| VRAM["GPU LRU Expert Cache (VRAM)"]
    MoE -->|"Cold experts"| CPU["Mmap GGUF + AVX2 ThreadPool (RAM)"]
    MoE --> LM["Output RMSNorm + LM Head -> Logits"]
```

## Core Components

- **Model & Tokenizer ([`src/gguf.hpp`](../src/gguf.hpp))**: Memory-maps the GGUF v3 file directly from disk, parses model hyperparameters (`n_layers`, `full_attn_interval`, `ssm_*`, `n_experts`, `rope_dim`), and implements BPE encoding/decoding with Unicode category tables ([`src/unicode_cats.hpp`](../src/unicode_cats.hpp)).
- **Vulkan Backend ([`src/vk_backend.hpp`](../src/vk_backend.hpp))**: Loads `vulkan-1.dll` at runtime (`VK_NO_PROTOTYPES`), tracks device-local VRAM allocations against `--vram-limit-mb`, manages compute pipelines/descriptor pools, and supports GPU timestamp profiling when `QWENVK_PROF=1` is set.
- **Engine & Memory Layout ([`src/qwen35_engine.hpp`](../src/qwen35_engine.hpp))**:
  - Uploads dense projections (`output.weight`, attention/SSM projections, shared experts) to device-local VRAM.
  - Keeps 256 routed experts per layer memory-mapped on CPU (`gate_exps_cpu`, `up_exps_cpu`, `down_exps_cpu`).
  - Allocates remaining VRAM budget (after reserving space for GPU graph buffers, KV cache, and scratch) to a per-layer **GPU LRU expert cache** (`exp_cache_buf`), packing `gate + up + down` per slot.
  - Supports offline expert-frequency calibration (`--calibrate-cache` / `--cache-map`) so hot experts are pre-pinned in VRAM at startup.
- **GPU Graph ([`src/gpu_graph.hpp`](../src/gpu_graph.hpp))**:
  - Pre-allocates descriptor sets per layer to avoid per-token descriptor churn.
  - **Decode path (`forward_token`)**: Single-token matvec kernels (`matvec_*.comp`, `fused_swiglu_*.comp`, `routed_*`), recurrent GDN step (`op_gdn_step.comp`), and split full attention (`op_full_attn.comp`, `op_full_attn_merge.comp`).
  - **Batched prefill path (`forward_batch`)**: Processes chunks up to `PREFILL_B = 1024` tokens using tiled GEMM and int8-quantized activation GEMM (`quant_x_q8.comp`, `gemm_i8.comp`, `gemm_q4_i8.comp`), batched Conv1D/GDN (`op_conv1d_silu_batch.comp`, `op_gdn_*_batch.comp`), and batched routed MoE (`routed_*_batch.comp`).
  - **Optional `Q4_64` repacking (`--fast-q4`)**: Repacks selected dense projections into 36-byte/64-weight blocks (`quantize_tensor_q4_fast`) for higher effective memory bandwidth and lower VRAM footprint.
  - **Dynamic KV cache**: Starts at `min(ctx_len, 8192)` tokens (~45 MiB) and grows on demand via `grow_kv_cache` up to `--ctx` (up to 256K).
  - **State snapshots**: `save_recurrent_state` / `restore_recurrent_state` snapshot GDN Conv1D + SSM recurrent states for prefix cache rollback across multi-turn chats.
- **HTTP Server & Prefix Cache ([`src/http_server.hpp`](../src/http_server.hpp))**: Winsock2 server exposing `/health`, `/v1/models`, and `/v1/chat/completions` with streaming SSE, Qwen chat templating, `<tool_call>` parsing, and `PrefixCache` reuse.

## VRAM Budget Strategy (RX 6600 — 8 GB)

Because Windows WDDM reserves part of physical VRAM, `--vram-limit-mb` defaults to `6200` (recommended `6048` for 256K context). Allocation order in [`src/main.cpp`](../src/main.cpp) and [`src/qwen35_engine.hpp`](../src/qwen35_engine.hpp):

1. **Dense core weights**: `output.weight`, all 40 layers' attention/GDN projections and shared experts.
2. **Reserved graph & state headroom** (`reserve_vram_mb`): base graph buffers (276 MiB) + initial KV cache (`min(ctx, 8192)`) + prefill scratch for `PREFILL_B = 1024` (reduced by 320 MiB when `--fast-q4` frees dense weight space).
3. **Per-layer GPU routed-expert cache**: All remaining VRAM under `vram_limit_mb` is divided evenly across the 40 layers into fixed-size expert slots. Uncached routed experts execute on the CPU `ThreadPool` (AVX2/FMA/F16C) and merge back into the layer output.

## Shader Inventory ([`shaders/`](../shaders/))

| Category | Shaders |
| --- | --- |
| Quantized MatVec (decode) | `matvec_f32.comp`, `matvec_q8_0.comp`, `matvec_q4_k.comp`, `matvec_q5_k.comp`, `matvec_q6_k.comp`, `matvec_iq3_s.comp`, `matvec_q4_fast.comp` |
| Tiled & Int8 GEMM (prefill) | `gemm_f32.comp`, `gemm_q8_0.comp`, `gemm_q4_k.comp`, `gemm_q5_k.comp`, `gemm_q6_k.comp`, `gemm_iq3_s.comp`, `gemm_i8.comp`, `gemm_q4_i8.comp`, `quant_x_q8.comp` |
| Fused SwiGLU | `fused_swiglu_q8_0.comp`, `fused_swiglu_q4_k.comp`, `fused_swiglu_iq3_s.comp`, `gemm_swiglu_q8_0.comp`, `gemm_swiglu_q4_k.comp` |
| Routed MoE | `op_router_topk.comp`, `moe_hostsync.comp`, `moe_prep_q8.comp`, `moe_quant_act.comp`, `routed_swiglu_iq3_s.comp`, `routed_swiglu_iq3_s_batch.comp`, `routed_down_iq3_s.comp`, `routed_down_iq3_s_batch.comp`, `routed_down_q4_k.comp`, `routed_down_q4_k_batch.comp`, `op_reduce_routed.comp` |
| Gated DeltaNet (Linear Attn) | `op_conv1d_silu.comp`, `op_conv1d_silu_batch.comp`, `op_gdn_step.comp`, `op_gdn_prep_batch.comp`, `op_gdn_step_batch.comp`, `op_gdn_out_batch.comp` |
| Full Attention | `op_full_attn_kv_write.comp`, `op_full_attn.comp`, `op_full_attn_merge.comp`, `op_full_attn_batch.comp` |
| Elementwise & Utility | `op_rmsnorm.comp`, `op_add.comp`, `op_argmax.comp`, `iq3s_grid.glsl` |
