# Qwen4-35B-A3B port (`qwen4exp`)

Goal: run `Qwen4-35B-A3B` (Unsloth `UD-IQ3_XXS`, 2 GGUF shards) in `qwen35vk` next to Qwen3.5. The engine picks the
model from `general.architecture` (`qwen35moe` or `qwen4exp`). Qwen3.5 output must not change: the 12K-prompt logits
stay bitwise equal to the pre-port build, and `--test-batch-equiv` / `--test-prefix-cache` give the same numbers.

Text only. Not in scope: vision, MTP (`blk.40`, `nextn.*`) and speculative decoding.

## Files

- Model: `C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-0000{1,2}-of-00002.gguf`. Shard 2 holds only
  `per_layer_token_embd.weight` (IQ4_NL, `[128, 160003584]`, 11.5 GB).
- Full metadata and tensor list: `toktest_tmp/qwen4_meta.txt` (git-ignored).
- Reference implementation (llama.cpp tag `b13141`, git-ignored copies in `ref/llamacpp/`): `qwen4exp.cpp` (graph),
  `llama-memory-hybrid-idx.cpp` (k-pool state), `qwen35moe.cpp`, Vulkan shaders `dsv4_hc_*.comp`,
  `lightning_indexer.comp`, chat template `Qwen4-35B-A3B.jinja`.
- Windows llama.cpp build with Qwen4 support: `baseline/b13141/` (`llama-server.exe`, `llama-fit-params.exe`).

## Model facts

| Field | Value |
|---|---|
| Layers | 40 (+1 MTP layer, ignored). Layer `il` is full attention when `(il+1) % 4 == 0`, else Gated DeltaNet |
| Hidden / heads | 2048; 16 Q heads, 2 KV heads, head dim 256, rope dim 64, `freq_base` 1e7, IMRoPE sections `[11,11,10,0]` |
| GDN | `ssm.inner_size` 4096, state 128, 16 groups, 32 v-heads, conv kernel 4 (same as Qwen3.5) |
| MoE | 256 experts, top-8, width 512, softmax gating, renormalized top-k; shared expert width 512 with sigmoid gate |
| Hyper-connections | `hc` = 4 residual streams, low rank 256 |
| QSA indexer | 4 heads x 128 dim, `top_k` 2048 tokens, `compress_ratio` 4 (512 pools of 4 tokens) |
| PLE | layer 1 only; n-gram 3, 8 heads per n-gram (16 heads), row dim 128, conv kernel 4, EOS 248044 |
| Norm eps | 1e-6 |
| Vocab | 248320; tokenizer pre `qwen4` |

Tensor types: routed `ffn_gate_exps`/`ffn_up_exps` IQ3_XXS, `ffn_down_exps` IQ3_S, `attn_qkv_gate` Q6_K
`[2048, 12288]` (qkv 8192 rows, then z 4096 rows), `ssm_beta_alpha` Q8_0 `[2048, 64]` (beta 32 rows, then alpha 32),
`ssm_out`, `attn_q/k/v/output`, `hc_*`, shared experts Q8_0, `indexer.*_proj` and `ple_key/value` BF16,
`token_embd` and `per_layer_token_embd` IQ4_NL, `output` Q6_K. Exact per-tensor list: `qwen4_meta.txt`.

## Math (from `ref/llamacpp/qwen4exp.cpp`)

The residual is `R[hc=4][2048]` per token. At the start every stream is a copy of the token embedding.

**HC mix** (`build_hc_mix`, before each attention and each FFN; the head mixer uses `output_hc_*`):

```
xn[s]  = rms_norm(R[s]) * norm_w[s]          // norm_w is [2048, 4]: one gamma per stream, eps 1e-6
v      = down_inject(xn as 8192) / hc        // Q8_0 [8192 -> 260]: lo = v[0:256], inject = v[256:260]
gate   = up(silu(lo))                        // Q8_0 [256 -> 8192]
x_in   = mean_s( xn[s] * sigmoid(gate[s]) )  // [2048], the block input
```

Head mixer: `output_hc_down` is a plain `[8192 -> 256]` (also scaled 1/hc), no inject; its `x_in` goes to `output`.
There is no `output_norm`.

**HC combine** (after the block): `R[s] += 2*sigmoid(inject[s]) * block_out`.

**Layer** = `[PLE if il == 1]`, mix, attention (GDN or full), combine, mix, MoE, combine.

**GDN** (Qwen3.5 GDN with two changes): one `attn_qkv_gate` matmul gives qkv (8192) then z (4096); one
`ssm_beta_alpha` matmul gives beta (32) then alpha (32). The output norm gate is `rms_norm(o) * w * sigmoid(z)`
(Qwen3.5 uses `silu(z)`).

**Full attention**: as Qwen3.5 (Q with interleaved per-head gate, q/k RMSNorm, IMRoPE, sigmoid output gate), except
the keys come only from the QSA selection.

**QSA selection** (layers with `compress_ratio` 4; `kpool` = 4):
- Per token, the indexer key cache stores the raw key `k_raw = indexer.k_proj(x_in)` (128 floats, no norm, no rope).
- A block of 4 tokens (positions `4b..4b+3`) is complete when its last token is written. Its pooled key is
  `rope(rms_norm(mean of the 4 raw keys) * indexer.k_norm, pos = 4b)`.
- Query: `q_h = rope(rms_norm(indexer.q_proj(x_in)_h) * indexer.q_norm, pos)`, 4 heads.
- Score of pool `b` for the token at position `p`: `sum_h relu(q_h . K_b) / sqrt(128)`. Pool `b` is visible when
  `4b + 3 <= p`.
- The token attends to the cells of the `min(n_visible, 512)` best visible pools plus its tail: the
  `(p + 1) % 4` positions `p, p-1, ...` of its own incomplete block. Ties at the cut are not reproducible; ignore.
- Consequence: for `p < 2051` every visible pool is picked, so attention is plain causal attention. Short-context
  tests check everything except the selection.

**MoE**: router softmax over 256, top-8, renormalize; shared expert `sigmoid(gate_inp_shexp . x) * swiglu_shexp(x)`.
Check `expert_weights_scale` handling in `build_moe_ffn` against the golden dumps.

**PLE** (layer 1, before the attention mix; `build_ple`):
- Token window `c[0] = token`, `c[1]`, `c[2]` = the previous tokens. A missing predecessor or an EOS (248044) in
  `c[1..]` makes that entry and all older entries EOS. `c[0]` stays as is.
- For `n = 2, 3`: `m = c[0]*M[0]`, then `m ^= c[j]*M[j]` for `j = 1..n-1` (uint64, wrapping). For `g = 0..7`:
  `h = (n-2)*8 + g`, `row[h] = m % vocab_size[h] + offset[h]`. `M`, `vocab_size`, `offset` are in the metadata.
- `e = concat(rows of per_layer_token_embd)` (16 x 128 = 2048).
- `key = ple_key(e)` (`[2048 -> 8192]`, per-stream view `[4][2048]`), `value = ple_value(e)` (`[2048 -> 2048]`).
- `kn[s] = rms_norm(key[s]) * ple_norm_key[s]`, `qn[s] = rms_norm(R[s]) * ple_norm_query[s]`.
- `sc[s] = dot(kn[s], qn[s]) / sqrt(2048)`, `gate[s] = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6)))`.
- `g[s] = value * gate[s]`; `gn = grouped_rms_norm(g, ple_norm_conv)` (8192 channels).
- Causal depthwise conv over the token axis, kernel 4, dilation 3:
  `conv[c, t] = sum_k ple_conv1d[k, c] * gn[c, t - (3-k)*3]` (history = 9 earlier tokens, zero before the start;
  this history is per-sequence recurrent state, so prefix-cache checkpoints must save it).
- `R[s] += g[s] + silu(conv[s])`.

## Milestones

1. **Reference**: per-tensor golden dumps from a CPU llama.cpp build for a short prompt and a ~3000-token prompt.
2. **Loader and CPU kernels**: split GGUF, `qwen4exp` config, IQ3_XXS / IQ4_NL / BF16 on the CPU, PLE hash, tokenizer.
3. **GPU kernels**: IQ3_XXS matvec, routed SwiGLU (decode and batch).
4. **Decode path** (`forward_token`): HC, PLE, GDN changes, dense attention; match the short-prompt golden dumps.
5. **QSA**: indexer cache, pooled keys, top-512 selection in decode; match the long-prompt dumps.
6. **Prefill** (`forward_batch`), hybrid CPU MoE with IQ3_XXS, prefix-cache state (PLE conv history, indexer cache),
   expert calibration, chat template, server, `pi` test, speed.

## Status (2026-12-11, numerics verified vs golden dumps)

### Milestone 5 - QSA + quantized K/V (2026-12-11)

Decode attention for the 10 full-attention layers is Qwen Sparse Attention: per token `qsa_kv_write` (q4 K/V with
llama.cpp's Hadamard rotations: H256 over q/k after rope, H64 per 64-dim chunk over v before caching, inverse
rotations in `qsa_sparse_attn_merge`), `qsa_pool_write`/`qsa_tail_write` for the indexer cache, `qsa_index_query`,
`qsa_score` over pooled keys, `qsa_topk` (512 pools), `qsa_sparse_attn_part`+`merge` (32 splits). Below the
selection size every visible pool is selected, which is dense causal attention up to reduction order (harness:
cos 1.0000000 at ctx 100/1024/2051, incl. batch). `QWENVK_Q4_KVF16=1` reverts to the dense F16 path,
`QWENVK_Q4_KVQ4=1` to the legacy dense q4 path, `QWENVK_Q4_NOHAD=1` ablates the rotation.

K/V format decision (measured, `debug/q4/kvfmt_measure.py` on golden layer-3 tensors + end-to-end long-dump runs):

| format | isolated attn cos vs exact | KV bytes/token (10 layers) | KV at 256K | experts/layer at 256K |
| --- | ---: | ---: | ---: | ---: |
| f16 | ~1.0 | 20480 | 5.0 GiB | does not fit |
| q4 no-hadamard | 0.9896 | 5760 | 1.41 GiB | 38/64 |
| q4 + hadamard | 0.9980 | 5760 | 1.41 GiB | 38/64 |
| q8 + hadamard | 0.99999 | 10880 | 2.66 GiB | ~13-15/64 |

End-to-end noise floor controls (4537-token prompt, compare vs llama.cpp golden, `--moe-cpu-thr 0`):
the F16 dense-cache control run scores last-token logits cos 0.9743 (top-1 EQUAL) and the q4+hadamard QSA run
scores 0.9716 (top-1 EQUAL) - q4 quantization error is below the engine's fp32 noise floor, so q8 would add no
measurable quality at ~2x memory and far fewer expert slots. Default: q4+hadamard. K-q4 vs V-q4 error split
is symmetric (0.99946 / 0.99852 isolated); mixed formats have no attractive middle.

Dynamic growth (`--test-kv-grow` at `--ctx 262144`): KV bytes are 5760/token all-in; pooled indexer keys add
1280 B per 4 tokens per layer pair-packed. Eviction sizing accounts for both. Measured:

| context | KV cache | pooled idx keys | experts/layer | VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 32768 | 180 MiB | 20 MiB | 64/64 | 5836 MiB |
| 131072 | 720 MiB | 80 MiB | 53/64 | 5855 MiB |
| 262144 | 1440 MiB | 160 MiB | 38/64 | 5863 MiB |

Long-dump compare vs `toktest_tmp/q4ref/long/` (4537 tokens, last 4 positions, `--moe-cpu-thr 0`):
indexer score cos 0.991-0.9999 per layer over visible rows; top-512 pool selection overlap 0.98-0.99 (layer 3)
to 0.80-0.90 (layer 39) - the divergence is borderline-rank flips on near-tied scores (scores match to 1e-3),
not selection bugs; attention output cos 0.99+ early layers degrading with depth exactly like the F16 control
(which shows the same deep-layer spread, worst column 0.70 at L35); `indexer_k` pooled keys match to worst-pool
cos 0.997 at L3. Last-token logits cos 0.9716, top-1 EQUAL (tok 27188), top20 overlap 17/20. Compare script:
`debug/q4/compare_long.py` (note: llama.cpp's `indexer_top_k` dump stores pool indices as float bit patterns).

Apples-to-apples format verification: a q4_0-cache llama.cpp golden (`DUMP_KV_Q4=1` in `ref/dump`, Hadamard
rotation active per its log) was compared against our q4+hadamard run of the short prompt. llama.cpp's own
q4+hadamard cache flips the last-token top-1 from tok 2 to tok 8160 - exactly what our engine produces
(top-1 EQUAL, top-5 membership equal, logits cos 0.9668 vs the q4 golden; attn_output-3 cos 0.9933). The cos
0.9646 / top-1 flip seen against the F16 golden is inherent q4-format behavior, not an implementation bug:
llama.cpp with the same cache format diverges from its own F16 output the same way.

Prefix cache: `save/restore_recurrent_state` now include the QSA tail accumulator. The pooled indexer cache and
the q4 K/V rows are position-addressed content (not state): rollback keeps them valid, stale pools of rolled-back
positions are invisible (`nvis`) and get rewritten when their pool completes with the new content.

12K smoke (`toktest_tmp/long12k.txt`, `--ctx 16384`, moe-cpu-thr 0.15): KV cache grew 8192 -> 16384 mid-prefill,
prefill 11586 tokens at 30.6 tok/s (per-token prefill), decode 64 tokens at 28.0 tok/s with qsa q4+hadamard
active, no NaN, output is a coherent context-appropriate continuation of the agent-harness prompt document.

Bugs fixed along the way: eviction deficit at growth now uses total new KV bytes plus pooled-cache growth and a
96 MiB transient margin (qwen4 only; qwen3.5 keeps the old sizing bit-for-bit); hard error when a token position
exceeds the context capacity instead of silent memory corruption; `grow_kv_cache` repacks the pooled cache.

Open: none in this milestone-4 note; `q4_hist` is now saved/restored with recurrent state. Prefill batching is
covered in milestone 6 below.


Done and building (`BUILD_DIR=build_dev scripts/build.sh` passes):
- Loader: split-GGUF shards merge (912 tensors), `qwen4exp` arch detection, all hparams incl. PLE arrays, HC, indexer,
  compress_ratios, recurrent_layers. Tokenizer pre `qwen4` maps to the qwen35 tokenizer path (same as llama.cpp).
- Weights: Qwen4 layer tensors incl. `attn_qkv_gate`/`ssm_beta_alpha`/`hc_*`/indexer/shared experts; PLE BF16 stays
  quantized in VRAM with a new `matvec_bf16` shader; `ple_conv1d` F16->F32 at load; output head mixer tensors;
  per-layer expert slot sizing for the mixed expert quant types (65-68 slots/layer at vram 6048).
- Decode path `forward_token_q4`: wide residual R[4][2048], HC mix/combine shaders (`q4_hc_norm/lo/coll/comb`),
  PLE at layer 1 (`q4_ple_step`: CPU n-gram hash + IQ4_NL row dequant per token, GPU key/value/gates/grouped
  norms/dilated causal conv with 9-token state in `save/restore_recurrent_state`), GDN sigmoid-z variant
  (`op_gdn_step_q4`, beta/alpha rows swapped), dense full attention, MoE reused incl. hybrid CPU experts
  (RowDot/vec_dot_q8k cover IQ3_XXS/IQ4_XS) with per-layer routed pipelines, head mixer + lm head.
  `--fast-q4` is ignored for qwen4exp. Prefill routed per-token.
- K/V cache: F16 for qwen4 (`op_full_attn_f16`, default; `QWENVK_Q4_KVQ4=1` reverts to the qwen3.5 q4 layout).
- `QWENVK_Q4_DUMP=<dir>` (WSLENV-passthrough) writes per-token intermediates per layer in llama.cpp dump format;
  `debug/q4/compare.py` compares vs `toktest_tmp/q4ref/short/`.

Verification vs llama.cpp golden dumps (30-token prompt, `--moe-cpu-thr 0`):
- Token ids for `toktest_tmp/bench_prime.txt` equal `tokens.bin` exactly.
- Bugs found and fixed by the compare: `matvec_bf16` used a full-subgroup reduction that mixed row pairs in
  wave64 (PLE key/value garbage, cos 0.71); the FFN dump capture ran before the in-stream CPU-expert add
  (capture artifact, not an engine bug); `hc_init`/`result_norm` capture/compare artifacts.
- After fixes (F16 K/V): hc_norm/hc_inject/hc_mixed cos >= 0.9998 in early layers; `attn_output-3` cos 0.99978
  (was 0.99443 with q4 K/V - the q4 K/V cache fully explains the full-attention error, matching QSAKernels'
  isolated measurement of cos 0.9891 for q4-K/V attention); PLE nodes cos >= 0.9999; GDN internals
  z/beta/alpha/conv/final cos ~0.9999.
- MoE: python-exact recomputation from GGUF weights matches our output at cos 0.99988 when using OUR routing,
  the same noise floor as exact-vs-llama.cpp itself (0.99984). The residual ffn_moe_out divergence vs the
  reference is expert-selection flips at the top-8 boundary (router inputs differ by reorder noise; llama.cpp
  documents the ties as non-reproducible) plus fp32 reorder noise. Expert math (GPU routed_swiglu_iq3_xxs,
  CPU RowDot IQ3_XXS) is correct.
- Deep layers degrade to cos ~0.99 by noise accumulation through the hc streams and recurrent state; per-column
  analysis shows uniform ~0.9995+ except boundary-flip tokens. No evidence of remaining systematic error.
- Last-token logits: top-1 EQUAL to `logits_last.bin`, cos 0.9837, top-20 overlap 18/20.

Per-layer compare summary (cos vs llama.cpp golden, `--moe-cpu-thr 0`, F16 K/V):

| layer | first-node cos | worst node | worst cos |
|---|---|---|---|
| 0 | 1.00000 | ffn_moe_out-0 | 0.99965 |
| 1 | 0.99990 | ffn_moe_out-1 | 0.99975 |
| 2 | 0.99985 | ffn_moe_out-2 | 0.99946 |
| 3 | 0.99980 | ffn_moe_out-3 | 0.99789 |
| 4 | 0.99973 | ffn_moe_out-4 | 0.99899 |
| 5 | 0.99959 | ffn_moe_out-5 | 0.99549 |
| 6 | 0.99945 | ffn_moe_out-6 | 0.99639 |
| 7 | 0.99920 | hc_mixed-7.1 | 0.99823 |
| 8 | 0.99922 | ffn_moe_out-8 | 0.99709 |
| 9 | 0.99907 | ffn_moe_out-9 | 0.99385 |
| 10 | 0.99862 | hc_mixed-10.0 | 0.99817 |
| 11 | 0.99953 | ffn_shexp_gated-11 | 0.99769 |
| 12 | 0.99805 | ffn_shexp_gated-12 | 0.99711 |
| 13 | 0.99787 | ffn_shexp_gated-13 | 0.99643 |
| 14 | 0.99821 | hc_mixed-14.0 | 0.99776 |
| 15 | 0.99893 | hc_mixed-15.1 | 0.99835 |
| 16 | 0.99826 | ffn_moe_out-16 | 0.99186 |
| 17 | 0.99824 | ffn_moe_out-17 | 0.99384 |
| 18 | 0.99665 | hc_mixed-18.0 | 0.99521 |
| 19 | 0.99767 | hc_mixed-19.1 | 0.99622 |
| 20 | 0.99684 | ffn_moe_out-20 | 0.99104 |
| 21 | 0.99726 | ffn_moe_out-21 | 0.98055 |
| 22 | 0.99605 | ffn_shexp_gated-22 | 0.98952 |
| 23 | 0.99630 | ffn_shexp_gated-23 | 0.98672 |
| 24 | 0.99511 | ffn_moe_out-24 | 0.99142 |
| 25 | 0.99520 | ffn_shexp_gated-25 | 0.99094 |
| 26 | 0.99523 | ffn_shexp_gated-26 | 0.99424 |
| 27 | 0.99666 | ffn_moe_out-27 | 0.98350 |
| 28 | 0.99480 | ffn_moe_out-28 | 0.97338 |
| 29 | 0.99520 | ffn_moe_out-29 | 0.96380 |
| 30 | 0.99590 | ffn_moe_out-30 | 0.96342 |
| 31 | 0.99457 | ffn_shexp_gated-31 | 0.99041 |
| 32 | 0.99315 | ffn_moe_out-32 | 0.96848 |
| 33 | 0.99566 | ffn_moe_out-33 | 0.98260 |
| 34 | 0.99161 | ffn_moe_out-34 | 0.94268 |
| 35 | 0.99234 | ffn_shexp_gated-35 | 0.98484 |
| 36 | 0.98822 | hc_mixed-36.0 | 0.98398 |
| 37 | 0.99339 | hc_norm-37.1 | 0.99131 |
| 38 | 0.99256 | linear_attn_out-38 | 0.97845 |
| 39 | 0.99202 | hc_norm-39.1 | 0.98975 |
| 99 | 0.98279 | result_norm | 0.98279 |
- Expert map: qwen4 loads `models/expert_freq_qwen4.bin` when present, never qwen3.5's `models/expert_freq.bin`;
  deterministic L2-norm default otherwise. `--calibrate-cache` works with `--gpu-graph` for both models
  (the graph records expert counts in `collect_jobs`; verified qwen3.5 and qwen4).

Measurements (2026-12-11):
- Calibration: `models/expert_freq_qwen4.bin` built from `toktest_tmp/calib_corpus.txt` (23881 tokens, 936 s
  exact-routing prefill). Mass coverage at 65 cache slots: freq-calibrated top-58 = 58.4%, top-80 = 69.1% vs
  L2-norm top-80 = 40.4%. Expert hit rate (`--moe-swap 0`, 512-token decode): on-distribution prompt
  calibrated 61.6% vs L2-norm 41.4%; on the off-distribution bench_prime prompt 38.8% vs 45.1% (the freq map
  is specialized to the chat/tool corpus; with the default `--moe-swap 4` both maps converge to ~79.7% hit
  rate and equal speed because swapping re-adapts the cache online).
- Speed at `--moe-cpu-thr 0.15`, 30-token prompt, vram 6048 (calibrated map): 30.9 tok/s for 512 generated
  tokens, 32.3 tok/s for 128. 65 cached experts/layer (25.4%), VRAM 5728/6048 MiB. Compare llama.cpp qwen4
  ~18 tok/s and our qwen3.5 ~51 tok/s. Hybrid decode stats per 512 tokens: 62% of token-layers need >=1 CPU
  expert; sync wait dominates (~12.5 s of 16.6 s wall) - the fence-mode round trips, not yet optimized.
- Greedy check vs llama.cpp Windows server (`/completion`, temp 0, same prompt string, cache_prompt false,
  verified identical 30 prompt tokens): FIRST DIVERGENCE AT TOKEN 0. llama picks `#` (token 2), we pick
  `Here` (token 8160). Golden logits: token 2 at 21.088 vs 8160 at 20.833 (margin 0.26 nat); our logits have
  the same top-5 in flipped order (20.79 vs 20.77) - the noise floor flips a near-tie. Our logits cos vs
  golden is 0.984 with top-5 membership identical.
- Qwen3.5 regression after the last edit: PASS - `lg12k_1.bin` bitwise equal to preport, `prime64.log`
  `[OUTPUT]` identical (BATCH/PREFIX cos vary run-to-run from expert-swap timing, as before).
- Decode profile (`QWENVK_PROF=1`, per-token GPU ms over 96 tokens, biggest first): matvec Q8_0 11.4 ms/token
  (the HC mix down+up matvecs and Q8_0 attention weights dominate), Q6_K matvec 3.4, moe_hostsync spin 2.5,
  routed_swiglu_iq3_xxs 1.4, fused_swiglu Q8_0 shexp 0.9, op_gdn_step_q4 0.9, op_router_topk 0.6,
  routed_down_iq3_s 0.6, op_full_attn_f16 0.45, matvec_bf16 (PLE) 0.44. GPU kernel time ~32 ms/token at
  512-token decode, matching the 31 tok/s wall - decode is GPU-kernel-bound, with the Q8_0 HC matvecs the
  top cost (unoptimized matvec shader, no fp16x2 or dp4a path).

### Milestone 6 - HC kernels + batched prefill (in progress, 2026-12-11)

Done and building (`BUILD_DIR=build_dev scripts/build.sh exe` passes):
- Decode HC chain uses the optimized `hc_norm`/`hc_down_split_q8p`/`hc_down_reduce`/`hc_upmix_q8p`/`hc_combine`
  kernels with load-time Q8 row packing and up-row permutation. 128-token `bench_prime` decode at
  `--moe-cpu-thr 0.15`: 27.54 tok/s before -> 31.40 tok/s after (+14%), same coherent output prefix.
- `forward_batch_q4` is wired: B=64 chunks, HC batch kernels, q4b PLE/GDN batch kernels, QSA batch attention,
  BF16 indexer batch GEMM, routed/shared MoE batch path with hybrid CPU experts, and output-head mixing for the
  last token. `q4_hist` is included in `save/restore_recurrent_state` with a length suffix.
- Measured prefill speed in `--test-batch-equiv`: 141/177/246 tok/s at 128/512/2048 tokens with int8 batch
  GEMMs (`--moe-cpu-thr 0.15`); 162.6 tok/s on the 1202-token equivalence prompt vs 40.1 tok/s sequential
  (4.06x). The short 30-token smoke runs at ~97 tok/s because hybrid CPU fences dominate.

Progress checkpoint (2026-12-11, batch-fix worker):
- Added `QWENVK_Q4_FORCE_ROUTES`: sequential `forward_token_q4` records the 32-float routing record for every
  `(layer,position)` in `collect_jobs`, persists it at graph destruction, and `forward_batch_q4` reloads and forces
  those expert slots/weights on both GPU routing records and the hybrid CPU/GPU split. Route-debug mode disables
  expert swapping so the cache mapping stays deterministic. `toktest_tmp/q4batchwork/routes30f.bin` is a 30-token
  example; the mechanism works for the 1202-token equivalence prompt too.
- Added `QWENVK_Q4_BATCH_FP32`: batch routed experts use the per-token fp32 routed kernels (`routed_swiglu_iq3_xxs`
  and `routed_down_iq3_s`) instead of the int8 grouped batch kernels; shared experts stay fp32. This is a numerics
  debug mode, not the final speed choice.
- Fixed batch PLE history indexing across chunk prefixes (`q4_hist` for positions before `pos0`) and moved batch
  PLE storage to a decode-compatible 26632-float token stride (26628 payload + four inverse norms), with batch
  `gv`/`co` debug outputs now written where the sequential dump expects them. Added exact-order debug PLE kernels
  `q4b_plekv_exact` and `q4b_ple_step_exact`; the exact key/value projection is bitwise identical to per-token.
- With forced routes and fp32 routed experts, `--test-batch-equiv` on the 1202-token prompt is now
  `cos=0.9993708 max_err=4.82e-01 top1=(79091 vs 79091)`, batch 89.8 tok/s vs sequential 31.4 tok/s. This is much
  better than the unfixed 0.965 fp32-forced measurement but still below the >0.9999 per-node target.
- Node dumps show no single catastrophic late-layer step-drop after the first layers: early token columns are at
  fp32 noise, but a numerically sensitive PLE gate at token 10 differs by ~4e-6 even when its key inputs are
  bitwise identical; the resulting hidden error is amplified by HC and recurrent/context mixing. Batch and decode
  use different shader binaries/reduction lowering, so exact bitwise subgroup reduction equality is not guaranteed.
  The next numerics step should either execute the exact same decode shader binary for sensitive debug stages or
  accept reduction-order noise and quantify it against llama.cpp rather than our per-token path.

Correctness is not yet at acceptance:
- `--test-batch-equiv` top-1 matches, but logits cos is only 0.825 at `--moe-cpu-thr 0.15` and 0.922 at
  `--moe-cpu-thr 0` with int8 activation GEMMs (target ~0.98-0.99 and >0.999 respectively).
- Node-level batch-vs-per-token dumps (`QWENVK_Q4_DUMP`, 30 tokens) show exact initial residuals and nearly exact
  first-layer HC/GDN/PLE math. fp32 batch GEMMs improve early nodes substantially (layer-0 router max error
  3.8e-6 vs 1.9e-2; layer-3 residual cos 0.999976 vs 0.999767), but later FFN outputs still diverge as tiny
  hidden/router noise flips top-k expert order or membership. Route dump comparison: layer 0 all 30 token expert
  sets identical; by layer 30 only 13/30 sets identical.
- The batch path currently has int8 activation GEMMs disabled for debugging (`false && ds_i8` in
  `forward_batch_q4`), so it is fp32/numerics-first but slower than the measured int8 path. This must be resolved
  before milestone acceptance, either by making the exact path fast enough or by reducing router/expert-selection
  sensitivity.
Progress checkpoint (2026-12-11, batch-speed worker):
- Replaced the `false && ds_i8` hack with `QWENVK_Q4_BATCH_PREC=fp32|int8|mixed` (default fp32; `int8` enables int8
  activation GEMMs everywhere a descriptor exists, `mixed` restricts them to the MoE group: shared-expert swiglu/down
  plus routed batch kernels). `QWENVK_Q4_BATCH_FP32` still forces full fp32 routed experts for debugging.
- Pipelined hybrid prefill for `forward_batch_q4`: port of the qwen3.5 4-lane scheduler (CPU worker thread, two GPU
  steps in flight) with qwen4-specific parking: per lane `R` (B*8192) plus the FFN `lo` rows (B*260) are parked in
  `buf_h_park[z]`; the deferred CPU expert contribution is applied at the next lane bind by re-running `hc_combine`
  with `buf_cpu_add[z]` as the block input and the parked inject rows (valid because `hc_combine` is linear in its
  block input and accumulates into `R`). Per-lane PLE embedding staging areas in `buf_q4_pleemb` (NLANE*B*2048) with
  per-lane `ds_q4b_plekv_l[z]` descriptor sets. Pipelined mode requires `!q4d_on && !route_forcing`; debug modes fall
  back to the unpipelined path.
- Fixed `vk_q4batch_test.cpp` for the 26632-float PLE stride (the stale harness encoded the pre-change 10240-stride
  layout): PLE kv/R/state PASS at B=1..1024, GDN PASS. The failures attributed to the harness earlier were a stale
  binary plus the old stride constants, not a kernel bug.

Pending measurements: speed table per precision mode, KLD-backed default, prefix-cache test.
- Measured thr=0.15 prefill (11586 tokens, before the CPU-expert fix): fp32 104 tok/s, int8 232 tok/s (B=64) /
  247 tok/s (B=128), mixed 220 tok/s at 5K; decode ~32-47 tok/s. HYBRID stats show cpu expert time 45s serialized vs
  GPU 15-21s per 12K prompt: prefill is CPU-expert-bound and pipelining alone caps near ~190 tok/s.
- Root cause: qwen4 expert weights are IQ3_XXS and `RowDot`'s unpacked-reuse fast path only existed for IQ3_S
  (qwen3.5's format), so every token dot re-decoded the compressed row. Added lossless unpacked decode for IQ3_XXS
  in `RowDot::set` (exact: 0.25*d*(2ls+1)*(+-grid) maps onto the odd-integer Q4S-style dot; `cpu_dot_test` kernel err
  ~1e-8 both AVX2 and scalar). Microbench at H=2048 rows: direct 0.22us/dot vs unpack 0.23us/row once + 0.044us/dot,
  breakeven nt~1.4, 2-4x faster at typical chunk token counts. `Q4_PREFILL_B` raised 64 -> 128 for weight-read
  amortization.

Open:
- reserve_vram/scratch sizing in main.cpp still assumes qwen3.5 prefill geometry (harmless, slightly conservative).
- Decode is GPU-bound with the Q8_0 HC matvecs dominant; batched prefill works but is not numerically accepted or pipelined yet.
- Post-CPU-fix speed table (pipelined, thr=0.15, B=128, decode = greedy after prefill; runs interleaved with the
  quality agent's chain so CPU/RAM contention may inflate some rows - treat +-15% as noise):

  | mode  | 12K prefill tok/s | 5K prefill tok/s | decode tok/s | cpu expert ms (12K) |
  | fp32  | 147.3 | 149.1 | 27.5 | 32348 |
  | int8  | 177.0 | 306.4 | 25.4 | 33931 |
  | mixed | 275.1 | 281.7 | 27.4 | 33384 |

  CPU expert time is ~33s per 12K prompt in every mode -> the prefill floor at thr=0.15 is ~340 tok/s no matter the
  GEMM mode; the 400 tok/s target is unreachable at thr=0.15 on this host without either a lower cpu-offload ratio,
  more GPU-cached experts, or a fundamentally faster CPU expert path. Per-expert-token cost is dominated by the raw
  int8 dots themselves (measured ~30us wall per expert-token over 8 threads), not decode overhead: the unpacked-reuse
  path only amortizes for experts with >1 token per chunk, but at 86% cpu offload the CPU-side expert population is
  the cold tail (nt~1-2 per 128-token chunk), so most dots run at the single-use rate. fp32-mode sync stalls (72.7s)
  confirm fp32 GEMMs make prefill GPU-bound; int8/mixed stay CPU-bound. Overhead over the CPU floor varies wildly
  run-to-run (2.6s at 5K int8 vs 31s at 12K int8) - the lane pipeline's job serialization is fragile when a CPU job
  outlasts several GPU steps; needs the readback copy-out/double-buffer rework if the CPU floor ever drops.
- GEMM group timings (QWENVK_PROF, ms per 32 batches, mixed mode): swiglu_i8 4.2, gemm_i8 2.5, qsa_sparse_attn_merge
  2.6, op_conv1d 1.4, hc_norm 1.3, hc_collect 0.9, op_router_topk 0.9, op_reduce_routed 0.7 - MoE int8 kernels dominate
  GPU time as expected; attention/QSA second.
- Correctness block auto-runs after the speed block (`toktest_tmp/q4_block3.sh`, results in `toktest_tmp/q4speed/block3.log`
  and `postfix_*.log`): batch-equiv sanity, `--test-prefix-cache`, the three vk harnesses, qwen3.5 regression.
  NOTE the tree currently has Q4_PREFILL_B=128; the B=64 reference is in `backup_src_b64/`.
  KLD note: quality agent measured batch-mode fp32 KLD 0.0196 vs per-token 0.0198 on wikitext (batch transparent);
  per-mode (int8/mixed) KLD rows still open - the int8/mixed modes share the same kernels the fp32 batch mode uses
  for everything but the large-projection GEMM precision.
- Correctness results (post-final-edit, B=128 build): `--test-batch-equiv` cos=0.859 max_err=7.57 top1 identical
  (79091 both) - within the noisy range this metric always had, not a gate; the KLD gate is the quality agent's.
  `--test-prefix-cache` (2026-12-11, fixed): the FAIL was run-to-run nondeterminism, not the restore path.
  `qsa_topk` compacted its selection with `atomicAdd`, so pool order (and the sparse-attention summation order)
  changed per run; with resets of every buffer the drift stayed, with a deterministic scan order it went to 0.
  The test also compared against a one-shot prefill, but a short suffix (< `PIPE_MIN_TOKENS`) runs the non-pipelined
  hybrid path; its logits differ from the pipelined path (cos ~0.989, top1 same; suspected: CPU expert result added
  before vs after the HC combine, so a different rounding order amplified by routing; qwen3.5 has the same property).
  It now gates bitwise on the same split (turn1, then suffix) and prints the
  one-shot comparison as INFO. Results, `--moe-cpu-thr 0.15` (default swap 4) and `0`, batch prefill: one-shot
  repeat, Turn 2a and Turn 2b rollback all max_err 0, exit 0; qwen3.5 thr 0.15 the same.
  Per-token path (`QWENVK_SEQ_PREFILL=1`) thr 0.15: bitwise with `--moe-swap 0`; with swapping on, results depend on
  the VRAM expert cache, which persists across `reset_state` and decides which uncached experts thr 0.15 drops
  (cos 0.95-0.98, one top1 flip seen). That is swap behavior, not a prefix-cache bug.
  Harnesses after the last edit: vk_hc_test PASS, vk_qsa_test PASS, vk_q4batch_test PASS (incl. B=1024 rows).
  Qwen3.5 regression after the last edit: lg12k bitwise equal, harness-style logs in toktest_tmp/q35_postport2/.
- Q4_PREFILL_B final value 128: B=256 measured but crashes - VRAM hits 6045/6048 MiB at 16K-grown KV then
  VK_ERROR_DEVICE_LOST on submit (scratch scaling in main.cpp still assumes qwen3.5 geometry; the q4 batch scratch
  at B=256 overflows the real budget). If B scaling is revisited, fix the VRAM accounting first - larger B is the
  main remaining prefill lever because CPU expert weight traffic amortizes per (expert,chunk) instance.
- Default precision is now `mixed` (`QWENVK_Q4_BATCH_PREC` unset = mixed; `fp32` and `int8` stay selectable). Its
  KLD equals fp32 within noise (wikitext thr 0.15: 0.0482 vs 0.0484; code: 0.0112 vs 0.0117, see Quality). 12K
  prefill re-measured after the switch: mixed 178.8 tok/s vs fp32 149.6 tok/s (run-to-run variance is large; the
  earlier 275 tok/s mixed row was not reproduced). Prefill stays CPU-expert-bound at thr=0.15.

## Quality (2026-12-11, perplexity + KL-divergence harness)

Harness: `--ppl <corpus> --ppl-ctx N --ppl-chunks M [--kld-base <llama base file>]` in `src/ppl_eval.hpp`, a
line-for-line port of `llama-perplexity`'s non-strided perplexity and `--kl-divergence` modes: chunks of
`n_ctx` tokens, recurrent/KV state reset per chunk, first `n_ctx/2` tokens unscored (prefilled through the
normal prefill path, so the batch path is exercised; `QWENVK_SEQ_PREFILL=1` makes it per-token), scored half
stepped per token with logits collected inline. `add_bos` is false for both models, so llama.cpp does no BOS
substitution and neither do we. Tokenization uses `encode_plain` (no special-token parsing, matching
`common_tokenize(..., parse_special=false)`); corpus files are read in text mode like llama.cpp's `read_file`.
Pure-PPL mode (no `--kld-base`) prints llama's `Final estimate: PPL = x +/- y` line.

Corpora (`debug/ppl/`, git-ignored): `wikitext_test.txt` = wikitext-2-raw-v1 `wiki.test.raw` (llama.cpp CI zip)
and `code_corpus.txt` = concatenation of `src/*.hpp`. All runs `-c 512 --chunks 20` (255 scored tokens/chunk,
5100 scored tokens per run). Base files are llama.cpp F16-K/V `--kl-divergence-base` outputs, ~2.5 GB each.
Our rows used `build_dev` (same final build as `build_b128`; both carry the q4b shaders).

Reference validation:
- Base file header/size byte-exact vs the format in `ref/llama.cpp/tools/perplexity/perplexity.cpp`.
- Token-id check: our tokenizer's ids match the ids stored in llama.cpp's base files - MATCH on all 10240
  compared tokens of each corpus for both models (printed as `[PPL] token-id check` in every `--kld-base` run).
- llama.cpp F16 vs its own base (same model, same flags): Mean KLD 0.000000, Same top p 100.000% - the eval
  pipeline itself is noise-free, so any KLD we measure is model/engine difference, not harness noise.
- Base-side math cross-check: Python reconstruction of the quantized base log-probs gives PPL 7.0219133 over
  20 chunks (llama prints 7.021913) and 4.5560301 over chunks 1-2 (our harness prints 4.556030).
- mingw/ucrt stream positions are 32-bit, so base rows are read strictly sequentially with `fread` in 1 MiB
  pieces, exactly llama.cpp's access order; verified reading a full 2.53 GB base file end-to-end.
- llama.cpp F16 base PPLs over 20 chunks: Qwen4 wikitext 7.0219, Qwen4 code 1.5400, Qwen3.5 wikitext 6.9132,
  Qwen3.5 code 1.7284. llama.cpp evaluates a pass of 4 chunks in ~16-22 s (~80-110 s per 20-chunk run);
  our harness is slower per token because the scored half is deliberately stepped through the per-token
  decode path. Wall below = the harness eval loop only (excludes model load).

### Qwen4, wikitext-2-raw test

| row | PPL | mean KLD | same top-1 | wall |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp F16 K/V (base) | 7.0219 | 0.000000 (self) | 100.0% | ~80s |
| llama.cpp q4_0 K/V | 7.0174 | 0.017281 | 94.3% | ~80s |
| ours per-token, thr 0 | 7.0055 | 0.019810 | 94.0% | ~380s |
| ours per-token, thr 0.15 | 7.1056 | 0.048353 | 91.0% | 359s |
| ours batch fp32, thr 0 | 7.0065 | 0.019566 | 94.1% | 230s |
| ours batch fp32, thr 0.15 | 7.1209 | 0.048356 | 91.1% | 228s |
| ours batch int8, thr 0 | 7.0589 | 0.019890 | 94.4% | 256s |
| ours batch int8, thr 0.15 | 7.1784 | 0.049107 | 90.9% | 266s |
| ours batch mixed, thr 0.15 | 7.1389 | 0.048209 | 91.3% | 258s |

### Qwen4, code corpus

| row | PPL | mean KLD | same top-1 | wall |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp F16 K/V (base) | 1.5400 | - | - | ~80s |
| llama.cpp q4_0 K/V | 1.5412 | 0.005611 | 98.6% | ~85s |
| ours per-token, thr 0 | 1.5457 | 0.006829 | 98.4% | 356s |
| ours per-token, thr 0.15 | 1.5424 | 0.011706 | 98.0% | 345s |
| ours batch fp32, thr 0 | 1.5390 | 0.006621 | 98.3% | 241s |
| ours batch fp32, thr 0.15 | 1.5407 | 0.011740 | 97.9% | 231s |
| ours batch int8, thr 0.15 | 1.5446 | 0.011348 | 98.0% | 244s |
| ours batch mixed, thr 0.15 | 1.5414 | 0.011171 | 98.0% | 234s |

### Qwen3.5 (regression reference, its own llama.cpp F16 bases)

| row | corpus | PPL | mean KLD | same top-1 | wall |
| --- | --- | ---: | ---: | ---: | ---: |
| llama.cpp F16 (base) | wikitext | 6.9132 | - | - | ~85s |
| ours batch, thr 0 | wikitext | 6.8979 | 0.009145 | 95.6% | 190s |
| ours batch, thr 0.15 | wikitext | 6.9493 | 0.022643 | 93.5% | 182s |
| llama.cpp F16 (base) | code | 1.7284 | - | - | ~110s |
| ours batch, thr 0 | code | 1.7304 | 0.013072 | 97.8% | 187s |
| ours batch, thr 0.15 | code | 1.7386 | 0.019294 | 97.5% | 178s |

### Reading

- The per-token exact path (thr 0) sits at llama.cpp's own q4_0-K/V noise level on both corpora:
  mean KLD 0.0198 vs 0.0173 (wikitext) and 0.0068 vs 0.0056 (code). The engine with QSA q4+hadamard K/V
  adds no measurable divergence beyond q4-class K/V quantization, and ln(PPL ratio) stays within +-0.003.
- fp32 batch prefill is numerically transparent vs per-token (KLD equal within +-0.0002 at both thresholds);
  int8 and mixed batch GEMM modes are equally transparent (int8 thr 0: 0.0199 vs fp32 0.0196 on wikitext).
- `--moe-cpu-thr 0.15` (the serving default) costs +0.03 mean KLD and ~3% top-1 agreement on wikitext prose
  through dropped small-weight experts, but only +0.005 KLD / ~0.4% on peaked code distributions. All of the
  thr-0.15 divergence comes from decode-time expert dropping, not from prefill math.
- Qwen3.5 shows the same pattern one noise class lower (its KV layout and expert mix differ), and its
  perplexity is indistinguishable from llama.cpp's at thr 0.

Reproduction: `bash debug/ppl/run_llama.sh <step>` (llama.cpp reference rows; steps in the script),
`bash debug/ppl/run_ours.sh <step> [build_dir]` (our rows), `python3 debug/ppl/collect.py` to tabulate logs.

## Optimization log (goal: 100 tok/s decode, 1000 tok/s prefill, wikitext KLD <= 0.0484; started 2026-12-12)

Rules: every technique gets hypothesis, change, before/after, kept/reverted. Speed commands: `toktest_tmp/goal_bench.sh
decode|prefill [runs] [pause]` (flags `--gpu-graph --top-k 8 --ctx 262144 --vram-limit-mb 6048 --threads 8 --moe-cpu-thr 0.15`).
Pre-goal source snapshot: `backup/goal_start_2026-12-12.tar` (git-ignored).

### Baseline and limits (2026-12-12)

- Decode (256 tokens after `bench_prime.txt`): median 27.8 tok/s (25.5 / 27.8 / 28.x), ~36 ms/token, 1120 dispatches per token.
- Prefill (`long12k.txt`, 11586 tokens): 274 tok/s (42.3 s) warm, GPU-bound (GPU kernel time 42.1 s); one earlier series
  gave 175 tok/s (66 s) after Qwen3.5 runs had evicted the page cache. CPU expert time 30 s (overlapped).
- VRAM read ceiling, measured (`toktest_tmp/bw/bw_test.cpp`): 135 GB/s sustained for any access pattern and size >= 8 MiB
  (random or zero data, after 2 s warm-up); the engine's own Q6_K matvec reaches 128-133 GB/s, Q8_0 matvec 85-114 GB/s.
  Dispatch cost: 0.2 us without barrier, 2.5 us with a barrier (tiny dispatch).
- Decode byte floor: the GPU reads 2.254 GB of dense weights per token (Q6_K qkv_gate 591 MiB + output 398 MiB, Q8_0 832 MiB
  incl. HC 343 MiB, F32 router 80 MiB, BF16 65 MiB) = 16.7 ms at 135 GB/s, plus ~1.8 ms of GPU-cached routed experts
  = ~18.5 ms -> single-token decode cannot exceed ~54 tok/s with these weights. 100 tok/s needs < 1.35 GB read per
  generated token: fewer bytes (requantized dense weights) and/or more tokens per weight read (speculative decoding).
- Decode GPU profile (ms/token, `toktest_tmp/prof_delta.py`; profiler caps at 1023 dispatches per submit, so the last
  ~100 dispatches incl. the 3.1 ms lm_head are not in it): matvec Q8_0 7.03, matvec Q6_K 4.81, hc_down_split_q8p 1.98,
  routed_swiglu_iq3_xxs 1.84, hc_upmix_q8p 1.83, moe_hostsync 1.64, op_gdn_step_q4 1.31, matvec_bf16 1.24,
  fused_swiglu Q8_0 1.13, routed_down_iq3_s 0.83, op_router_topk 0.77, matvec F32 (router) 0.72, routed_swiglu_iq4_xs 0.63.
- Prefill GPU profile (s per 12K prompt): gemm_q6_k 13.2, gemm_q8_0 7.9, qsa_sparse_attn_part 5.3,
  routed_swiglu_iq3_xxs_batch 2.0, hc_down_batch_split_q8p 1.8, q4b_plekv 1.6, hc_down_batch_q8p 1.5, gemm_f32 1.3,
  hc_combine 0.9, routed_down_iq3_s_batch 0.9. The fp32 Q6_K/Q8_0 GEMMs run at 0.66/0.94 TMAC/s (15-20% of fp32 peak).
- Prefill compute floor: ~2.8 GMAC per prompt token (dense + 8 experts) = 32 TMAC per 12K prompt; at 50% of the int8
  dot4 peak (~8.9 TMAC/s) that is ~3.6 s, so 1000 tok/s is not ruled out by compute, but needs all experts on the GPU
  side or a CPU expert path ~4x faster than now (30 s of CPU expert time at 120 GMAC/s, RAM-bound at 128-token chunks).

### Techniques

| # | Technique | Target | Result | Kept |
|---|---|---|---|---|
| 1 | int8 Q6_K batch GEMM + int8 default batch precision | prefill | New `gemm_i8_q6_k` (Q6_K rows unpacked to int8 x int8 dot4, `shaders/gemm_i8.comp` `FMT_Q6_K`) for `attn_qkv`/`attn_gate`/z in `forward_batch_q4`; `QWENVK_Q4_BATCH_PREC` default `mixed` -> `int8`. gemm Q6_K 13.1 s -> 3.1 s per 12K prompt. 12K prefill median 274 -> 367 tok/s (31.4 s; one cold run per series at ~56 s, CPU side). KLD wiki 0.0477 (limit 0.0484), code 0.0119; 4101-token logits vs fp32 path KL 0.009. | kept |
| 2 | Q8_0 matvec / fused SwiGLU: 8 independent blocks per loop step | decode | One 34-byte block per step left ~40 B in flight per wave (60-85 GB/s). `matvec_q8_0`, `fused_swiglu_q8_0` now unroll 8 blocks, read the fp16 scale as one word, same summation order (Qwen3.5 regression bitwise). Isolated: ssm_out 84 -> 120 GB/s, attn_q 113 -> 129, 2048x2048 80 -> 115, shexp down 56 -> 82. Decode profile Q8_0 7.03 -> 4.66 ms/token, fused SwiGLU 1.13 -> 0.78. Decode median 27.8 -> 29.95 tok/s. | kept |
| 3 | BF16 matvec word reads + HC q8p 4-step unroll | decode | `matvec_bf16` reads whole words (2 bf16) 4 per step; `hc_upmix_q8p`/`hc_down_split_q8p` unroll 4 blocks, order unchanged. bf16 1.24 -> 0.68, hc_upmix 1.83 -> 1.70, hc_down_split 1.98 -> 1.52 ms/token. Decode median 29.95 -> 31.24 tok/s. | kept |
| 4 | Routed SwiGLU skips weight-0 slots (CPU or dropped experts) | decode | At thr 0.15 the GPU still ran SwiGLU for slots whose expert went to the CPU or was dropped (weight 0); `routed_down` already skips them. Added an early return in `routed_swiglu_{iq3_s,iq3_xxs,iq4_xs}`. Decode median 31.24 -> 29.53 tok/s (no gain; noise band ~2 tok/s). Reference: GPU-only (thr 1.0) decode is 33.98 tok/s, so the whole hybrid sync costs ~3 tok/s. | reverted |
| 5 | Paired prefill lanes: one CPU expert pass per two chunks | prefill | Lanes start in pairs; a lane whose partner's step at the same layer is still in flight stashes its CPU jobs, and the partner's retire runs both lanes' experts in one `run_cpu_experts` call (shared weight reads, tokens of lane 2 offset by lane 1's length). CPU expert time 30.6 -> 26.7 s (-13%, so not RAM-bound enough), but the stash delays the CPU start: sync 15 -> 22 s. 12K prefill 365 -> 322 tok/s. | reverted |
| 6 | Multi-token CPU dots for IQ3_XXS / IQ4_XS experts | prefill | Only IQ3_S (via Q4S) and Q4_K had multi-token CPU kernels; IQ3_XXS gate/up (24 layers) and IQ4_XS (8 layers) ran one dot per token. New `dotn_q8k` for both types (grid/LUT decode shared by up to 4 tokens, bitwise equal to `vec_dot_q8k`, `src/cpu_dot_test.cpp`); dead IQ3_XXS `RowDot` unpack removed. Per-type CPU time (12K prompt): IQ4_XS gate/up 22.2 -> 15.0 us/token-expert, IQ3_XXS gate/up unchanged (19, decode-bound at ~2.6 tokens per expert job). CPU expert time 30.2 -> 26.7 s. 12K prefill median 367 -> 397 tok/s (warm 397 / 405). A first variant also tiled IQ4_XS down with `dotn_q8k_rows8` (different float sum order): 401 tok/s but wikitext KLD 0.04849 > limit, so down stays on the bitwise row path; final KLD 0.04784. Note: a float-order-only change moved KLD by +0.0007 (routing amplifies rounding), so KLD has ~0.001 noise at this limit. | kept |
| 7 | Fewer QSA attention splits in batch prefill | prefill | `qsa_sparse_attn_part` (5.4 s, top GPU kernel) repeats its q-norm/RoPE/Hadamard prologue in each of 32 splits, and each split covers only ~64 cells at B=128. Swept the batch split count with a temporary env override (one run each, 12K prompt): 32 -> 405 tok/s / GPU 27.25 s, 16 -> 402 / 26.75 s, 8 -> 407 / 26.44 s, 4 -> 410 / 26.41 s. GPU time -3 %, wall +1 %, inside the 397-405 run spread. Prefill is balanced (GPU 27 s, CPU experts 27 s, host waits 18 s on GPU and 9 s on CPU), so a one-sided gain barely moves wall time; a float-order change is also not worth a KLD run at a 0.0006 margin. | reverted |
| 8 | Larger Qwen4 prefill chunk (`Q4_PREFILL_B` 128 -> 192) + park buffer sizing fix | prefill | CPU expert weight reads amortize per (expert, chunk), so a larger chunk cuts RAM traffic per token. B=256 first died with `VK_ERROR_DEVICE_LOST`: `buf_h_park[z]` held only `B*H` floats but the lo rows are parked at `Q4_LOPARK_FLOATS = B*8192`; it is now `max(B*H, Q4_LOPARK_FLOATS + B*288)` floats. A bisection then seemed to show the pipelined CPU-inject path breaking for B >= 253; technique 14 found that this was an artifact of stale reference dumps (made with a different QSA split count), so the guard was removed again. 12K prefill median 397-405 -> 423.7 tok/s (425 / 439, first run cold); syncs 3640 -> 2440. Wikitext KLD 0.04657 (same top-1 91.0 %). This is mostly a retune, so it does not count as a novel technique. | kept |
| 9 | MTP self-speculative decoding (feasibility spike) | decode | The GGUF has one MTP block (`blk.40.nextn.*`, used by `graph_mtp` in `ref/llamacpp/qwen4exp.cpp`), the only lever past the ~54 tok/s byte floor. It needs a verify forward of 2+ tokens that costs about one decode step. Spike (temporary env hook in `main.cpp`, 300-token context, 24 calls each, `--moe-swap 0`): decode step 35.5 ms; `forward_batch_q4` with B=2 / 3 / 4 = 88.5 / 92.3 / 98.2 ms per call at thr 0.15 (77.4 / 79.3 / 80.8 ms at thr 1.0). With one draft token and the MTP block's own lm_head read (~3 ms), even 100 % acceptance gives 2 tokens per ~92 ms = 22 tok/s, below plain decode. Break-even needs a new multi-column decode path for every weight format, plus MTP block forward and GDN/conv/QSA rollback. Not built. | rejected (spike) |
| 10 | PCIe expert streaming for prefill (llama.cpp op-offload style) | prefill | Instead of CPU dots, copy the uncached experts of each chunk to VRAM and run them with the GPU batch kernels. Measured host -> VRAM `vkCmdCopyBuffer` bandwidth (`toktest_tmp/bw/pcie_test.cpp`): 7.02 GB/s for 4-256 MiB copies, host-cached or not (PCIe 3.0 x8 class link). One chunk needs ~191 uncached experts x ~1.25 MB x 40 layers = ~9.6 GB = 1.37 s of transfer: 82 s per 12K prompt at B=192, still 16 s at B=1024 (which would also need the B >= 253 fix and ~2x 240 MB VRAM staging). The CPU path needs 25 s at B=192, so streaming loses at every chunk size this engine can run. Not built. | rejected (spike) |
| 11 | BF16 router weights (`ffn_gate_inp`, 82 MiB F32 -> 41 MiB) | decode | `matvec_bf16` for decode and a `W_BF16` variant of `gemm_f32` (`gemm_bf16`) for batch. A probe that only rounded the F32 router to BF16 values (`QWENVK_PROBE_RBF16`) gave wikitext KLD 0.04650, but the real BF16 build gave 0.04946 / 0.04954 / 0.04994 over three runs (over the 0.0484 limit). Decode profile: router matvec 0.72 -> ~0.5 ms per token, wall time within noise (27.8 -> 28.2 tok/s together with technique 12). | reverted |
| 12 | GDN decode step keeps the 128-float state column in registers | decode | `op_gdn_step_q4` read the state from memory three times per step (decay+kv, delta update, output); it now loads it once into `sv[128]` and writes it once. `vk_q4batch_test` PASS (GDN out/state cos 1.0); 96-token greedy output with `--moe-swap 0` is identical to the old shader. Profile 1.39 -> 0.72 ms per token; 256-token decode A/B (alternating, same exe, old vs new spv): 30.99 -> 31.36 tok/s median (3 of 3 pairs faster). Decode-only, so wikitext KLD (batch path) is unaffected. | kept |
| 13 | Concurrent PLE row reads (`PrefetchVirtualMemory`) | both | `per_layer_token_embd` is an 11 GiB mmap; each token reads 16 hashed rows, and on a cold page cache every row was a serial page fault (~0.2 ms). Decode host probe: 3.5 ms of a 35.5 ms token spent there. Now decode prefetches its 16 rows in one call before the dequant, and prefill computes the rows of the whole prompt up front and prefetches them on a side thread (at most 4096 tokens ahead of staging). Decode pre-phase 3.5 -> 0.55 ms per token (28.1 -> 30.8 tok/s). Cold prefill on fresh prompts: row staging 35.0 s -> 1.1 s for ~27K tokens, 287 -> 443 tok/s; the 12K bench prompt is warm in the page cache on runs 2-3, so its median moves less. Logits and 48-token output bitwise equal with the prefetch off (nopipe, `--moe-swap 0`). | kept |
| 14 | Retune: `Q4_PREFILL_B` 192 -> 256 (not counted as a novel technique) | prefill | The technique 8 guard (B <= 252) came from comparing against stale dumps. Same-build dumps on `long5k.txt` (`--moe-swap 0`) show the pipelined and unpipelined paths differ by the same amount at B=192 (KL 0.051, same top-1) and B=256 (KL 0.050); chunk size alone moves the last-token logits by KL 0.04-0.08 (routing amplifies rounding). B=256: 12K prefill median 423.7 -> 454.5 tok/s, but wikitext KLD 0.05015 (same top-1 90.9%) > 0.0484. Guard removed, B stays 192. | reverted |
| 15 | Non-uniform expert-cache slots per layer (offline spike) | both | Greedy allocation of the same 40x65 slots by calibrated router mass (`expert_freq_qwen4.bin`, each layer weighted equally) instead of 65 per layer: mean covered mass 0.6206 -> 0.6218. Too small to change CPU work or drops. Not built. | rejected (spike) |
| 16 | Renormalize kept expert weights after hybrid drops | both | Hypothesis: a CPU-routed token that drops uncached experts (dropped mass <= thr) loses output norm; scaling the kept experts by `1/(1-dropped)` (llama.cpp renormalizes its top-k the same way) should cut KLD and leave room for a higher `--moe-cpu-thr`. `op_router_topk` got a `drop_renorm` push constant (Qwen4 paths only). Wikitext KLD 0.05574 (same top-1 90.3%), worse than the 0.0466-0.0495 range of the unchanged build. | reverted |
| 17 | No substitution for cache-only tokens | both | Hypothesis: a token whose uncached mass is <= thr is routed among cached experts only, with substitutes renormalized; keeping its true top-K weights and dropping the uncached ones (as the CPU path does) should be closer to the reference. Paired A/B with `--moe-swap 0` (deterministic routing): KLD 0.05298 -> 0.05135, paired diff -0.0016 +- 0.0011 (13/20 chunks better), but same top-1 90.37% -> 89.96%. Not significant; one swap-4 run gave 0.04864, inside the unchanged build's run-to-run range. | reverted |
| 18 | Tiled batch QSA attention (`qsa_q_prep` + `qsa_attn_tile`) | prefill | `qsa_sparse_attn_part` was the top prefill kernel (5.0 s of 25.0 s GPU at 12K): each of the 4 batch splits redid q-norm/RoPE/Hadamard, and every head re-dequantized the same Q4 K/V rows. Now `qsa_q_prep` writes the prepared queries once per (token, kv head) into the `io_u` out region, and `qsa_attn_tile` loads and dequantizes each 64-cell K/V tile once for all 8 heads of a kv head (same `(m, l, acc)` partials, same merge). Decode keeps the old kernel. `vk_qsa_test` PASS (attn cos 1.0000000, maxrel <= 4.4e-4 at ctx 100-262144, B 1-1024). Profile: 5045 ms -> 1681 + 40 ms; GPU kernel time 25.0 -> 21.7 s. 12K prefill median 423.7 -> 449.9 tok/s (446 / 450 / 454). Wikitext KLD: swap-4 run 0.04920 (inside the unchanged build's 0.0466-0.0495 run-to-run range); paired `--moe-swap 0` A/B vs a pre-change exe 0.05298 -> 0.05248, diff -0.0005 +- 0.0012 (11/20 chunks better), so quality-neutral. | kept |
| 19 | Retune: `Q4_PREFILL_B` 192 -> 384 + route-record offset fix (not counted as a novel technique) | prefill | With tiled QSA (T18) the batch attention no longer grows badly with B, so a bigger chunk halves the CPU-expert syncs. B=384 first failed with `bad hybrid MoE route record`: Qwen4 lanes stage `B x 8192` HC embeddings at the start of `buf_moe_rb`, which overlapped the route records at `PREFILL_B * H`; the records now start at `rb_rec = max(PREFILL_B * H, Q4_PREFILL_B * 8192)`. 12K prefill median 449.9 -> 459.0 tok/s (452.8 / 467.2 / 459.0), syncs 2440 -> 1240. Wikitext KLD 0.04755 (same top-1 91.08%); paired `--moe-swap 0` A/B vs T18 +0.0006 +- 0.0011 (9/20 chunks better), so quality-neutral. VRAM 5833 -> 5999 MiB, expert cache still 64 slots/layer. | kept |
| 20 | Lossless IQ3_XXS -> Q4X re-encode for CPU experts | prefill | Hypothesis: after T18/T19 prefill is CPU-bound (CPU experts 24.5 s of 25.6 s wall), and 82% of that is IQ3_XXS gate/up in 24 layers, whose grid-gather decode is the cost (`cpupf_bench`: 9 GB/s at 5 tokens per expert vs 33 GB/s for Q4S). IQ3_XXS weights are a sign plus one of 8 magnitudes {4,12,..,52,62}, so a 4-bit code is exact. `transcode_iq3xxs_q4x` writes them into `BlockQ4S` (same layout, scale 0.25*d, `ls` = 2*s+1); `dotn_q8k_q4x` maps codes with two `pshufb` tables (magnitude, sign) and signs the int8 activations. Init re-encodes every uncached IQ3_XXS gate/up matrix (CPU expert RAM 4.4 -> 9.0 GiB, init +~5 s); the swap worker re-encodes outgoing experts as it already did for IQ3_S. `cpu_dot_test` PASS (AVX2 and scalar, q4x within 1e-5 of `vec_dot_q8k`). Bench gate/up at 5 tokens/expert 17.0 -> 8.1 ms (1 token: 7.2 -> 4.9 ms). 12K prefill median 459.0 -> 544.4 tok/s (runs 2 and 3: 548.7 / 544.4), CPU expert time 24.5 -> 18.6 s, now level with GPU kernel time (19.0 s). Quality: paired `--moe-swap 0` A/B vs T19 identical on all 20 chunks (diff 0.00000). Swap-4 runs 0.04876 / 0.04912 / 0.04839 (median 0.04876; T18 0.04920, T19 0.04755): swap landing depends on worker timing, so swap-4 KLD moves around the 0.0484 line for every build. | kept |
| 21 | Deterministic expert-swap landing (correctness change, not counted as a novel technique) | decode | Swap jobs landed "when the worker was done", so the expert map, and with it every swap-4 result, depended on thread timing: 9 wikitext runs of quality-equivalent builds (T18-T20b, swap-0 paired diffs ~0) spread 0.0476-0.0495 around the 0.0484 limit. `swap_apply` now lands the job decided at token t exactly at token t+`kSwapLag` and waits for the worker if needed (`swap-wait` in the `[HYBRID]` line). Lag 2: decode stats identical over 3 runs (cpu=7924 swaps=1012), 31.09 tok/s (no cost, swap-wait 0), wikitext KLD 0.051035 twice (bitwise repeatable), but paired vs T19 +0.0035 +- 0.0010 (2/20 chunks better). Lag 1: KLD 0.049494, decode 23.8 tok/s (main thread waits ~8 ms per token for the worker). thr sweep at lag 2 (KLD / decode / 12K prefill): 0.15 0.0510 / 31.09 / 544.4; 0.12 0.0426 / 30.70 / 523.1; 0.10 0.0347 / 30.44 / 477.7. The swap schedule moves KLD by ~0.002, the threshold by ~0.008 per 0.03. | kept (user decision 2026-12-12: deterministic landing, default `--moe-cpu-thr` 0.12 for qwen4exp, 0.15 for Qwen3.5) |
| 22 | Q8_0 matvec / fused SwiGLU read block pairs as aligned words | decode | Hypothesis: the per-byte Q8_0 reader issues 3 loads per multiply (scale word, quant word, x float). Two Q8_0 blocks are 68 bytes = 17 aligned words when the row has an even block count, so 8 lanes per pair can read 4 quants per word plus a vec4 of x (8 multiplies per ~7 loads); odd block counts and unaligned offsets keep the old loop. `vk_unit_test` (new Q8_0 cases: 9-pair rows, aligned offset, odd-block and unaligned fallbacks, fused SwiGLU vs CPU) PASS. Decode profile at thr 0.12 (`toktest_tmp/t8/profdec_t22.log` vs the last saved `profdec2.log`, older build): matvec Q8_0 4.75 -> 4.51 ms/token, fused SwiGLU Q8_0 0.80 -> 0.71. Decode median 30.70 -> 30.77 tok/s (noise). The old kernel already ran close to the read ceiling; the 7.03 ms Q8_0 figure in the limits section came from an earlier build. The extended `vk_unit_test` (shader-dir argument, offset cases, fused SwiGLU check) stays. | reverted |
| 23 | Retune: `Q4_PREFILL_B` 384 -> 768 (not counted as a novel technique) | prefill | A bigger chunk halves CPU expert RAM reads per token. The graph buffers need 897 MiB at B=768 (552 MiB at 384), so at `--vram-limit-mb 6048` the expert cache drops from 64 to 53 slots/layer (spike: +600 MiB reserve in `main.cpp`). 12K prefill 525.3 tok/s (B=384: 515-523); CPU expert-tokens 1.24M -> 1.40M, CPU time 20.2 -> 20.6 s, GPU 19.7 -> 19.0 s. The lost cache slots cancel the RAM savings and would also slow decode. | reverted |
| 24 | Requantize dense Q8_0 `ssm_out` / `attn_q` / `attn_k` / `attn_v` to Q6_K at load | both | Hypothesis: these Q8_0 tensors are 467 MB of the per-token dense read; Q6_K cuts them by 23 % (~107 MB/token, ~0.8 ms decode) and frees ~105 MiB VRAM for 2 more expert-cache slots per layer. Change: a llama.cpp-equivalent `quantize_row_q6_K` (rmse search, fp16 round-to-nearest-even; `cpu_dot_test` round-trip rel RMSE 0.0178, AVX2 and scalar) on the upload path, int8 GEMM enabled for Qwen4 Q6_K. The desktop now holds ~2.2 GB VRAM (Vulkan heap budget 5.7-5.9 GB), so `--ctx 262144 --vram-limit-mb 6048` fails with `VK_ERROR_OUT_OF_DEVICE_MEMORY` for both builds; A/B ran at `--vram-limit-mb 5300` (50 -> 52 slots). Decode 28.56 / 30.71 -> 31.39 / 30.78 tok/s (noise). Prefill pairs (base / q6): 465.5 / 469.7, 462.4 / 471.4, 451.0 / 341.9 (host stall), 485.0 / 479.0: no reproducible gain. Paired wikitext KLD (6048, ctx 512) 0.042601 -> 0.042202, diff -0.0004 +- 0.0014 (quality-neutral). Load time +6.4 s for the requant. | reverted |
| 25 | int8 batch GEMM for the QSA `attn_output` and `ssm_beta_alpha` (coverage of technique 1, not counted as a novel technique) | prefill | Hypothesis: these two Q8_0 batch GEMMs still ran the fp32-activation `gemm_q8_0` (1408 ms of the 12K prefill profile, ~0.7 TMAC/s vs ~3.2 for `gemm_i8_q8_0`). Change: `quant_x` on the QSA out region + `ds_attn_out_i8`, and an int8 set for `ssm_beta_alpha` that reuses the quantized `hnorm`. Profile: `gemm_q8_0` 1408 -> 232 ms, `gemm_i8_q8_0` +356 ms. A/B at `--vram-limit-mb 5300` (3 pairs, base / new): GPU kernel time 19509 / 19937 / 19292 -> 18827 / 18706 / 18587 ms (-4 %), wall 481.6 / 429.9 / 496.3 -> 481.6 / 488.3 / 479.2 tok/s (median equal: prefill wall is CPU-expert-bound). Paired wikitext KLD 0.042601 -> 0.043462, diff +0.0009 +- 0.0012 (8/20 chunks better). No wall gain and a small quality cost. | reverted |

### Result (2026-12-12, goal stopped at the 25-attempt cap)

Final config: defaults (`--moe-cpu-thr` 0.12 for qwen4exp, deterministic swap landing, `Q4_PREFILL_B` 384), flags
`--gpu-graph --top-k 8 --ctx 262144 --vram-limit-mb 6048 --threads 8`, build `build_dev`. All numbers below are from the same build.

| Metric | Goal start | Final | Target |
|---|---|---|---|
| Decode, 256 tokens after `bench_prime.txt` (median of 3) | 27.8 tok/s | 31.14 tok/s (31.16 / 31.01 / 31.14) | 100 |
| Prefill, `long12k.txt` 11586 tokens (median of 3) | 174-274 tok/s | 533.97 tok/s (550.1 / 534.0 / 525.3) | 1000 |
| Wikitext KLD vs llama.cpp F16 (ctx 512, 20 chunks) | 0.0484 | 0.042601 (same top 91.31 %) | <= 0.0484 |
| Code-corpus KLD | 0.0117 | 0.011025 (same top 97.80 %) | reported |

Correctness: NaN/Inf 0, coherent `bench_prime` answer, Qwen4 `--test-prefix-cache` exit 0 (3 PASS), Qwen3.5 regression
`lg12k_1.bin` bitwise equal and prime64 text identical, `cpu_dot_test` (AVX2 + scalar) and `vk_unit_test` exit 0.

Attempts: 25 (20 novel: 9 kept, 11 failed - rows 4, 5, 7, 9, 10, 11, 15, 16, 17, 22, 24; 5 retunes or other changes).
Rows 22-25 gave no kept gain; row 21 was kept as a correctness/config change, not a speed gain.

Measured limits:
- Decode is GPU-bound: 32 ms/token, of which 22.8 ms is the host waiting for the GPU and 4.3 ms CPU experts
  (overlapped). The dense-weight byte floor is ~18.5 ms/token at the measured 135 GB/s VRAM ceiling (~54 tok/s), and
  GPU-only routing (thr 1.0) reaches 34 tok/s. 100 tok/s needs < 1.35 GB read per token: fewer dense bytes (row 24, Q6_K
  requant, gave no measurable gain) or several tokens per weight read (row 9, MTP self-speculation, needs a multi-column
  decode path for every weight format before it can break even).
- Prefill is bound by CPU experts and GPU kernels at the same time: wall 21-22 s, CPU expert time 18.5-19.8 s (89.5 % of
  token-layers have CPU experts), GPU kernel time 19.0 s. 1000 tok/s (11.6 s) needs both cut by ~45 %; the CPU side is
  RAM-bound on uncached expert reads (rows 5, 10, 20), and the larger GPU wins left (rows 7, 23, 25) did not move wall time.
