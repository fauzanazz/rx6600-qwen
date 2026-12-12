# QSA kernels (`qwen4exp` sparse attention)

This is the integration contract for the Qwen Sparse Attention kernels in `shaders/qsa_*.comp`.
It covers text-only, single-sequence decode and contiguous prefill batches. The kernels implement the
llama.cpp `qwen4exp` semantics for full-attention layers with indexer compress ratio 4: 4 indexer heads
of 128 dimensions, 4 tokens per pool, and top-512 pool selection.

The CPU reference implementation is `src/qsa_ref.hpp`; the standalone validation harness is
`src/vk_qsa_test.cpp`.

## Constants and conventions

- Token positions are absolute, zero-based, contiguous positions. `pos0` is the position of batch token 0;
  batch token `bt` has `pos = pos0 + bt`.
- `KPOOL = 4`; pool id `p` covers token positions `4p .. 4p+3`.
- `pool_cap = ceil(max_ctx / 4)`, `pool_pairs = ceil(pool_cap / 2)`.
- Visible completed pools for a query at `pos`: `nvis = min((pos + 1) / 4, pool_cap)` using integer division.
- Incomplete-tail length: `ntail = (pos + 1) & 3`.
- Attention has 16 query heads of 256 dimensions and 2 KV heads. Query heads 0..7 use KV head 0;
  heads 8..15 use KV head 1.
- Indexer score scale is exactly `1/sqrt(128) = 0x3db504f3` (`0.08838834764831845f`).
  The scale is applied after summing the per-head ReLU dot products.
- Attention logit scale is `1/sqrt(256) = 0.0625`.
- RMS epsilon and rope theta come from the model (`1e-6`, `1e7` for this GGUF).
- RoPE is NeoX-style rotation of only the first 64 dimensions. Pair `i` and `i+32` for `i < 32`:
  `(x0, x1) -> (x0 cos - x1 sin, x0 sin + x1 cos)`. Dimensions 64+ are unchanged.
  Attention uses the token position. Pooled indexer keys use position `4 * pool` (the first position in the block).
- `shaders/qsa_rope.glsl` contains the exact float frequency table for theta 1e7 and a fused-Cody-Waite
  sin/cos reduction. Do not replace it with naive `pow`/`cos` at large positions: the error reaches 2e-2
  radians at 256K.

## Inputs produced elsewhere in the graph

For each QSA layer and contiguous batch of `B` tokens:

- `rawk`: float indexer keys before normalization, layout `rawk[bt*128 + d]`.
- `rawq`: float indexer queries before normalization, layout `rawq[bt*512 + h*128 + d]`, `h < 4`.
- `idx_k_norm`: 128 floats; `idx_q_norm`: 128 floats.
- `qkv`: float attention projection output, stride 16384 floats per token:
  - query/gate for head `h`: `qkv[bt*16384 + h*512 + 0..255]` and `+256..511`;
  - raw K: `qkv[bt*16384 + 8192 + kvh*256 + d]`, `kvh < 2`;
  - raw V: `qkv[bt*16384 + 8704 + kvh*256 + d]`.
- attention q/k RMS norms are in the engine norm buffer as 256+256 contiguous floats; `norm_off` is the float
  index of q norm.
- the K/V cache for QSA layers is written by `qsa_kv_write` (the existing writer with exact-rope
  trigonometry); QSA attention does not write K/V. Do not use the older naive-rope writer for QSA rows.

The kernels implement llama.cpp's Hadamard rotations around the quantized K/V cache, gated by a `had`
push-constant flag (1 in production; the harness CPU reference mirrors it). After RoPE, K is rotated with the
256x256 Sylvester Hadamard matrix (q likewise inside `qsa_sparse_attn_part`), V is rotated per 64-dim chunk
with H64 inside `qsa_kv_write`, and `qsa_sparse_attn_merge` unrotates the accumulated V with H64 before the
sigmoid gate. Rotations use unnormalized fast Walsh-Hadamard butterflies scaled by 1/sqrt(n) (1/16 for H256,
1/8 for H64), matching `llama_mul_mat_hadamard`'s orthonormal transform up to floating-point reordering.
In exact math q,k rotations cancel in the dot product and the v rotation cancels in the unrotation; they only
redistribute quantization error (measured: attention-output cos vs f16 exact improves from 0.9891 to 0.9953 on
the golden layer-3 case). The indexer keys and pooled cache are never rotated, matching llama.cpp
(`lid_k_hdmd` is false).

All descriptor offsets passed to `VkBackend::alloc_ds4` are byte offsets. Push constants and shader indexing
units below are element counts where stated.

## Persistent per-layer state

### Pooled indexer-key cache

One buffer or one per-layer slice:

```text
pooled_u32[128 * pool_pairs]
```

Transposed, packed-f16 layout:

```text
word = pooled_u32[d * pool_pairs + (pool >> 1)]
low 16 bits = pool even, high 16 bits = pool odd
value = f16(pooled_key[d])
```

`qsa_pool_write` uses bit-disjoint `atomicAnd` + `atomicOr`, so two adjacent pools can be written safely by
different workgroups. Initial contents do not matter for pools that will be written; padding pools are never read.

Size per layer:

```text
128 * ceil(ceil(max_ctx/4) / 2) * 4 bytes
```

### Tail accumulator

One float array per layer:

```text
tail_acc[128]
```

It is the raw, unnormalized sum of indexer keys in the current incomplete block (not divided by 4). It is zero at
a block boundary. Size: 512 B per layer.

### Checkpoint and rollback rule

For a prefix-cache checkpoint whose position is `p` (the next token position), save `tail_acc[128]` for every QSA
layer. `tail_acc` must represent positions `4*floor(p/4) .. p-1`; if `p % 4 == 0` it is zero.

Only this 512 B/layer needs checkpointing. Do not checkpoint or clear the pooled cache:

- complete pools before the checkpoint are immutable;
- the pool containing a mid-block checkpoint is incomplete and will be recomputed before it becomes visible;
- later stale pools are invisible after rollback and are atomically overwritten when recomputed.

After restoring `tail_acc`, resume ingestion with the normal `pos0` batch logic below. `qsa_pool_write` reads the
carry-in accumulator only when `pos0 % 4 != 0` and only for pool `pos0 / 4`.

## Scratch buffers

These can be independent buffers. The test uses one `io` u32 buffer for selection, attention output and attention
partials.

Per tile of `B` tokens:

| data | layout | size |
| --- | --- | --- |
| raw indexer K | `B*128` f32 | input |
| raw indexer Q | `B*512` f32 | input |
| prepared indexer Q | `B*512` f32 | `qprep[bt*512+h*128+d]` |
| scores | `B*score_stride` f32 | `score[bt*score_stride+pool]` |
| selection | `B*512` u32 | pool ids, `0xffffffff` padding |
| attention output | `B*4096` f32 bits | `out[bt*4096+h*256+d]` |
| attention partials | `B*2*nsplit*2064` u32 | split-K scratch |

`score_stride` must be at least the largest `nvis` in the tile; using `pool_cap` is simplest. Only elements
`< nvis` are written or read, so no score initialization is required.

Attention partial layout, in u32 elements:

```text
base = part_off + (bt*2 + kvh) * nsplit * 2064 + split * 2064
base + hh*2       = float bits of running max m, hh < 8
base + hh*2 + 1   = float bits of running sum l
base + 16 + hh*256 + d = float bits of unnormalized V accumulator
```

The output has the sigmoid gate already applied, matching llama.cpp `attn_gated` and the input expected by `wo`.

## Push constants

All pipelines use `VkBackend::pipe_layout_fused` (4 storage-buffer bindings, 64-byte push-constant capacity).

```cpp
struct PoolPC {
    uint32_t pos0, nb, first_pool, pool_cap, pool_pairs;
    float rms_eps, rope_theta;
};                       // 28 bytes

struct TailPC {
    uint32_t pos0, nb;
};                       // 8 bytes

struct QueryPC {
    uint32_t pos0, nb;
    float rms_eps, rope_theta;
};                       // 16 bytes

struct ScorePC {
    uint32_t pos0, pool_cap, pool_pairs, score_stride;
};                       // 16 bytes

struct TopkPC {
    uint32_t pos0, pool_cap, score_stride, sel_stride; // sel_stride = 512
};                       // 16 bytes

struct AttnPC {
    uint32_t pos0, max_ctx, k_off, v_off, kv_off, norm_off;
    float rms_eps, rope_theta;
    uint32_t nb, sel_off, out_off, pool_cap, nsplit, part_off;
};                       // 56 bytes
```

`k_off` and `v_off` are unused by the QSA attention kernels but should be 8192 and 8704 for consistency with
`qsa_kv_write`. `kv_off` is a u32 element offset into the K/V cache. `sel_off`, `out_off` and `part_off`
are u32 element offsets in the I/O buffer.

For the existing KV writer use the engine's existing PC:

```cpp
struct FullPC {
    uint32_t pos0, max_ctx, k_off, v_off, kv_off, norm_off;
    float rms_eps, rope_theta;
    uint32_t nb;
};
```

`max_ctx` is the allocated KV capacity stride, not necessarily the current token count. For full-attention layer
index `fidx`, the engine layout is `kv_off = fidx * 2 * max_ctx * 72`.

## Descriptor bindings

Every shader has the fused 4-binding shape. Unused bindings must still be valid buffers; bind a small dummy or
reuse another bound buffer.

| shader | binding 0 | binding 1 | binding 2 | binding 3 |
| --- | --- | --- | --- | --- |
| `qsa_pool_write` | raw K f32 | pooled u32, read/write | idx K norm f32 | tail acc f32, read |
| `qsa_tail_write` | raw K f32 | unused | unused | tail acc f32, write |
| `qsa_index_query` | raw Q f32 | idx Q norm f32 | qprep f32, write | unused |
| `qsa_score` | qprep f32 | pooled u32 | scores f32, write | unused |
| `qsa_topk` | scores f32 | selection u32, write | unused | unused |
| `qsa_sparse_attn_part` | qkv f32 | KV cache u32 | attention norms f32 | io u32, read/write |
| `qsa_sparse_attn_merge` | qkv f32 | KV cache u32 (unused) | norms f32 (unused) | io u32, read/write |
| `qsa_q_prep` | qkv f32 | KV cache u32 (unused) | attention norms f32 | io u32, writes the out region |
| `qsa_attn_tile` | qkv f32 | KV cache u32 | norms f32 (unused) | io u32, reads out region, writes partials |

## Dispatch order

Insert a storage barrier (`vk.cmd_barrier()` or equivalent) between every step listed. The important ordering is:
pooled keys before scores, prepared queries before scores, scores before top-k, top-k before attention, partials
before merge, and tail update after any pool write that reads the old accumulator.

For a contiguous tile of `B` tokens starting at absolute `pos0`:

```cpp
// Existing engine work: produce qkv, rawk, rawq, then write K/V.
dispatch(qsa_kv_write, x=2, y=B, z=1);

first_pool = pos0 / 4;
n_new = (pos0 + B) / 4 - pos0 / 4;   // integer division
if (n_new)
    dispatch(qsa_pool_write, x=n_new, y=1, z=1);   // one workgroup per completed pool
barrier();
dispatch(qsa_tail_write, x=1, y=1, z=1);
barrier();

dispatch(qsa_index_query, x=4, y=B, z=1);          // one workgroup per indexer head/token
barrier();
dispatch(qsa_score, x=ceil(pool_pairs/256), y=B, z=1);
barrier();
dispatch(qsa_topk, x=B, y=1, z=1);                 // one 1024-thread workgroup per token
barrier();
dispatch(qsa_sparse_attn_part, x=2, y=B, z=nsplit);   // decode (B=1)
// batch (B>1) instead: dispatch(qsa_q_prep, x=2, y=B, z=1); barrier(); dispatch(qsa_attn_tile, x=2, y=B, z=nsplit);
barrier();
dispatch(qsa_sparse_attn_merge, x=2, y=B, z=1);
barrier();
// attention output replaces the full-attention output as the wo input.
```

Decode is the same sequence with `B=1`. In decode `n_new` is 1 only when `pos % 4 == 3`; otherwise skip
`qsa_pool_write` but still run `qsa_tail_write`.

`qsa_index_query` may be moved before the pool-write barrier because it is independent of pooling. The simple order
above is always correct.

### Batch tiling at long context

Score memory is inherently `B * context/4` floats. The kernels support `B` up to `GpuGraph::PREFILL_B`, but a
1024-token tile at 256K needs 256 MiB just for scores. Process prefill in smaller contiguous tiles (32 is a good
default) and make the descriptor byte offsets point at that tile's `rawk/rawq/qkv` rows. Keep `pos0` absolute.
Selection, partials and output can then be tile-local because all kernel batch indices are tile-relative.

Subgroup requirement: the attention partial kernel supports subgroup sizes 32 and 64 only (RX 6600 uses 32).

## Kernel semantics

### `qsa_pool_write`

One 128-thread workgroup per newly completed pool. It:

1. starts with the carry-in tail accumulator if this pool crosses `pos0`;
2. adds raw keys from this batch in position order;
3. divides the sum by 4;
4. applies RMS norm over 128 dims and multiplies by `idx_k_norm`;
5. applies rope at position `4*pool`;
6. converts to f16 and atomically writes the correct 16-bit half of the transposed packed cache.

`first_pool` in the PC must be `pos0/4`; workgroup x index is added to it.

### `qsa_tail_write`

One 128-thread workgroup. It writes the absolute end-of-batch tail accumulator. If the batch ends exactly at a
block boundary it writes zero. If the final partial block starts before `pos0`, it carries in the old accumulator.

### `qsa_index_query`

Dispatch x=4 heads, y=B. Applies RMS norm and `idx_q_norm` per 128-dim indexer head, then rope at the query token
position. Output layout is identical to input layout.

### `qsa_score`

Each thread handles two adjacent pools packed in one u32. For each visible pool `b`:

```text
score[b] = (sum over h=0..3 of max(dot(qprep[h], pooled_key[b]), 0)) / sqrt(128)
```

Dot products use the f16 pooled value exactly as stored. Invisible or padding pools are not written.

### `qsa_topk`

One 1024-thread workgroup per query token. It scans only `pool < nvis` and performs a bitwise 4-pass MSD radix
selection of the largest 512 scores. Output is u32 pool ids, with `0xffffffff` padding when `nvis < 512`.
Output order is deterministic: pools above the cutoff come first in ascending pool id, then cutoff ties in ascending
pool id (first `needtie` of them). Each thread counts its strided pools, a subgroup + shared-memory exclusive scan
gives its write offset, then it writes in a second pass. The earlier `atomicAdd` compaction made the order depend on
thread timing; the sparse-attention sum follows selection order, so logits drifted run to run (cos ~0.99) and the
prefix-cache test could never pass bitwise.

The float-to-order-key transform is the standard monotonic bitwise transform, so finite floats, infinities and
negative values order consistently. Scores are finite for visible pools in normal operation.

### `qsa_sparse_attn_part` + `qsa_sparse_attn_merge`

`part` dispatch x=KV head, y=token, z=split. Each workgroup prepares normalized/roped queries for its 8 query
heads, expands the selected pools into cells, appends the reverse-ordered tail cells, dequantizes q4 K/V, performs
online-softmax accumulation for a contiguous chunk of cells, and writes partial `(m,l,acc)`.

Cell order inside the complete list is selection order; within each selected pool positions ascend. Tail cells are
`pos, pos-1, ...`. The merge kernel combines splits in ascending split order, normalizes by `l`, applies the
sigmoid gate from `qkv`, and writes the final attention output.

The split count is flexible. The test uses:

```cpp
nsplit = B >= 128 ? 1 : (B >= 16 ? 4 : 32);
```

Any value works if the partial scratch is sized for it and z-dispatch equals it. Use 32 for decode; use 1 for very
large prefill tiles because token parallelism already fills the GPU.

The kernels read the existing q4_64 K/V layout. Per token and KV head there are 36 u32: four independent 64-dim
blocks of 9 u32. In each block, word 0 packs two f16 scales (low for dims 0..31 of the block, high for 32..63);
words 1..8 pack 4-bit integer codes. The dequantized value is `(code - 8) * scale`.

### `qsa_q_prep` + `qsa_attn_tile` (batch path)

The engine's prefill (and the test for `B > 1`) splits `part` in two. `qsa_q_prep` (x=KV head, y=token) runs the
same q RMS-norm, RoPE and Hadamard once per (token, KV head) and writes the 8 prepared heads to the `out` region of
`io` (`out_off + bt*4096 + kvh*2048`), which merge overwrites later. `qsa_attn_tile` (64 threads, x=KV head,
y=token, z=split) walks the same cell list in the same order, 64 cells per tile: one thread per cell dequantizes K
and computes the 8 head scores, then one thread per 4 dims dequantizes V and accumulates all 8 heads, with one
softmax rescale per tile. It writes the same `(m,l,acc)` partials as `part`, so `merge` is unchanged. Only the float
summation order differs from `part` (test: attn cos 1.0000000, maxrel <= 4.4e-4).

## Dense-causal equivalence

When `nvis <= 512`, all visible pools are selected. The selected complete blocks plus the incomplete tail cover
exactly positions `0..pos` once, so the result is dense causal attention up to floating-point reduction order.
This is validated at contexts 100, 1024 (batch 1024) and 2051.

## VRAM use

Persistent pooled-cache memory (10 QSA layers):

| max context | pool cap | per layer | 10 layers |
| ---: | ---: | ---: | ---: |
| 32K | 8192 | 2 MiB | 20 MiB |
| 128K | 32768 | 8 MiB | 80 MiB |
| 256K | 65536 | 16 MiB | 160 MiB |

Tail state is 512 B/layer (5 KiB total), plus 512 B/layer per prefix checkpoint.

Scratch with the test split policy, excluding the already-existing qkv buffer:

| shape | 32K | 128K | 256K |
| --- | ---: | ---: | ---: |
| decode B=1 | about 0.55 MiB | about 0.64 MiB | about 0.77 MiB |
| prefill tile B=32 | about 3.6 MiB | about 6.6 MiB | about 10.6 MiB |

The tile-B32 breakdown at 256K is: score 8 MiB, selection 64 KiB, output 512 KiB, attention partials 2.016 MiB,
plus small rawq/qprep buffers. `qkv` itself is another `B*16384*4` bytes (2 MiB at B=32, 64 MiB at B=1024) but is
already part of the engine's batch activation path.

## Measured kernel times

RX 6600, `vk_qsa_test.exe` final run, milliseconds per kernel dispatch. Batch rows are B=8; prefill tiling does not
change the per-token math. These are wall-time batch measurements inside one Vulkan submission and have roughly
10-20% run-to-run noise.

| context | mode | query | score | top-k | attention part+merge |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | decode | 0.017 | 0.029 | 0.078 | 0.292 |
| 32K | B=8 | 0.015 | 0.044 | 0.094 | 0.772 |
| 128K | decode | 0.024 | 0.045 | 0.185 | 0.295 |
| 128K | B=8 | 0.021 | 0.157 | 0.163 | 0.816 |
| 256K | decode | 0.033 | 0.064 | 0.252 | 0.271 |
| 256K | B=8 | 0.020 | 0.240 | 0.190 | 0.703 |

## Validation results

Final `vk_qsa_test.exe` result: `QSA test PASS`.

Golden layer-3 checks:

- pooled keys: GPU/CPU cos 0.9999999, max rel 9.76e-04; CPU/llama.cpp cos 1.0000000 (max rel 1.98e-02
  against the pre-scatter f32 golden node, expected from the intentional f16 cache); tail exact;
- indexer scores: GPU/llama.cpp cos 1.0000000, max rel 1.30e-06; selection identical (`sel_bad=0`, `ties=0`) for
  the 4 long-context golden queries, and the expanded selected-cell set matches `kq_mask_qsa` exactly
  (`mask_bad=0`);
- attention on the same q4 cache: GPU/CPU cos 1.0000000, max rel 3.80e-04.
  GPU/llama.cpp f16 attention output is cos 0.9891216 and max abs 1.17e-01; that gap is dominated by
  q4 K/V cache quantization (with llama.cpp's Hadamard rotation active), not by QSA selection or attention math.
  An unquantized CPU reconstruction of the same golden nodes matches llama.cpp at printed cos 1.0000000 with
  max abs 3.95e-04 (large max-rel entries are near-zero values).

Random GPU/CPU checks at 100, 1024 (B=1024), 2051 (B=1 and B=8), 4537, 40000 (B=1 and B=8), 32768, 131072 and 262144 context:

- query preparation cos 1.0000000, max rel at most 5.14e-05;
- selections identical except permitted exact ties (`sel_bad=0` everywhere);
- sparse attention cos 1.0000000, max rel at most 6.28e-04, max abs at most 7.90e-07;
- dense-equivalence cases pass at cos 1.0000000, max rel at most 6.16e-04;
- partial-block pool writes pass for unaligned starts and zero-new-pool batches, with exact tail accumulators.

Random score rows are bit-identical between GPU and CPU in the final run (max abs 0.0), so the exact selection
checks are bit-exact rather than merely tie-tolerant.

## Reproduce

From the repository root in WSL:

```bash
for s in shaders/qsa_*.comp; do
  n=$(basename "$s" .comp)
  tools/vktools/glslang/bin/glslangValidator -V --target-env vulkan1.2 -Ishaders "$s" -o "build_dev/$n.spv"
done

tools/vktools/zig/zig c++ -target x86_64-windows-gnu -std=c++20 -O3 -mavx2 -mfma -mf16c \
  -Isrc -Itools/vktools/include src/vk_qsa_test.cpp -o build_dev/vk_qsa_test.exe

./build_dev/vk_qsa_test.exe build_dev
```

The optional second argument is the first Qwen4 GGUF shard path; the default is
`C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf`.
