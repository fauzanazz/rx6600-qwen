# HC kernels (`qwen4exp` hyper-connections)

Integration contract for the standalone Hyper-Connection kernels in `shaders/hc_*.comp` and the
validation/timing harness `src/vk_hc_test.cpp`. These kernels implement the llama.cpp
`build_hc_mix` / `build_hc_combine` math with fp32 accumulation and exact Q8_0 dequantization.

## Model constants

- 4 residual streams, 2048 floats each. `R` is 8192 floats ordered as stream-major:
  stream `s` occupies `[s*2048, (s+1)*2048)`.
- Layer down/inject matrix: Q8_0, `K=8192`, `M=260` rows. Rows `0..255` are the low-rank gate;
  rows `256..259` are the four injection scalars. The output-head down matrix uses `M=256`.
- Up matrix: Q8_0, `K=256`, `M=8192` rows.
- Mixed output is 2048 floats. Decode is `B=1`; the prefill kernels are written for token batches
  up to `PREFILL_B=1024`.

The math for one token is:

```text
xn[r] = R[r] * rsqrt(mean_square(R[s*2048:(s+1)*2048]) + eps) * hc_norm[r]
lo[j] = 0.25 * dot(down[j,:], xn)                              (j < 256, then SiLU)
inject[j-256] = 0.25 * dot(down[j,:], xn)                      (j = 256..259, no SiLU)
gate[row] = dot(up[row,:], lo[0:256])                          (row = s*2048+i)
mixed[i] = 0.25 * sum_s xn[s*2048+i] * sigmoid(gate[s*2048+i])
R[s*2048+i] += block_out[i] * 2*sigmoid(inject[s])
```

## Packed weight layout

All `*q8p.comp` kernels use a row-local packed Q8_0 layout, not the GGUF block order. It has the
same byte count as GGUF Q8_0. For a row with `nb=K/32` blocks:

```text
bytes 0 .. nb*2-1        fp16 scales for blocks 0..nb-1
bytes nb*2 .. nb*34-1    32 int8 weights for blocks 0..nb-1, contiguous
row stride               nb*34 bytes (same as GGUF)
```

Convert each row independently:

```cpp
for (uint32_t ib = 0; ib < nb; ++ib) {
    memcpy(dst + row*rowbytes + ib*2,           src + row*rowbytes + ib*34,     2);
    memcpy(dst + row*rowbytes + nb*2 + ib*32,   src + row*rowbytes + ib*34 + 2, 32);
}
```

`rowbytes` is `nb*34`; `dst` and `src` have the same size.

All row strides here are divisible by 4 for the HC shapes. `w_off_bytes` must also be 4-byte aligned.

### Up-matrix row permutation

`hc_upmix_q8p.comp` additionally expects the up rows in output-dimension-major order. Source row
`s*2048+i` is stored at destination row `i*4+s` before applying the packing above. This makes the
four rows needed for one output dimension contiguous. The same packed/permuted image is used by the
batched up GEMM; `hc_collect.comp` knows how to read this row order, so no second copy of the up
matrix is needed.

```cpp
// up GGUF row (s*2048+i) -> packed/permuted row (i*4+s)
for (uint32_t i = 0; i < 2048; ++i)
    for (uint32_t s = 0; s < 4; ++s)
        memcpy(up_permuted + (size_t(i)*4+s)*rowbytes,
               up_gguf + (size_t(s)*2048+i)*rowbytes, rowbytes);
pack_q8_rows(up_permuted);  // then upload; down matrices are packed without this permutation
```

Down matrices are packed in their original row order.

## Kernel contracts

Push constants are little-endian uint32/float32 fields in the order shown. Descriptor offsets are
normally zero; strides are in floats unless a field says bytes.

### `hc_norm.comp` — RMS-normalize four streams

Bindings, non-fused 3-buffer layout:

| binding | type | contents |
| --- | --- | --- |
| 0 | readonly float | residual `R` |
| 1 | readonly float | HC norm weights |
| 2 | writeonly float | normalized `xn` |

```cpp
struct HcNormPC { uint32_t w_off; float eps; uint32_t r_stride; uint32_t pad; };
```

- `r_stride=8192` for contiguous tokens.
- Decode dispatch: `(4,1,1)`. Batch dispatch: `(4,B,1)`.
- Output token `bt`, stream `s`, index `i` is at `(bt*r_stride)+s*2048+i`.

### `hc_down_split_q8p.comp` — split-K down matvec partials

Bindings:

| binding | type | contents |
| --- | --- | --- |
| 0 | readonly uint | packed down weight bytes |
| 1 | readonly vec4 | normalized `xn` |
| 2 | writeonly float | partials |

```cpp
struct HcDownSplitPC {
    uint32_t M;             // 260 layer, 256 head
    uint32_t K;             // 8192
    uint32_t w_off_bytes;
    uint32_t x_stride;      // 8192
    uint32_t split;         // decode: 4
    uint32_t chunk_blocks;  // ceil((K/32)/split)
    uint32_t pad0;
    uint32_t w_bytes;       // informational, currently unused
};
```

Partial layout is `(bt*split + sp)*M + row` in floats.

Decode dispatch: `(ceil(M*split/4), 1, 1)`. Use `split=4`,
`chunk_blocks=64` for `K=8192`.

This kernel also works for batch dispatch `(ceil(M*split/4), B, 1)`, but the tiled batch kernel
below is faster for prefill.

### `hc_down_reduce.comp` — deterministic reduction, scale, low-rank SiLU

Bindings:

| binding | type | contents |
| --- | --- | --- |
| 0 | readonly float | split partials |
| 1 | readonly float | unused; bind any valid float buffer (use binding 0) |
| 2 | writeonly float | `lo` output |

```cpp
struct HcDownReducePC {
    uint32_t M;
    uint32_t split;
    uint32_t lo_n;      // 256 (or min(256,M))
    float scale;        // 0.25
    uint32_t y_stride;  // M for contiguous decode lo
    uint32_t pad0, pad1, pad2;
};
```

Dispatch `(ceil(M/256), B, 1)`. Rows `< lo_n` receive SiLU; rows `lo_n..M-1` remain raw injection
values. The split loop order is fixed and deterministic for a fixed `split`.

### `hc_upmix_q8p.comp` — fused decode up matvec + collect

Bindings, fused 4-buffer layout:

| binding | type | contents |
| --- | --- | --- |
| 0 | readonly uint | packed/permuted up weight bytes |
| 1 | readonly vec4 | `lo`, including injection rows after offset 256 |
| 2 | readonly float | normalized `xn` |
| 3 | writeonly float | mixed output |

```cpp
struct HcUpmixPC {
    uint32_t K;             // 256
    uint32_t w_off_bytes;
    uint32_t xn_stride;     // 8192
    uint32_t y_stride;      // 2048
    uint32_t hidden;        // 2048
    uint32_t lo_stride;     // 260 layer, 256 head
    uint32_t pad1;
    uint32_t w_bytes;       // informational, currently unused
};
```

Decode dispatch `(hidden/16, 1, 1)` = `(128,1,1)`. It computes the up dot product, applies sigmoid,
multiplies by the corresponding normalized residual stream, reduces the four streams in fixed order,
and writes only the final 2048 mixed values. It replaces the old up matvec, `q4_hc_lo` dependency,
and `q4_hc_coll` in decode.

### `hc_down_batch_split_q8p.comp` — tiled split-K down matvec for prefill

Bindings:

| binding | type | contents |
| --- | --- | --- |
| 0 | readonly uint | packed down weight bytes |
| 1 | readonly float | normalized `xn` |
| 2 | writeonly float | partials |

```cpp
struct HcDownBatchSplitPC {
    uint32_t M;             // 260
    uint32_t K;             // 8192
    uint32_t B;
    uint32_t x_stride;      // 8192
    uint32_t w_off_bytes;
    uint32_t split;         // recommended 16
    uint32_t chunk_blocks;  // ceil((K/32)/split) = 16 for split 16
    uint32_t pad;
};
```

Dispatch `(ceil(M/64), ceil(B/32), split)`. Partials use the same
`(bt*split+sp)*M+row` layout as decode. Follow with `hc_down_reduce.comp` exactly as above, but with
`y_stride` equal to the batched `lo` token stride (normally `M`).

Recommended split: 16. Split 32 was slightly faster at `B=64` (0.137 ms vs 0.150 ms) but slightly
slower at larger batches; split 16 is the balanced default.

### `hc_down_batch_q8p.comp` — tiled packed Q8_0 GEMM used for batched up projection

Despite the name, this is a generic tiled Q8_0 GEMM with optional scale/SiLU. For the up projection
it is run with scaling disabled and `lo_n=0`.

Bindings:

| binding | type | contents |
| --- | --- | --- |
| 0 | readonly uint | packed weight bytes |
| 1 | readonly float | activation input |
| 2 | writeonly float | output |

```cpp
struct HcBatchGemmPC {
    uint32_t M;
    uint32_t K;
    uint32_t B;
    uint32_t y_stride;
    uint32_t x_stride;
    uint32_t w_off_bytes;
    float scale;
    uint32_t lo_n;
};
```

For the batched HC up projection use:

```cpp
{8192, 256, B, 8192, /*lo stride*/ 260, 0, 1.0f, 0}
```

and the same packed/permuted up weight image as decode. Dispatch `(ceil(M/64), ceil(B/32), 1)` =
`(128, ceil(B/32), 1)`. Its output is the raw gate in compact row order: row `i*4+s`.

This kernel can also compute the down projection non-split, but for the down shapes the split kernel
above is faster at all measured batch sizes.

### `hc_collect.comp` — batched sigmoid collect

Bindings:

| binding | type | contents |
| --- | --- | --- |
| 0 | readonly float | normalized `xn` |
| 1 | readonly float | raw gate output |
| 2 | writeonly float | mixed output |

```cpp
struct HcCollectPC {
    uint32_t xn_stride;    // 8192
    uint32_t gate_stride;  // 8192
    uint32_t y_stride;     // 2048
    uint32_t compact_rows; // 1 when gate rows are i*4+s
};
```

Dispatch `(8,B,1)`. With `compact_rows=1` it reads gate row `i*4+s`; `xn` remains stream-major row
`s*2048+i`.

### `hc_combine.comp` — residual injection

Bindings:

| binding | type | contents |
| --- | --- | --- |
| 0 | read/write float | residual `R` |
| 1 | readonly float | block output |
| 2 | readonly float | full `lo` vector containing injection rows |

```cpp
struct HcCombinePC {
    uint32_t inj_off;      // 256
    uint32_t r_stride;     // 8192
    uint32_t b_stride;     // 2048
    uint32_t inj_stride;   // 260 layer
};
```

Dispatch `(8,B,1)`. Decode is `B=1`. This is the batched/generalized replacement for
`q4_hc_comb.comp`.

## Exact decode replacement in `forward_token_q4`

The current `hc_mix` lambda dispatches:

```cpp
q4_hc_norm              (x=4)
Q8 matvec down          (M=260/256, K=8192)
q4_hc_lo                (x=1)
Q8 matvec up            (M=8192, K=256)
q4_hc_coll              (x=8)
```

Replace it with:

```cpp
// 1. normalize (may keep q4_hc_norm, or use hc_norm with r_stride=8192)
HcNormPC npc{hc_norm_weight_offset, cfg.rms_eps, 8192u, 0u};
dispatch(hc_norm, ds_hc_norm, npc, x=4, y=1, z=1);
barrier();

// 2. split down projection into scratch partials
HcDownSplitPC dsp{m_lo, 8192u, 0u, 8192u, 4u, 64u, 0u, packed_down_bytes};
dispatch(hc_down_split_q8p, ds_hc_down_this_matrix, dsp,
         x=(m_lo*4u+3u)/4u, y=1, z=1);
barrier();

// 3. reduce, apply 0.25 scale, SiLU rows 0..255
HcDownReducePC drp{m_lo, 4u, std::min(256u,m_lo), 0.25f, m_lo, 0u,0u,0u};
dispatch(hc_down_reduce, ds_hc_reduce, drp, x=(m_lo+255u)/256u, y=1, z=1);
barrier();

// 4. fused up projection + sigmoid + stream collect
HcUpmixPC up{256u, 0u, 8192u, 2048u, 2048u, m_lo, 0u, packed_up_bytes};
dispatch(hc_upmix_q8p, ds_hc_up_this_matrix, up, x=128, y=1, z=1);
barrier();
```

`buf_hnorm` then contains the same mixed 2048 values as after the current `q4_hc_coll` dispatch.

`hc_combine` replaces `q4_hc_comb` with:

```cpp
HcCombinePC cpc{256u, 8192u, 2048u, 260u};
dispatch(hc_combine, ds_q4_comb, cpc, x=8, y=1, z=1);
```

For the output-head call (`m_lo=256`), use the same replacement. Its tensor has no useful injection
rows in the current graph, but the kernel is shape-generic.

Suggested descriptor reuse:

- Down partial scratch can reuse `buf_q4_gate` in decode; the fused upmix no longer writes the raw gate there.
  Required decode size is only `4*260` floats for split 4.
- `ds_hc_reduce` is `alloc_ds3(partial_buf,0,partial_buf,0,buf_q4_lo,0)`; binding 1 is unused.
- Upmix descriptors are `alloc_ds4(packed_up_buf,0,buf_q4_lo,0,buf_q4_xn,0,buf_hnorm,0)`.

## Batched prefill sequence

For each batch of `B` tokens, with contiguous token-major buffers:

```cpp
// xn[bt*8192 + r], lo[bt*260 + row], mixed[bt*2048 + i]

// norm
dispatch(hc_norm, ..., HcNormPC{w_off,eps,8192,0}, x=4, y=B);

// down, split 16
HcDownBatchSplitPC dbs{260,8192,B,8192,0,16,16,0};
dispatch(hc_down_batch_split_q8p, ..., x=ceil(260/64), y=ceil(B/32), z=16);
barrier();
HcDownReducePC dr{260,16,256,0.25f,260,0,0,0};
dispatch(hc_down_reduce, ..., x=ceil(260/256), y=B);
barrier();

// up: raw compact-order gate into scratch
HcBatchGemmPC up{8192,256,B,8192,260,0,1.0f,0};
dispatch(hc_down_batch_q8p, ..., x=128, y=ceil(B/32), z=1);
barrier();

// sigmoid + stream collect
HcCollectPC cp{8192,8192,2048,1};
dispatch(hc_collect, ..., x=8, y=B);
```

Scratch requirements at `B=PREFILL_B=1024`, split 16:

- down partials: `B*16*260*4` bytes = about 17.0 MB
- raw up gate: `B*8192*4` bytes = 32.0 MB

`buf_q4_gate` can be the raw-gate scratch if sized for prefill; otherwise allocate a separate scratch.

## Harness

Build/run from the repository root in WSL:

```bash
tools/vktools/zig/zig c++ -target x86_64-windows-gnu -std=c++20 -O3 -mavx2 -mfma -mf16c \
  -Isrc -Itools/vktools/include src/vk_hc_test.cpp -o build_dev/vk_hc_test.exe
./build_dev/vk_hc_test.exe build_dev
```

The harness loads real Q8_0 HC tensors from the default Qwen4 GGUF path (or argv[2]), validates CPU
vs GPU output, compares the new decode chain against the existing shader sequence, validates batch
size 64, and times decode plus `B=64/256/1024`.

If the `.spv` files are missing, run `BUILD_DIR=build_dev scripts/build.sh` first (it compiles every
shader, including `hc_*.comp`).

Numerical results in the current run:

```text
decode xn                   cos=1.0000000 maxrel=2.34e-07 maxabs=9.54e-07
decode lo                   cos=1.0000000 maxrel=3.30e-05 maxabs=1.26e-05
decode mixed                cos=1.0000000 maxrel=1.34e-04 maxabs=5.96e-06
decode head mixed            cos=1.0000000 maxrel=2.44e-04 maxabs=4.41e-06
decode new-vs-current mixed cos=1.0000000 maxrel=4.78e-05 maxabs=9.54e-07
combine B4                  cos=1.0000000 maxrel=4.53e-05 maxabs=5.96e-08
batch64 lo                  cos=1.0000000 maxrel=2.15e-04 maxabs=2.57e-05
batch64 mixed               cos=1.0000000 maxrel=3.97e-04 maxabs=1.24e-05
HC test PASS
```

The maximum relative error is well inside the 1e-3 contract. Small differences come from the fixed
split reduction order and fused collect order.

## Measured timings

RX 6600, wall time per batched Vulkan submission, final harness run. Values have roughly 5-10%
run-to-run noise. `down` is `K=8192,M=260`; `up` is `K=256,M=8192` plus any collect work needed by
that implementation.

### Decode, milliseconds per mix

| operation | current sequence/kernel | new kernel |
| --- | ---: | ---: |
| down 8192x260 | 0.0547 | 0.0138 (`hc_down_split_q8p` + reduce) |
| up 256x8192 + collect | 0.0174 matvec, plus old collect in the full chain | 0.0128 fused |
| full mix chain | 0.0791 | 0.0320 |

The full-chain speedup is 2.47x (2.5-2.65x across repeated runs). The measured saving is 0.0471 ms per layer mix.
There are 80 layer mixes per token (40 attention + 40 FFN), so the projected decode saving is
about **3.77 ms/token**, excluding the single output-head mix.
This projection is based on the standalone chain measurement; it is not a claim that all of the 11.4 ms/token Q8_0 line in the
engine profile is HC work.

### Batch, milliseconds per kernel/chain segment

`split_packed` is `hc_down_batch_split_q8p` + `hc_down_reduce` at split 16.
`tile+collect_packed` is `hc_down_batch_q8p` + `hc_collect` for the up projection.

| B | down existing `gemm_q8_0` | down int8 reference | down new fp32 | up old fp32 GEMM+collect | up int8 reference | up new fp32 tile+collect |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.501 | 0.375 | 0.147 | 0.158 | 0.077 | 0.118 |
| 256 | 1.051 | 0.385 | 0.471 | 0.574 | 0.252 | 0.393 |
| 1024 | 3.992 | 0.904 | 1.998 | 2.776 | 0.958 | 1.841 |

The int8 activation GEMM is shown only as a reference point: it is faster but changes the input
quantization and does not meet the fp32-activation numerics contract. The new fp32 down path is
2.0-3.5x faster than the existing fp32 `gemm_q8_0`; the new fp32 up path is 1.34-1.51x faster than
the existing fp32 GEMM plus collect chain.

## Integration notes and limits

- Weight repacking is a one-time load-time transform. It does not change byte size or dequant math.
- Keep the original GGUF layout available only if other consumers need it; these kernels require the packed image.
- `split` is a runtime push constant, but changing it changes reduction order slightly. The validation contract
  tolerates this; use split 4 for decode and split 16 for batch for reproducibility.
- The RX 6600 usually executes these with wave32 or wave64. The kernels use clustered subgroup reductions of
  size 8 or 32 and do not require forcing a subgroup size.
- `hc_upmix_q8p` requires `hidden=2048` and `K` divisible by 64. The tiled batch kernels also require `K` divisible
  by 64; `M` and `B` are bounds-checked. (`K % 64 == 0` keeps the packed scale region 4-byte aligned.)
- Pipeline registration is part of integration: `hc_upmix_q8p.comp` uses the fused 4-binding layout; the other
  seven kernels use the ordinary 3-binding layout. Register them before use (for example in the backend's optional
  pipeline list) and repack/permutation-transform the HC weights at model load time as described above.
- `hc_norm` and `hc_combine` are bandwidth-trivial but still cost a dispatch. A possible later optimization is
  to carry inverse-RMS values forward from the preceding combine and normalize inside the matrix kernels; that
  was not needed for the measured decode chain speedup.
