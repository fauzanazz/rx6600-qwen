# Qwen4 batch kernels: PLE and GDN

This is the integration contract for the `q4b_*` prefill kernels. They replace the per-token Qwen4 PLE and GDN steps for a contiguous batch of `B` tokens while preserving the decode state formats. The validation harness is `src/vk_q4batch_test.cpp`; it runs the existing decode shaders token by token as the reference.

## Common conventions

- `B <= 1024` in the intended prefill use. The kernels have no fixed smaller limit; dispatch dimensions and scratch sizes scale with `B`.
- Token-major arrays are used throughout. Batch token `bt` has absolute position `pos0 + bt`, but none of these kernels needs `pos0`.
- All descriptor offsets passed to `VkBackend::alloc_ds3` / `alloc_ds4` are byte offsets. Push constants use the C++ layouts shown below.
- Insert a compute barrier after every stage that writes data consumed by the next stage. The in-place normalization and recurrent-state updates require ordering.
- All pipelines use `vk.pipe_layout_fused`. Kernels that do not read or write one of the four bindings still use the same pipeline layout, matching the existing batch GDN shaders.
- `q4b_plekv` expects `K` to be a multiple of 16. The Qwen4 PLE input width is 2048, so this is fixed in production.

## PLE CPU input: n-gram rows and gathered embeddings

The GPU kernels do not hash tokens. For every batch token `bt`, the CPU produces `ple_emb[bt*2048 + d]` exactly as decode does for one token:

```text
c0 = token[pos]
c1 = token[pos - 1] or EOS when missing/after an EOS cutoff
c2 = token[pos - 2] or EOS when missing/after an EOS cutoff
EOS = 248044 for this model

for n in {2, 3}:
    mixed = uint64(c0) * multiplier[0]
    for j in 1 .. n-1:
        mixed ^= uint64(cj) * multiplier[j]
    for g in 0 .. 7:
        h = (n - 2) * 8 + g
        row[h] = mixed % head_vocab_size[h] + head_offset[h]

ple_emb[bt*2048 + h*128 + d] = IQ4_NL row row[h], element d
```

Rows are gathered from `per_layer_token_embd.weight` (`IQ4_NL`, row length 128). For a mid-sequence batch, `token[pos - 1]` and `token[pos - 2]` come from the sequence history that preceded the batch; do not use only the `B` new tokens. The embedding buffer is token-major with stride 2048 floats.

## PLE buffers

### Embedding input

```text
ple_emb[B*2048] float
ple_emb[bt*2048 + d]
```

### Key/value scratch

Allocate at least `(B*10240 + B*8)` floats:

```text
kv[bt*10240 +       0 .. 8191]  = PLE key for token bt
kv[bt*10240 + 8192 .. 10239]   = PLE value for token bt
gate_off = B*10240
kv[gate_off + (bt*4+s)*2 + 0]  = stream gate
kv[gate_off + (bt*4+s)*2 + 1]  = grouped-norm inverse scale
```

The first `B*10240` floats are written by `q4b_plekv`. The gate tail is written by `q4b_ple_gate` and consumed by `q4b_ple_conv`.

### Residual streams

```text
R[B*8192] float
R[bt*8192 + s*2048 + c], s < 4, c < 2048
```

`q4b_ple_conv` updates it in place:

```text
R += gated_value + silu(dilated_conv)
```

### PLE weight side buffer

Same layout as decode, float elements:

```text
w[0     .. 8191]   = ple_norm_key
w[8192  .. 16383]  = ple_norm_query
w[16384 .. 24575]  = ple_norm_conv
w[24576 + channel*4 + k] = ple_conv1d weight, k < 4
```

### PLE convolution state

Exactly the decode layout, `9*8192` floats:

```text
st[r*8192 + channel], r < 9
```

Rows are oldest to newest; row 8 is the most recent normalized convolution input. The state is zero at sequence start and is carried unchanged into and out of a batch.

## `q4b_plekv.comp`

BF16 GEMM computing both PLE projections for all tokens. Rows `0 .. key_rows-1` use the key weight; rows `key_rows .. M-1` use the value weight. Qwen4 uses `M=10240`, `key_rows=8192`, `K=2048`.

Bindings:

| binding | contents |
|---|---|
| 0 | `blk.1.ple_key.weight`, raw BF16 GGUF rows as `uint` data |
| 1 | `blk.1.ple_value.weight`, raw BF16 GGUF rows as `uint` data |
| 2 | `ple_emb`, float |
| 3 | `kv` scratch, float |

Push constants, 32 bytes:

```cpp
struct PleKvPC {
    uint32_t M;          // 10240
    uint32_t K;          // 2048
    uint32_t B;
    uint32_t y_stride;   // 10240
    uint32_t x_stride;   // 2048
    uint32_t add_mode;   // 0 overwrite, nonzero accumulate
    uint32_t key_rows;   // 8192
    uint32_t pad;
};
```

Dispatch:

```text
x = ceil(M / 64) = 160
y = ceil(B / 32)
z = 1
```

## `q4b_ple_gate.comp`

Computes the four per-token stream gates and the grouped RMS inverse scale. It implements the decode key/query RMS norms, scaled dot, signed square-root sigmoid gate, and the norm of `value * gate`.

Bindings:

| binding | contents |
|---|---|
| 0 | `kv` scratch, read/write |
| 1 | `R`, read-only |
| 2 | PLE weight side buffer |
| 3 | unused by the shader; bind valid memory |

Push constants, 20 bytes:

```cpp
struct PleGatePC {
    float eps;
    uint32_t B;
    uint32_t kv_stride;  // 10240
    uint32_t r_stride;   // 8192
    uint32_t gate_off;   // B*10240
};
```

Dispatch:

```text
x = 4
y = B
z = 1
```

## `q4b_ple_conv.comp`

Applies the grouped norm, the causal depthwise convolution with kernel 4 and dilation 3, the residual update, and the final 9-token state update. Each channel is independent; the token loop is sequential inside the thread.

Bindings:

| binding | contents |
|---|---|
| 0 | `kv` scratch, read-only |
| 1 | `R`, read/write |
| 2 | PLE weight side buffer |
| 3 | PLE convolution state, read/write |

Push constants, 16 bytes:

```cpp
struct PleConvPC {
    uint32_t B;
    uint32_t kv_stride;  // 10240
    uint32_t r_stride;   // 8192
    uint32_t gate_off;   // B*10240
};
```

Dispatch:

```text
x = 8192/64 = 128
y = 1
z = 1
```

## PLE sequence

```text
q4b_plekv
barrier
q4b_ple_gate
barrier
q4b_ple_conv
barrier
```

This replaces, for every token in the batch:

```text
matvec_bf16 ple_key
matvec_bf16 ple_value
q4_ple_step
```

The batch path must run before the attention HC mix of layer 1, at the same point as decode's PLE step.

## GDN input and state layouts

### Projection/convolution buffer

The GDN shaders use the existing stride-16384 token layout:

```text
inp[bt*16384 +    0 .. 8191] = convolution output over q/k/v
inp[bt*16384 + 8192 .. 12287] = z rows from attn_qkv_gate
inp[bt*16384 + 12288 .. 12351] = ssm_beta_alpha rows
```

Before convolution, the separate qkv input buffer has the same token stride and contains the raw first 8192 rows. The convolution writes only the first 8192 floats of `inp`; z and beta/alpha must already have been written there.

Qwen4's `ssm_beta_alpha` row order is beta rows `0..31`, then alpha rows `32..63`. `q4b_gdn_prep` reads that order and canonicalizes the entries in place for the shared recurrence kernel: first 32 become decay, second 32 become sigmoid(beta).

### GDN parameter buffer

At `par_off` floats:

```text
par[par_off + 0  .. 31]  = ssm_a
par[par_off + 32 .. 63]  = ssm_dt_bias
par[par_off + 64 .. 191] = ssm_norm
```

### GDN convolution state

Exactly the decode/Qwen3.5 layout, `3*8192` floats per linear layer:

```text
conv_st[st_off + row*8192 + channel], row < 3
```

Rows are the previous three raw convolution inputs, oldest to newest.

### GDN recurrent state

Exactly the decode/Qwen3.5 layout, `32*128*128` floats per linear layer:

```text
ssm_st[st_off + vh*16384 + i*128 + j]
```

`vh < 32` is the value head, `i` and `j` are the 128-dimensional state matrix indices. Key head `kh = vh & 15`.

### GDN output

```text
out[bt*4096 + vh*128 + j]
```

The output has the Qwen4 sigmoid z gate applied and is the input to `ssm_out`.

## Reused `op_conv1d_silu_batch.comp`

The convolution math is unchanged from Qwen3.5, so the existing kernel is reused unmodified.

Bindings:

| binding | contents |
|---|---|
| 0 | convolution weights, float |
| 1 | convolution state |
| 2 | raw qkv input, token stride 16384 |
| 3 | convolution output buffer, token stride 16384 |

Push constants, 24 bytes:

```cpp
struct ConvBPC {
    uint32_t cdim;       // 8192
    uint32_t w_off;
    uint32_t st_off;
    uint32_t B;
    uint32_t in_stride;  // 16384
    uint32_t out_stride; // 16384
};
```

Dispatch:

```text
x = ceil(cdim / 64) = 128
y = 1
z = 1
```

## `q4b_gdn_prep.comp`

Qwen4 variant of `op_gdn_prep_batch`. It normalizes q and k in place, converts Qwen4's swapped beta/alpha rows into the canonical decay/beta layout, and leaves z untouched.

Bindings:

| binding | contents |
|---|---|
| 0 | `inp`, read/write |
| 1 | unused by the shader; bind valid memory |
| 2 | GDN parameter buffer |
| 3 | unused by the shader; bind valid memory |

Push constants, 32 bytes:

```cpp
struct GdnBPC {
    uint32_t st_off;
    uint32_t par_off;
    uint32_t z_off;      // 8192
    uint32_t ab_off;     // 12288
    float rms_eps;
    uint32_t ssm_a_neg_exp;
    uint32_t B;
    uint32_t in_stride;  // 16384
};
```

Dispatch:

```text
x = 16
y = B
z = 1
```

## Reused `op_gdn_step_batch.comp`

After `q4b_gdn_prep` canonicalizes decay and beta, the recurrent state update is identical to Qwen3.5, so the existing kernel is reused unmodified.

Bindings:

| binding | contents |
|---|---|
| 0 | `inp`, read-only |
| 1 | recurrent state, read/write |
| 2 | unused by the shader; bind valid memory |
| 3 | raw output before the z gate, write-only |

Push constants: the same `GdnBPC` as above.

Dispatch:

```text
x = 32
y = 2
z = 1
```

The token loop is inside the kernel. `y=2` covers the two 64-column tiles of the 128-wide state dimension.

## `q4b_gdn_out.comp`

Applies the output grouped RMS norm and Qwen4's sigmoid z gate:

```text
out = norm_w * rms_norm(oh) * sigmoid(z)
```

Bindings:

| binding | contents |
|---|---|
| 0 | `inp`, read-only, for z |
| 1 | unused by the shader; bind valid memory |
| 2 | GDN parameter buffer |
| 3 | output, read/write |

Push constants: the same `GdnBPC` as above.

Dispatch:

```text
x = 32
y = B
z = 1
```

## GDN sequence

For each Qwen4 linear-attention layer:

```text
batch GEMM qkv rows 0..8191 of attn_qkv_gate       -> qkv input buffer
batch GEMM z rows 8192..12287 of attn_qkv_gate     -> inp offset 8192
batch GEMM all 64 rows of ssm_beta_alpha           -> inp offset 12288
barrier
op_conv1d_silu_batch
barrier
q4b_gdn_prep
barrier
op_gdn_step_batch
barrier
q4b_gdn_out
barrier
batch GEMM ssm_out using out as input
```

This replaces, for every token in the batch:

```text
matvec attn_qkv rows
matvec z rows
matvec ssm_beta_alpha rows
op_conv1d_silu
op_gdn_step_q4
```

The differences from the Qwen3.5 batch sequence are only `q4b_gdn_prep` (swapped beta/alpha rows) and `q4b_gdn_out` (sigmoid instead of SiLU z gate). `op_conv1d_silu_batch` and `op_gdn_step_batch` are reused without modification.

## Validation and timing

Validation command from the repository root:

```bash
BUILD_DIR=build_dev scripts/build.sh

tools/vktools/zig/zig c++ -target x86_64-windows-gnu -std=c++20 -O3 -mavx2 -mfma -mf16c \
  -Isrc -Itools/vktools/include src/vk_q4batch_test.cpp -o build_dev/vk_q4batch_test.exe

./build_dev/vk_q4batch_test.exe build_dev
```

The harness uses real PLE BF16 weights, real IQ4_NL gathered embeddings, real GDN norm/convolution parameters, nonzero carried-in convolution and recurrent states, and mid-sequence token history. The reference is the current decode shader sequence executed token by token with one submit per token. `ms` is wall time; `gpu` is the sum of Vulkan timestamped command-buffer time. These are isolated-kernel measurements, not a full layer or model timing.

Final validation result: `Q4 batch test PASS`.

### PLE

| B | kv cos | kv max rel | R cos | R max rel | state cos | state max rel | reference ms/gpu | batch ms/gpu |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0000000 | 1.39e-05 | 1.0000000 | 1.28e-04 | 1.0000000 | 5.13e-05 | 0.85 / 0.37 | 1.25 / 0.93 |
| 7 | 1.0000000 | 1.12e-05 | 1.0000000 | 1.44e-04 | 1.0000000 | 7.51e-05 | 2.89 / 2.17 | 0.91 / 0.80 |
| 64 | 1.0000000 | 1.01e-05 | 1.0000000 | 1.47e-04 | 1.0000000 | 1.03e-04 | 30.04 / 22.57 | 1.87 / 1.76 |
| 256 | 1.0000000 | 1.19e-05 | 1.0000000 | 5.97e-04 | 1.0000000 | 6.85e-05 | 116.93 / 87.14 | 6.16 / 6.01 |
| 1024 | 1.0000000 | 1.72e-05 | 1.0000000 | 3.66e-04 | 1.0000000 | 1.08e-04 | 458.10 / 346.47 | 23.51 / 23.16 |

### GDN

| B | output cos | output max rel | conv state cos | conv state max rel | ssm state cos | ssm state max rel | reference ms/gpu | batch ms/gpu |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0000000 | 4.19e-05 | 1.0000000 | 0.0 | 1.0000000 | 3.34e-05 | 0.13 / 0.04 | 0.11 / 0.03 |
| 7 | 1.0000000 | 6.44e-05 | 1.0000000 | 0.0 | 1.0000000 | 5.29e-05 | 0.94 / 0.24 | 0.17 / 0.04 |
| 64 | 1.0000000 | 1.41e-04 | 1.0000000 | 0.0 | 1.0000000 | 9.27e-05 | 9.34 / 2.18 | 0.26 / 0.16 |
| 256 | 1.0000000 | 1.38e-04 | 1.0000000 | 0.0 | 1.0000000 | 1.30e-04 | 36.77 / 8.43 | 0.74 / 0.62 |
| 1024 | 1.0000000 | 3.77e-04 | 1.0000000 | 0.0 | 1.0000000 | 1.22e-04 | 132.93 / 31.92 | 2.86 / 2.76 |

The convolution-state max rel of exactly zero for the reused batch convolution kernel is the direct reuse proof. The recurrent-state equivalence proves that canonicalized Qwen4 inputs make the unmodified Qwen3.5 `op_gdn_step_batch` compute the Qwen4 recurrence.

## Integration checklist

- Load `q4b_plekv`, `q4b_ple_gate`, `q4b_ple_conv`, `q4b_gdn_prep`, and `q4b_gdn_out` as fused-layout pipelines.
- Size Qwen4 prefill scratch for batch operation; decode's single-token `buf_q4_plekv` is not large enough. PLE needs `(B*10240 + B*8)` floats, `R` needs `B*8192` floats, and the GDN input needs `B*16384` floats.
- Keep the persistent PLE state at exactly `9*8192` floats and the GDN conv/ssm states in their existing decode layouts.
- Preserve the same token-major stride-16384 projection layout used by Qwen3.5 prefill.
- The z rows of the combined `attn_qkv_gate` weight start at row 8192. The second GEMM dispatch must use the corresponding weight-byte offset for the weight type and write to `inp + 8192` floats.
- Qwen4 `ssm_beta_alpha` already has the beta rows first. Do not reorder the weights on the CPU; `q4b_gdn_prep` performs the semantic swap.
