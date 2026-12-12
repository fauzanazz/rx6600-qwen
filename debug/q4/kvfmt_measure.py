#!/usr/bin/env python3
import sys
import struct
import numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        ne = struct.unpack('<4q', f.read(32))
        data = np.fromfile(f, dtype=np.float32).copy()
    return list(ne), data

def hadamard_matrix(n):
    h = np.zeros((n, n), dtype=np.float64)
    h[0, 0] = 1.0 / np.sqrt(n)
    s = 1
    while s < n:
        h[s:2*s, :s] = h[:s, :s]
        h[:s, s:2*s] = h[:s, :s]
        h[s:2*s, s:2*s] = -h[:s, :s]
        s *= 2
    return h

def quant_q4_64(x):
    out = np.zeros_like(x)
    for g in range(8):
        blk = x[g * 32:(g + 1) * 32]
        am = np.max(np.abs(blk))
        sc32 = np.float32(am / 7.0)
        sc16 = np.float32(np.float16(sc32))
        if sc32 > 0:
            q = np.clip(np.round(blk / sc32).astype(np.int32) + 8, 0, 15)
            out[g * 32:(g + 1) * 32] = (q - 8) * sc16
        else:
            out[g * 32:(g + 1) * 32] = 0.0
    return out

def quant_q8_64(x):
    out = np.zeros_like(x)
    for g in range(8):
        blk = x[g * 32:(g + 1) * 32]
        am = np.max(np.abs(blk))
        sc = np.float32(am / 127.0)
        sc16 = np.float32(np.float16(sc))
        if sc16 > 0:
            q = np.clip(np.round(blk / sc16).astype(np.int32), -127, 127)
            out[g * 32:(g + 1) * 32] = q * sc16
        else:
            out[g * 32:(g + 1) * 32] = 0.0
    return out

def quant_f16(x):
    return x.astype(np.float16).astype(np.float32)

def attn_out(q, k, v, pos):
    n_h = q.shape[1]
    out = np.zeros((256, n_h), dtype=np.float64)
    scale = 0.0625
    for h in range(n_h):
        kvh = h // 8
        qh = q[:, h, pos].astype(np.float64)
        scores = np.zeros(pos + 1)
        for t in range(pos + 1):
            scores[t] = np.dot(qh, k[:, kvh, t].astype(np.float64)) * scale
        mx = np.max(scores)
        p = np.exp(scores - mx)
        l = np.sum(p)
        acc = np.zeros(256)
        for t in range(pos + 1):
            acc += p[t] * v[:, kvh, t].astype(np.float64)
        out[:, h] = acc / l
    return out.reshape(-1, order='F')

def cos_sim(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a, b) / (np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-12))

def main():
    ref = sys.argv[1] if len(sys.argv) > 1 else 'toktest_tmp/q4ref/short'
    layer = sys.argv[2] if len(sys.argv) > 2 else '3'
    _, qd = load_bin(f'{ref}/Qcur-{layer}.0.bin')
    _, kd = load_bin(f'{ref}/Kcur-{layer}.1.bin')
    _, vd = load_bin(f'{ref}/Vcur-{layer}.1.bin')
    pne, pd = load_bin(f'{ref}/attn_pregate-{layer}.0.bin')
    T = pne[1]
    n_heads = 16
    q = qd.reshape(256, n_heads, T, order='F').astype(np.float64)
    k = kd.reshape(256, 2, T, order='F').astype(np.float64)
    v = vd.reshape(256, 2, T, order='F').astype(np.float64)

    h256 = hadamard_matrix(256)
    h64 = hadamard_matrix(64)

    def rot_k(x):
        return h256 @ x

    def rot_v(x):
        y = np.zeros_like(x)
        for c in range(4):
            y[c * 64:(c + 1) * 64] = h64 @ x[c * 64:(c + 1) * 64]
        return y

    pos = T - 1
    exact = attn_out(q, k, v, pos)
    golden = pd.reshape(4096, T, order='F')[:, pos]
    print(f'harness validation: exact-attention vs golden attn_pregate cos = {cos_sim(exact, golden):.7f}')

    def run(name, quant, use_had):
        qq = q.copy()
        kk = np.zeros_like(k)
        vv = np.zeros_like(v)
        for t in range(T):
            for kvh in range(2):
                kcol = k[:, kvh, t]
                vcol = v[:, kvh, t]
                if use_had:
                    kcol = rot_k(kcol)
                    vcol = rot_v(vcol)
                kq = quant(kcol.astype(np.float32)).astype(np.float64)
                vq = quant(vcol.astype(np.float32)).astype(np.float64)
                kk[:, kvh, t] = kq
                vv[:, kvh, t] = vq
        if use_had:
            for h in range(n_heads):
                for t in range(T):
                    qq[:, h, t] = rot_k(q[:, h, t])
        out = attn_out(qq, kk, vv, pos)
        if use_had:
            for h in range(n_heads):
                col = out.reshape(256, n_heads, order='F')[:, h].copy()
                out.reshape(256, n_heads, order='F')[:, h] = rot_v(col)
        print(f'{name}: cos vs exact = {cos_sim(out, exact):.7f}  cos vs golden = {cos_sim(out, golden):.7f}  maxabs vs exact = {np.max(np.abs(out - exact)):.3e}')

    run('f16 cache          ', quant_f16, False)
    run('q4 no-hadamard     ', quant_q4_64, False)
    run('q4 +hadamard       ', quant_q4_64, True)
    run('q8 no-hadamard     ', quant_q8_64, False)
    run('q8 +hadamard       ', quant_q8_64, True)

if __name__ == '__main__':
    main()
