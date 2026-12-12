#!/usr/bin/env python3
import sys, struct, os
import numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        ne = struct.unpack('<4q', f.read(32))
        data = np.fromfile(f, dtype=np.float32).copy()
    return list(ne), data

def load_bin_i32(path):
    with open(path, 'rb') as f:
        ne = struct.unpack('<4q', f.read(32))
        data = np.fromfile(f, dtype=np.int32).copy()
    return list(ne), data

def cosstat(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def main():
    ref_dir = sys.argv[1] if len(sys.argv) > 1 else 'toktest_tmp/q4ref/long'
    our_dir = sys.argv[2] if len(sys.argv) > 2 else 'toktest_tmp/q4dump_long'
    ntok = 4537

    print('== indexer selection (per token: set overlap of 512 pools, score cos over visible rows) ==')
    for l in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]:
        rp = os.path.join(ref_dir, f'indexer_top_k-{l}.0.bin')
        op = os.path.join(our_dir, f'indexer_top_k-{l}.0.bin')
        if not (os.path.exists(rp) and os.path.exists(op)):
            print(f'L{l}: missing'); continue
        rne, rd = load_bin_i32(rp)
        one, od = load_bin(op)
        od32 = od.view(np.int32)
        T = min(rne[1], one[1])
        ovs = []
        for t in range(T):
            pos = ntok - 4 + t
            nvis = (pos + 1) // 4
            rfv = rd[t*512:(t+1)*512].astype(np.uint32).view(np.float32)
            rset = set(int(x) for x in rfv if 0 <= x < nvis)
            oset = set(int(x) for x in od32[t*512:(t+1)*512] if 0 <= x < nvis)
            want = min(512, nvis)
            ovs.append(len(rset & oset) / max(1, want))
        sne, sd = load_bin(os.path.join(ref_dir, f'indexer_score-{l}.0.bin'))
        sone, sod = load_bin(os.path.join(our_dir, f'indexer_score-{l}.0.bin'))
        scos = []
        for t in range(min(T, sne[1], sone[1])):
            pos = ntok - 4 + t
            nvis = (pos + 1) // 4
            r = sd[t*sne[0]:t*sne[0]+nvis]
            o = sod[t*sone[0]:t*sone[0]+nvis]
            scos.append(cosstat(o, r))
        print(f'L{l}: topk overlap={" ".join(f"{x:.3f}" for x in ovs)} score cos={" ".join(f"{x:.5f}" for x in scos)}')

    print('== indexer raw keys / queries (cos per token) ==')
    for l in [3, 11]:
        for base in ['indexer_k_raw', 'indexer_q']:
            rp = os.path.join(ref_dir, f'{base}-{l}.0.bin')
            op = os.path.join(our_dir, f'{base}-{l}.0.bin')
            if not (os.path.exists(rp) and os.path.exists(op)): continue
            rne, rd = load_bin(rp)
            one, od = load_bin(op)
            n = min(rd.size, od.size)
            print(f'{base}-{l}: cos={cosstat(od[:n], rd[:n]):.6f} maxabs={np.abs(od[:n]-rd[:n]).max():.3e}')

    print('== pooled cache indexer_k (valid pools) ==')
    for l in [3, 11, 39]:
        rp = os.path.join(ref_dir, f'indexer_k-{l}.0.bin')
        op = os.path.join(our_dir, f'indexer_k-{l}.0.bin')
        if not (os.path.exists(rp) and os.path.exists(op)): continue
        rne, rd = load_bin(rp)
        one, od = load_bin(op)
        npool = ntok // 4
        worst = 2.0
        for p in range(npool):
            r = rd[p*128:(p+1)*128]; o = od[p*128:(p+1)*128]
            if np.abs(r).max() == 0: continue
            worst = min(worst, cosstat(o, r))
        print(f'indexer_k-{l}: worst pool cos={worst:.6f} over {npool} pools')

    print('== attention / graph nodes ==')
    for l in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]:
        rp = os.path.join(ref_dir, f'attn_output-{l}.0.bin')
        op = os.path.join(our_dir, f'attn_output-{l}.0.bin')
        if not (os.path.exists(rp) and os.path.exists(op)): continue
        rne, rd = load_bin(rp)
        one, od = load_bin(op)
        dim = rne[0]
        T = min(rne[1], one[1])
        cs = []
        for t in range(T):
            cs.append(cosstat(od[t*dim:(t+1)*dim], rd[t*dim:(t+1)*dim]))
        print(f'attn_output-{l}: cos={" ".join(f"{x:.5f}" for x in cs)}')

    rp = os.path.join(ref_dir, 'logits_last.bin')
    op = os.path.join(our_dir, 'result_output.0.bin')
    if os.path.exists(rp) and os.path.exists(op):
        ref = np.fromfile(rp, dtype=np.float32)
        one, od = load_bin(op)
        T = one[1]
        ours_last = od[(T-1)*one[0]:T*one[0]]
        n = min(ref.size, ours_last.size)
        cos = cosstat(ours_last[:n], ref[:n])
        rt = int(np.argmax(ref[:n])); ot = int(np.argmax(ours_last[:n]))
        rtop = set(np.argsort(ref[:n])[-20:]); otop = set(np.argsort(ours_last[:n])[-20:])
        print(f'logits_last: cos={cos:.7f} top1 ref={rt} ours={ot} {"EQUAL" if rt == ot else "DIFFER"} top20 overlap={len(rtop & otop)}/20')
        for i in np.argsort(ref[:n])[-5:][::-1]:
            print(f'  ref top: tok {i} ref={ref[i]:.3f} ours={ours_last[i]:.3f}')

if __name__ == '__main__':
    main()
