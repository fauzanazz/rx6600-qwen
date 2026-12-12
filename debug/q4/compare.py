#!/usr/bin/env python3
import sys, struct, os
import numpy as np

def load_bin(path):
    with open(path, 'rb') as f:
        ne = struct.unpack('<4q', f.read(32))
        data = np.fromfile(f, dtype=np.float32).copy()
    return list(ne), data

def stats(a, b):
    n = min(a.size, b.size)
    a = a[:n].astype(np.float64)
    b = b[:n].astype(np.float64)
    dot = float(np.dot(a, b))
    na = float(np.dot(a, a))
    nb = float(np.dot(b, b))
    cos = dot / (np.sqrt(na * nb) + 1e-12)
    denom = np.maximum(np.abs(b), 1e-6)
    mre = float(np.max(np.abs(a - b) / denom))
    mae = float(np.max(np.abs(a - b)))
    return cos, mre, mae

def main():
    ref_dir = sys.argv[1] if len(sys.argv) > 1 else 'toktest_tmp/q4ref/short'
    our_dir = sys.argv[2] if len(sys.argv) > 2 else 'toktest_tmp/q4dump'
    only_layer = int(sys.argv[3]) if len(sys.argv) > 3 else -1

    def nodefile(d, base, occ=0):
        p = os.path.join(d, f"{base}.{occ}.bin")
        return p if os.path.exists(p) else None

    rows = []
    def cmp(tag, layer, order, base, occ=0, transform=None, last_col=False):
        rp = nodefile(ref_dir, base, occ)
        op = nodefile(our_dir, base, occ)
        if rp is None or op is None:
            rows.append((layer, order, tag, None, None, None, 'missing' if op is None else 'no-ref'))
            return
        rne, rd = load_bin(rp)
        one, od = load_bin(op)
        if transform:
            od = transform(od, one)
        if last_col:
            d = rne[0]
            rd = rd[-d:]
            od = od[-d:]
        cos, mre, mae = stats(od, rd)
        rows.append((layer, order, tag, cos, mre, mae, ''))

    first_bad = None
    order = 0
    for layer in range(40):
        if only_layer >= 0 and layer != only_layer:
            continue
        fa = (layer + 1) % 4 == 0
        seq = []
        seq.append((f"hc_norm-{layer}.0", f"hc_norm-{layer}", 0, None))
        seq.append((f"hc_inject-{layer}.0", f"hc_inject-{layer}", 0, None))
        seq.append((f"hc_mixed-{layer}.0", f"hc_mixed-{layer}", 0, None))
        if layer == 1:
            seq.insert(0, ("ple_embd", "ple_embd", 0, None))
            seq.insert(1, ("ple_gate-1", "ple_gate-1", 0, None))
            seq.insert(2, ("ple_gated_value-1", "ple_gated_value-1", 0, None))
            seq.insert(3, ("ple_conv_out-1", "ple_conv_out-1", 0, None))
        if not fa:
            seq.append((f"z-{layer}", f"z-{layer}", 0, None))
            seq.append((f"beta-{layer}", f"beta-{layer}", 0, None))
            seq.append((f"alpha-{layer}", f"alpha-{layer}", 0, None))
            seq.append((f"conv_output_silu-{layer}", f"conv_output_silu-{layer}", 0, None))
            seq.append((f"final_output-{layer}", f"final_output-{layer}", 0, None))
            seq.append((f"linear_attn_out-{layer}", f"linear_attn_out-{layer}", 0, None))
        else:
            seq.append((f"attn_output-{layer}", f"attn_output-{layer}", 0, None))
        seq.append((f"hc_combine-{layer}.0", f"hc_combine-{layer}", 0, None))
        seq.append((f"hc_norm-{layer}.1", f"hc_norm-{layer}", 1, None))
        seq.append((f"hc_mixed-{layer}.1", f"hc_mixed-{layer}", 1, None))
        seq.append((f"ffn_moe_out-{layer}", f"ffn_moe_out-{layer}", 0, None))
        seq.append((f"ffn_shexp_gated-{layer}", f"ffn_shexp_gated-{layer}", 0, None))
        seq.append((f"ffn_out-{layer}", f"ffn_out-{layer}", 0, None))
        seq.append((f"hc_inject-{layer}.1", f"hc_inject-{layer}", 1, None))
        seq.append((f"hc_combine-{layer}.1", f"hc_combine-{layer}", 1, None))
        for tag, base, occ, tr in seq:
            order += 1
            cmp(tag, layer, order, base, occ, tr)

    cmp("hc_init", -1, 0, "hc_init", 0)
    cmp("result_norm", 99, 9998, "result_norm", 0, last_col=True)

    for layer, order, tag, cos, mre, mae, note in rows:
        if cos is None:
            print(f"L{layer:>2} {tag:<28s} {note}")
            continue
        flag = ''
        if cos < 0.999:
            flag = '  <<< BAD'
            if first_bad is None:
                first_bad = (layer, tag, cos, mre)
        print(f"L{layer:>2} {tag:<28s} cos={cos:.7f} maxrel={mre:.3e} maxabs={mae:.3e}{flag}")

    rp = os.path.join(ref_dir, 'logits_last.bin')
    op = os.path.join(our_dir, 'result_output.0.bin')
    if os.path.exists(rp) and os.path.exists(op):
        ref = np.fromfile(rp, dtype=np.float32)
        one, od = load_bin(op)
        T = one[1]
        ours_last = od[(T - 1) * one[0]: T * one[0]]
        n = min(ref.size, ours_last.size)
        cos, mre, mae = stats(ours_last[:n], ref[:n])
        rt = int(np.argmax(ref[:n]))
        ot = int(np.argmax(ours_last[:n]))
        rtop = set(np.argsort(ref[:n])[-20:])
        otop = set(np.argsort(ours_last[:n])[-20:])
        print(f"\nlogits_last: cos={cos:.7f} maxrel={mre:.3e} top1 ref={rt} ours={ot} {'EQUAL' if rt == ot else 'DIFFER'} top20 overlap={len(rtop & otop)}/20")
    if first_bad:
        print(f"\nFIRST BAD NODE: L{first_bad[0]} {first_bad[1]} cos={first_bad[2]:.7f} maxrel={first_bad[3]:.3e}")
    else:
        print("\nall compared nodes cos >= 0.999")

if __name__ == '__main__':
    main()
