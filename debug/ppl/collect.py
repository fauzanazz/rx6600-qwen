#!/usr/bin/env python3
import re, sys, os, glob

d = os.path.dirname(os.path.abspath(__file__))

def scan(log):
    txt = open(log, errors='replace').read()
    out = {}
    m = re.search(r'\[KLD-RESULT\] ctx=(\d+) chunks=(\d+) scored=(\d+) ppl=([\d.]+) ppl_base=([\d.]+) mean_kld=([\d.]+) same_top=([\d.]+)% wall=([\d.]+)s', txt)
    if m:
        out['ppl'] = float(m.group(4)); out['ppl_base'] = float(m.group(5))
        out['kld'] = float(m.group(6)); out['same_top'] = float(m.group(7)); out['wall'] = float(m.group(8))
    m = re.search(r'\[PPL-RESULT\] ctx=(\d+) chunks=(\d+) scored=(\d+) ppl=([\d.]+) \+/- ([\d.]+) wall=([\d.]+)s', txt)
    if m:
        out['ppl'] = float(m.group(4)); out['wall'] = float(m.group(6))
    mm = re.search(r'Mean PPL\(Q\)\s*:\s*([\d.]+)', txt)
    mb = re.search(r'Mean PPL\(base\)\s*:\s*([\d.]+)', txt)
    mk = re.search(r'Mean    KLD:\s*([\d.]+)', txt)
    st = re.search(r'Same top p:\s*([\d.]+)', txt)
    if mk and 'kld' not in out:
        out['ppl'] = float(mm.group(1)); out['ppl_base'] = float(mb.group(1))
        out['kld'] = float(mk.group(1)); out['same_top'] = float(st.group(1))
    fe = re.search(r'Final estimate: PPL = ([\d.]+)', txt)
    if fe and 'ppl' not in out:
        out['ppl'] = float(fe.group(1))
    pp = re.findall(r'seconds per pass', txt)
    if 'wall' not in out and pp:
        out['wall'] = -1.0
    return out

rows = []
for log in sorted(glob.glob(os.path.join(d, '*.log'))):
    r = scan(log)
    if r:
        rows.append((os.path.basename(log), r))

print(f"{'log':34s} {'ppl':>8s} {'ppl_base':>8s} {'mean_kld':>9s} {'same_top':>8s} {'wall':>7s}")
for name, r in rows:
    print(f"{name:34s} {r.get('ppl',0):8.4f} {r.get('ppl_base',0):8.4f} {r.get('kld',0):9.5f} {r.get('same_top',0):8.3f} {r.get('wall',0):7.1f}")
