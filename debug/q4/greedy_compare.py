#!/usr/bin/env python3
"""Compare our greedy output vs llama.cpp server greedy for the same prompt.
Usage: greedy_compare.py <llama_content.txt> <our_tokstream.bin>
Prints first divergence: token index, char index, both contexts.
"""
import sys, struct

def read_tokstream(path):
    out = []
    with open(path, 'rb') as f:
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            tid, plen = struct.unpack('<ii', hdr)
            piece = f.read(plen)
            out.append((tid, piece))
    return out

def main():
    llama_text = open(sys.argv[1], 'rb').read()
    toks = read_tokstream(sys.argv[2])
    our_text = b''.join(p for _, p in toks)
    n = min(len(llama_text), len(our_text))
    cpos = next((i for i in range(n) if llama_text[i] != our_text[i]), n)
    if cpos == n and len(llama_text) == len(our_text):
        print(f"IDENTICAL: {len(toks)} tokens, {len(our_text)} bytes")
        return
    # find which token the char divergence falls in
    acc = 0
    tpos = len(toks)
    for i, (tid, p) in enumerate(toks):
        if acc + len(p) > cpos:
            tpos = i
            break
        acc += len(p)
    print(f"diverges at byte {cpos} (token {tpos} of {len(toks)})")
    print(f"  our   len {len(our_text)}, llama len {len(llama_text)}")
    lo = max(0, cpos - 80)
    print("  llama :", llama_text[lo:cpos + 80])
    print("  ours  :", our_text[lo:cpos + 80])
    if tpos < len(toks):
        print(f"  our token ids around divergence: {[t[0] for t in toks[max(0,tpos-3):tpos+3]]}")

if __name__ == '__main__':
    main()
