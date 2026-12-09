import json, struct, urllib.request
def post(path, body):
    return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085" + path, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}), timeout=120).read())
detok = lambda ids: post("/detokenize", {"tokens": ids})["content"]
d = "/mnt/c/Users/mfauz/qwen35-vk-engine/toktest_tmp/"
for k in json.load(open("/home/mfauz/github/rx6600-qwen/debug/toktest/cases.json")):
    s = open(d + k + ".txt", encoding="utf-8", newline="").read()
    b = open(d + k + ".bin", "rb").read(); ours = list(struct.unpack(f"<{len(b)//4}i", b))
    ref = post("/tokenize", {"content": s})["tokens"]
    if ours == ref: print(f"{k:10s} MATCH {len(ours)} tokens"); continue
    i = next((i for i in range(min(len(ours), len(ref))) if ours[i] != ref[i]), min(len(ours), len(ref)))
    print(f"{k:10s} DIFF ours={len(ours)} ref={len(ref)} first@{i}: ctx={detok(ref[max(0,i-3):i])!r} ours={[detok([t]) for t in ours[i:i+5]]} ref={[detok([t]) for t in ref[i:i+5]]}")
