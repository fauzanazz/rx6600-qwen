
import json, urllib.request, random, string, glob, sys, shutil, os
E="/mnt/c/Users/mfauz/qwen35-vk-engine"; tag=sys.argv[1]
src="".join(open(f,encoding="utf-8").read() for f in sorted(glob.glob(E+"/src/*.hpp")))
for n_chars in [3000, 14000, 26000, 31000, 52000]:
    rnd=random.Random(n_chars); salt="".join(rnd.choice(string.ascii_letters) for _ in range(32))
    body=json.dumps({"model":"q","messages":[{"role":"user","content":salt+"\n"+src[:n_chars]+"\nSummarize this code in one sentence."}],"max_tokens":1,"temperature":0.0,"stream":False}).encode()
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions",data=body,headers={"Content-Type":"application/json"}),timeout=3000).read()
    shutil.copy(E+"/toktest_tmp/lg.bin", f"{E}/toktest_tmp/lg_{tag}_{n_chars}.bin"); print(tag, n_chars, "done", flush=True)
