#!/bin/bash
# usage: prof_run.sh  -> profiles an ~8K-token prefill of real source code (cache-clean)
cd /home/mfauz/github/rx6600-qwen
o2ctl services stop qwen35vk-prof >/dev/null 2>&1; /mnt/c/Windows/System32/taskkill.exe /F /IM qwen35vk.exe >/dev/null 2>&1; sleep 1
WSLENV=QWENVK_PROF QWENVK_PROF=1 ./build/qwen35vk.exe --model "${QWEN_GGUF:-C:/Users/mfauz/qwen35-vk-engine/models/Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf}" --shaders build --serve --host 127.0.0.1 --port 8086 --gpu-graph --fast-q4 --top-k 8 --ctx 262144 --vram-limit-mb 6048 --threads 10 --no-self-test > /home/mfauz/github/rx6600-qwen/debug/prof_srv.log 2>&1 &
for i in $(seq 1 60); do curl -s --max-time 1 http://127.0.0.1:8085/v1/models >/dev/null 2>&1 && break; sleep 1; done
python3 - <<'PY'
import json, urllib.request, random, string, glob
src = "".join(open(f).read() for f in sorted(glob.glob("/home/mfauz/github/rx6600-qwen/src/*.hpp")))[:30000]
salt = "".join(random.choice(string.ascii_letters) for _ in range(64))
body = json.dumps({"model":"q","messages":[{"role":"user","content":salt + "\n" + src + "\nSummarize this code."}],"max_tokens":1,"temperature":0.0,"stream":False}).encode()
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", data=body, headers={"Content-Type":"application/json"}), timeout=600).read()
PY
sleep 1; grep -E "PROF\]|REQ" /home/mfauz/github/rx6600-qwen/debug/prof_srv.log | grep -v start | tail -21
/mnt/c/Windows/System32/taskkill.exe /F /IM qwen35vk.exe >/dev/null 2>&1; true
