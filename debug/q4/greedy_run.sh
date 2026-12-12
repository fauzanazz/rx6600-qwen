#!/bin/bash
# Greedy comparison harness: llama.cpp server vs qwen35vk, same prompt, temp 0.
# Usage: greedy_run.sh [build_dir]
set -e
cd /home/mfauz/github/rx6600-qwen
BUILD="${1:-build_dev}"
PROMPT_FILE=toktest_tmp/bench_prime.txt

# 1. llama.cpp server greedy
python3 - "$PROMPT_FILE" <<'EOF'
import json, sys
prompt = open(sys.argv[1]).read()
body = {
    "prompt": prompt,
    "temperature": 0.0,
    "n_predict": 128,
    "cache_prompt": False,
    "stream": False,
}
open('toktest_tmp/greedy_req.json', 'w').write(json.dumps(body))
EOF

echo "[greedy] starting llama-server..."
cd baseline/b13141
./llama-server.exe -m C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
    -ngl 99 -fa on -c 32768 -t 6 --port 8912 \
    -ot "$(cat ../../toktest_tmp/q4_ot.txt)" > ../../toktest_tmp/llama_server.log 2>&1 &
SRV=$!
cd ../..
for i in $(seq 1 120); do
    sleep 5
    if curl -s http://127.0.0.1:8912/health 2>/dev/null | grep -q ok; then break; fi
done
echo "[greedy] server up, requesting completion..."
curl -s -X POST http://127.0.0.1:8912/completion -H 'Content-Type: application/json' \
    -d @toktest_tmp/greedy_req.json > toktest_tmp/greedy_llama.json
kill $SRV 2>/dev/null || true
python3 -c "
import json
d = json.load(open('toktest_tmp/greedy_llama.json'))
open('toktest_tmp/greedy_llama.txt','w').write(d.get('content',''))
print('[greedy] llama content bytes:', len(d.get('content','')))
"
echo "[greedy] llama done"
