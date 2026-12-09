import json, sys, urllib.request
req = json.load(open("/home/mfauz/github/rx6600-qwen/debug/pi_req.json"))
for msg in sys.argv[2:]:
    r = dict(req); r["messages"] = [req["messages"][0], {"role": "user", "content": msg}]
    r.update(stream=False, temperature=0.0, max_tokens=250)
    out = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", data=json.dumps(r).encode(), headers={"Content-Type": "application/json"}), timeout=900).read())
    m = out["choices"][0]["message"]
    print(f"--- [{sys.argv[1]}] {msg!r}\n" + (m.get("reasoning_content") or "")[:400] + "\n>> " + str(m.get("content"))[:500] + " | tools=" + str(m.get("tool_calls"))[:200], flush=True)
