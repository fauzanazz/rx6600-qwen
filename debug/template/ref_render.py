#!/usr/bin/env python3
import json
import re
import sys

import jinja2


def make_env():
    env = jinja2.Environment()

    def tojson_llama(value, indent=None):
        return json.dumps(value, ensure_ascii=False)

    def raise_exception(message):
        raise Exception(str(message))

    env.filters["tojson"] = tojson_llama
    env.globals["raise_exception"] = raise_exception
    return env


def load_template_source(path):
    src = open(path, encoding="utf-8").read()
    src = re.sub(r"\{%-?\s*generation\s*-?%\}", "", src)
    src = re.sub(r"\{%-?\s*endgeneration\s*-?%\}", "", src)
    return src
def resolve_thinking(req):
    enable_thinking = req.get("enable_thinking", None)
    have_enable = "enable_thinking" in req
    reasoning_effort = None
    have_effort = False
    effort_from_toplevel = False
    preserve_thinking = req.get("preserve_thinking", None)
    have_preserve = "preserve_thinking" in req

    kwargs = req.get("chat_template_kwargs") or {}
    if "enable_thinking" in kwargs:
        enable_thinking = kwargs["enable_thinking"]
        have_enable = True
    if "reasoning_effort" in kwargs:
        reasoning_effort = kwargs["reasoning_effort"]
        have_effort = True
    if "preserve_thinking" in kwargs:
        preserve_thinking = kwargs["preserve_thinking"]
        have_preserve = True

    if "reasoning_effort" in req:
        reasoning_effort = req["reasoning_effort"]
        have_effort = True
        effort_from_toplevel = True

    if effort_from_toplevel and isinstance(reasoning_effort, str) and reasoning_effort in ("off", "none"):
        if not have_enable:
            enable_thinking = False
            have_enable = True
        if reasoning_effort == "none":
            have_effort = False

    if not have_enable:
        enable_thinking = True

    return enable_thinking, reasoning_effort if have_effort else None, preserve_thinking if have_preserve else None


def render(template_path, req):
    env = make_env()
    src = load_template_source(template_path)
    tpl = env.from_string(src)

    enable_thinking, reasoning_effort, preserve_thinking = resolve_thinking(req)

    ctx = {
        "messages": req.get("messages", []),
        "add_generation_prompt": req.get("add_generation_prompt", True),
        "enable_thinking": enable_thinking,
    }
    if req.get("tools"):
        ctx["tools"] = req["tools"]
    if reasoning_effort is not None:
        ctx["reasoning_effort"] = reasoning_effort
    if preserve_thinking is not None:
        ctx["preserve_thinking"] = preserve_thinking
    for key, value in (req.get("chat_template_kwargs") or {}).items():
        if key not in ("enable_thinking", "reasoning_effort", "preserve_thinking"):
            ctx[key] = value
    return tpl.render(**ctx)


def normalize_messages(req):
    out = json.loads(json.dumps(req))
    for msg in out.get("messages", []):
        for call in msg.get("tool_calls") or []:
            fn = call.get("function")
            if fn is None:
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    fn["arguments"] = json.loads(args)
                except Exception:
                    pass
    return out


def main():
    template_path, request_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    req = json.load(open(request_path, encoding="utf-8"))
    req = normalize_messages(req)
    try:
        text = render(template_path, req)
    except Exception as exc:
        open(out_path + ".error", "w", encoding="utf-8").write(str(exc))
        print("ERROR:", exc)
        sys.exit(3)
    if out_path != "-":
        open(out_path, "w", encoding="utf-8").write(text)
    else:
        sys.stdout.write(text)
    print("ok", len(text.encode("utf-8")), "bytes")


if __name__ == "__main__":
    main()
