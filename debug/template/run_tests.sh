#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
ROOT=../..
ZIG=$ROOT/tools/vktools/zig/zig
Q4='C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'
Q4WSL=/mnt/c/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
Q35='C:/Users/mfauz/qwen35-vk-engine/models/Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf'

"$ZIG" c++ -target x86_64-windows-gnu -std=c++20 -O2 -mavx2 -mfma -mf16c \
  -DQ35_CHAT_TEMPLATE_ONLY -I$ROOT/src -I$ROOT/tools/vktools/include \
  render.cpp -lws2_32 -o render.exe || exit 1

mkdir -p out out35 ref_out
fail=0

for f in cases/*.json; do
    n=$(basename "$f" .json)
    rm -f "ref_out/$n.q4.txt" "ref_out/$n.q4.txt.error"
    uv run -q --no-project --with jinja2 python ref_render.py qwen4.jinja "$f" "ref_out/$n.q4.txt" >/dev/null 2>&1
    rm -f "out/$n.txt" "out/$n.bin" "out/$n.error"
    ./render.exe "$Q4" "$f" "out/$n" >/dev/null 2>&1
    if [ -f "ref_out/$n.q4.txt" ]; then
        if cmp -s "out/$n.txt" "ref_out/$n.q4.txt"; then echo "q4-pass $n"; else echo "q4-FAIL $n"; fail=1; fi
    elif [ -f "ref_out/$n.q4.txt.error" ]; then
        if cmp -s "out/$n.error" "ref_out/$n.q4.txt.error"; then echo "q4-errpass $n"; else echo "q4-ERRFAIL $n"; fail=1; fi
    else
        echo "q4-NOREF $n"
        fail=1
    fi
done

for f in cases/*.json; do
    n=$(basename "$f" .json)
    ./render.exe "$Q35" "$f" "out35/$n" >/dev/null 2>&1
    if cmp -s "out35/$n.bin" "base_out/$n.bin" && cmp -s "out35/$n.txt" "base_out/$n.txt"; then
        echo "q35-pass $n"
    else
        echo "q35-FAIL $n"
        fail=1
    fi
done

if [ "${1:-}" = tokens ]; then
    for n in 01_plain 07_tool_calls 13_unicode; do
        LLAMA_MMAP_NO_PREFETCH=1 ./llama_tok "$Q4WSL" "out/$n.txt" "ref_out/$n.llama.bin" >/dev/null 2>&1
        if cmp -s "out/$n.bin" "ref_out/$n.llama.bin"; then echo "tok-pass $n"; else echo "tok-FAIL $n"; fail=1; fi
    done
fi

echo "overall: $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
