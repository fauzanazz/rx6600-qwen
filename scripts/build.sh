#!/usr/bin/env bash
# Builds all SPIR-V shaders (incl. gemm_i8 variants) and qwen35vk.exe into build/.
# usage: scripts/build.sh [exe]   ("exe" skips the shaders)
set -euo pipefail
cd "$(dirname "$0")/.."
GL=tools/vktools/glslang/bin/glslangValidator
ZIG=tools/vktools/zig/zig
mkdir -p build
spv() {  # spv <source name> <output name> [defines...]
    local out
    out=$("$GL" -V --target-env vulkan1.2 -Ishaders "${@:3}" "shaders/$1.comp" -o "build/$2.spv" 2>&1) || { echo "$out"; exit 1; }
}
if [ "${1:-}" != exe ]; then
    for s in shaders/*.comp; do
        n=$(basename "$s" .comp)
        [ "$n" = gemm_i8 ] || spv "$n" "$n"
    done
    spv gemm_i8 gemm_i8_q8_0    -DFMT_Q8_0
    spv gemm_i8 gemm_i8_q4_k    -DFMT_Q4_K
    spv gemm_i8 gemm_i8_iq3_s   -DFMT_IQ3_S
    spv gemm_i8 swiglu_i8_q8_0  -DFMT_Q8_0 -DSWIGLU
    spv gemm_i8 swiglu_i8_q4_k  -DFMT_Q4_K -DSWIGLU
    echo "shaders ok"
fi
"$ZIG" c++ -target x86_64-windows-gnu -std=c++20 -O3 -mavx2 -mfma -mf16c -Isrc -Itools/vktools/include \
    src/main.cpp -lws2_32 -o build/qwen35vk.exe
echo "build/qwen35vk.exe ok"
