#!/bin/bash
# llama.cpp reference runs for the quality table. Run from repo root: bash debug/ppl/run_llama.sh <step>
set -e
cd "$(dirname "$0")/../../baseline/b13141"
Q4M=C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
Q35M=C:/Users/mfauz/qwen35-vk-engine/models/Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf
OT4="$(cat ../../toktest_tmp/q4_ot.txt)"
OT35="$(cat ../../toktest_tmp/q35_ot.txt)"
COMMON="-ngl 99 -fa on -t 6 -c 512 --chunks 20 --no-warmup"

case "$1" in
q4-wiki-base)
  ./llama-perplexity.exe -m $Q4M -f ../../debug/ppl/wikitext_test.txt $COMMON -ot "$OT4" \
    --kl-divergence-base ../../debug/ppl/base_q4_wiki_f16.bin 2>&1 | tee ../../debug/ppl/llama_q4_wiki_f16.log ;;
q4-code-base)
  ./llama-perplexity.exe -m $Q4M -f ../../debug/ppl/code_corpus.txt $COMMON -ot "$OT4" \
    --kl-divergence-base ../../debug/ppl/base_q4_code_f16.bin 2>&1 | tee ../../debug/ppl/llama_q4_code_f16.log ;;
q4-wiki-kvq4)
  ./llama-perplexity.exe -m $Q4M $COMMON -ot "$OT4" -ctk q4_0 -ctv q4_0 --kl-divergence \
    --kl-divergence-base ../../debug/ppl/base_q4_wiki_f16.bin 2>&1 | tee ../../debug/ppl/llama_q4_wiki_kvq4.log ;;
q4-code-kvq4)
  ./llama-perplexity.exe -m $Q4M $COMMON -ot "$OT4" -ctk q4_0 -ctv q4_0 --kl-divergence \
    --kl-divergence-base ../../debug/ppl/base_q4_code_f16.bin 2>&1 | tee ../../debug/ppl/llama_q4_code_kvq4.log ;;
q4-wiki-self)
  ./llama-perplexity.exe -m $Q4M $COMMON -ot "$OT4" --kl-divergence \
    --kl-divergence-base ../../debug/ppl/base_q4_wiki_f16.bin 2>&1 | tee ../../debug/ppl/llama_q4_wiki_self.log ;;
q35-wiki-base)
  ./llama-perplexity.exe -m $Q35M -f ../../debug/ppl/wikitext_test.txt $COMMON -ot "$OT35" \
    --kl-divergence-base ../../debug/ppl/base_q35_wiki_f16.bin 2>&1 | tee ../../debug/ppl/llama_q35_wiki_f16.log ;;
q35-code-base)
  ./llama-perplexity.exe -m $Q35M -f ../../debug/ppl/code_corpus.txt $COMMON -ot "$OT35" \
    --kl-divergence-base ../../debug/ppl/base_q35_code_f16.bin 2>&1 | tee ../../debug/ppl/llama_q35_code_f16.log ;;
*) echo "usage: $0 q4-wiki-base|q4-code-base|q4-wiki-kvq4|q4-code-kvq4|q4-wiki-self|q35-wiki-base|q35-code-base"; exit 1 ;;
esac
