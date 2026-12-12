#!/bin/bash
# Our engine's quality runs. Run from repo root: bash debug/ppl/run_ours.sh <step> [build_dir]
# Steps differ in: model, corpus, prefill path (batch default / seq with QWENVK_SEQ_PREFILL=1), moe-cpu-thr,
# and qwen4 batch GEMM precision (QWENVK_Q4_BATCH_PREC).
set -e
cd "$(dirname "$0")/../.."
B=${2:-build_dev}
Q4M=C:/Users/mfauz/qwen4-models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
Q35M=C:/Users/mfauz/qwen35-vk-engine/models/Qwen_Qwen3.5-35B-A3B-IQ3_XS.gguf
COMMON="--shaders ${SHADERS:-$B} --gpu-graph --top-k 8 --vram-limit-mb 6048 --threads 8 --no-self-test --ctx 512 --ppl-chunks 20"

step() {
  local tag=$1 model=$2 base=$3 corpus=$4 thr=$5 seq=$6 prec=$7
  local log=debug/ppl/ours_${tag}.log
  local wl=""
  local -a envv=()
  if [ "$seq" = "1" ]; then wl="QWENVK_SEQ_PREFILL"; envv+=(QWENVK_SEQ_PREFILL=1); fi
  if [ -n "$prec" ]; then wl="${wl:+$wl:}QWENVK_Q4_BATCH_PREC"; envv+=(QWENVK_Q4_BATCH_PREC=$prec); fi
  WSLENV="${wl}${WSLENV:+${wl:+:}$WSLENV}" env "${envv[@]}" ./$B/qwen35vk.exe --model $model $COMMON --moe-cpu-thr $thr \
    --kld-base $base --ppl $corpus 2>&1 | tee "$log"
}

case "$1" in
q4-wiki-batch-015)       step q4_wiki_batch_015       $Q4M debug/ppl/base_q4_wiki_f16.bin debug/ppl/wikitext_test.txt 0.15 0 ;;
q4-wiki-batch-0)         step q4_wiki_batch_0         $Q4M debug/ppl/base_q4_wiki_f16.bin debug/ppl/wikitext_test.txt 0    0 ;;
q4-wiki-seq-015)         step q4_wiki_seq_015         $Q4M debug/ppl/base_q4_wiki_f16.bin debug/ppl/wikitext_test.txt 0.15 1 ;;
q4-wiki-seq-0)           step q4_wiki_seq_0           $Q4M debug/ppl/base_q4_wiki_f16.bin debug/ppl/wikitext_test.txt 0    1 ;;
q4-wiki-batch-i8-015)    step q4_wiki_batch_i8_015    $Q4M debug/ppl/base_q4_wiki_f16.bin debug/ppl/wikitext_test.txt 0.15 0 int8 ;;
q4-wiki-batch-i8-0)      step q4_wiki_batch_i8_0      $Q4M debug/ppl/base_q4_wiki_f16.bin debug/ppl/wikitext_test.txt 0    0 int8 ;;
q4-code-batch-015)       step q4_code_batch_015       $Q4M debug/ppl/base_q4_code_f16.bin debug/ppl/code_corpus.txt  0.15 0 ;;
q4-code-batch-0)         step q4_code_batch_0         $Q4M debug/ppl/base_q4_code_f16.bin debug/ppl/code_corpus.txt  0    0 ;;
q4-code-seq-015)         step q4_code_seq_015         $Q4M debug/ppl/base_q4_code_f16.bin debug/ppl/code_corpus.txt  0.15 1 ;;
q4-code-seq-0)           step q4_code_seq_0           $Q4M debug/ppl/base_q4_code_f16.bin debug/ppl/code_corpus.txt  0    1 ;;
q4-code-batch-i8-015)    step q4_code_batch_i8_015    $Q4M debug/ppl/base_q4_code_f16.bin debug/ppl/code_corpus.txt  0.15 0 int8 ;;
q4-wiki-batch-mix-015)   step q4_wiki_batch_mix_015   $Q4M debug/ppl/base_q4_wiki_f16.bin debug/ppl/wikitext_test.txt 0.15 0 mixed ;;
q4-code-batch-mix-015)   step q4_code_batch_mix_015   $Q4M debug/ppl/base_q4_code_f16.bin debug/ppl/code_corpus.txt  0.15 0 mixed ;;
q4-code-batch-i8-0)      step q4_code_batch_i8_0      $Q4M debug/ppl/base_q4_code_f16.bin debug/ppl/code_corpus.txt  0    0 int8 ;;
q4-wiki-cfg)             step q4_wiki_${TAG:?set TAG}  $Q4M debug/ppl/base_q4_wiki_f16.bin debug/ppl/wikitext_test.txt ${THR:-0.12} 0 ${PREC:-} ;;
q4-code-cfg)             step q4_code_${TAG:?set TAG}  $Q4M debug/ppl/base_q4_code_f16.bin debug/ppl/code_corpus.txt  ${THR:-0.12} 0 ${PREC:-} ;;
q35-wiki-batch-015)      step q35_wiki_batch_015      $Q35M debug/ppl/base_q35_wiki_f16.bin debug/ppl/wikitext_test.txt 0.15 0 ;;
q35-wiki-batch-0)        step q35_wiki_batch_0        $Q35M debug/ppl/base_q35_wiki_f16.bin debug/ppl/wikitext_test.txt 0    0 ;;
q35-code-batch-015)      step q35_code_batch_015      $Q35M debug/ppl/base_q35_code_f16.bin debug/ppl/code_corpus.txt  0.15 0 ;;
q35-code-batch-0)        step q35_code_batch_0        $Q35M debug/ppl/base_q35_code_f16.bin debug/ppl/code_corpus.txt  0    0 ;;
*) echo "usage: $0 <step> [build_dir]; steps: q4-wiki-{batch,seq}{,-015,-0} q4-wiki-batch-i8-{015,0} same for q4-code, q35-{wiki,code}-batch-{015,0}"; exit 1 ;;
esac
