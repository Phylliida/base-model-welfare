#!/usr/bin/env bash
# 2026-11-12: are the S-lens monster windows real Jacobians or an LRP-rule artifact? Per-window norms with the S rules
# (--slens) and with true derivatives (--klens) on the top-10 S windows and their neighbours (W-1..W+1), plus windows
# 0-99 as typical controls. Same seed as the 11-12 S run (7); 8 probes per window (the first 2 reproduce that run's).
# GPU0 only (the lens server holds GPU1). Output: klens_monsters_{S,K}.tsv, one line per window as window_norms_*.tsv.
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
D=$ROOT/base-model-welfare/runs/lens_diag
M=/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf
BIN=$ROOT/llama.cpp/build-avx2/bin/jlens-fit
cd "$ROOT"
rm -f "$D"/klens_monsters_S.tsv "$D"/klens_monsters_K.tsv
run() { # lens start end
  CUDA_VISIBLE_DEVICES=0 "$BIN" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 --xpos --skip-first 16 --$1 \
    --dim-batch 8 --seed 7 --start-chunk $2 --n-chunks $3 --window-norms "$D/klens_monsters_${1:0:1}.tsv" \
    >> "$D/klens_monsters.log" 2>&1 || echo "=== FAILED: $1 $2-$3" >> "$D/klens_monsters.log"
}
for W in 1081 3839 1836 581 3773 45 3343 529 2776 2861; do
  e=$((W + 2)); [ $e -gt 3941 ] && e=3941
  for lens in slens klens; do run $lens $((W - 1)) $e; done
  echo "=== $(date '+%T') window $W done" >> "$D/klens_monsters.log"
done
for lens in slens klens; do run $lens 0 100; done
echo "=== $(date '+%T') all done" >> "$D/klens_monsters.log"
