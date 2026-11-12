#!/usr/bin/env bash
# S-lens fit (input-side lens; jlens-fit --slens, llama.cpp tools/jspace) on the R-lens's corpus and window settings:
# data/mixed_ids.bin (the rollout + multilingual-rollout ids behind rlens_rollout_mixed.jlns), 128-token windows,
# stride 128 (all 3,941 windows), --xpos, --skip-first 16. All 61 blocks in one forward-mode pass of 16 probe
# directions per window (63k probes; the R-lens has 57k). GPU0: one pass of 16, ~6.3 s per window; GPU1 (display,
# ~1.5 GB less VRAM): two passes of 8, ~8.6 s; ~4.7 h for both shards.
#
# Two shards, one per GPU (--shard i/2: window c goes to shard c % 2). The lens server on GPU1 has to be
# stopped first. Shard accumulators (9.2 GB each, plus a .tmp while checkpointing: ~37 GB at peak) go to lensfit/ on
# the big disk, NOT data/ (a symlink to /mnt/models/jlens, which has ~30 GB free). When both are done, merge them
# (the merged file stays on the big disk too; nothing serves S-lens files):
#   python3 base-model-welfare/homeo/jlns_merge.py lensfit/slens_rollout_mixed.jlns \
#       lensfit/slens_rollout_mixed.s0of2.jlns lensfit/slens_rollout_mixed.s1of2.jlns
# Checkpoints every 50 windows per shard; rerunning this script resumes both shards from their checkpoints.
# usage: runs/slens/fit.sh        (logs: runs/slens/fit.s0.log, fit.s1.log)
#        SHARDS=1 GPU=0 runs/slens/fit.sh   (one process, all windows, ~7.5 h)
set -euo pipefail
ROOT=/home/bepis/prog/llm-tests
MODEL=${MODEL:-/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf}
SHARDS=${SHARDS:-2}
DIR=${DIR:-$ROOT/lensfit}
HERE=$ROOT/base-model-welfare/runs/slens
mkdir -p "$DIR"
cd "$ROOT"
# per GPU, probe directions per pass (16 = 1 pass, 8 = 2; the same probes):
# GPU1 also drives the display (~1.5 GB), so its shard gets a smaller batch.
# After two failed attempts a shard retries with half its batch.
BATCH=(${BATCH:-16 8})
run() { # shard gpu out log; a crash (e.g. a CUDA OOM) resumes from the last checkpoint, up to 5 attempts
  local SH=() IN=() attempt B=${BATCH[$2]:-${BATCH[0]}}
  [ "$SHARDS" -gt 1 ] && SH=(--shard "$1/$SHARDS")
  for attempt in 1 2 3 4 5; do
    IN=()
    [ -f "$3" ] && IN=(--in "$3")
    [ "$attempt" -eq 3 ] && B=$(( B > 1 ? B / 2 : 1 ))
    fit "$@" && return 0
    echo "=== $(date '+%F %T') attempt $attempt failed (exit $?); resuming from the checkpoint in 60 s" >> "$4"
    sleep 60
  done
  return 1
}
fit() {
  env CUDA_VISIBLE_DEVICES="$2" llama.cpp/build-avx2/bin/jlens-fit -m "$MODEL" --tokens-file data/mixed_ids.bin \
    --chunk-len 128 --slens --xpos --skip-first 16 --n-probes 16 --dim-batch "$B" --seed 42 --save-every 50 \
    "${SH[@]}" --out "$3" "${IN[@]}" >> "$4" 2>&1
}
if [ "$SHARDS" -eq 1 ]; then
  run 0 "${GPU:-0}" "$DIR/slens_rollout_mixed.jlns" "$HERE/fit.log"
  exit
fi
pids=()
for s in $(seq 0 $((SHARDS - 1))); do
  run "$s" "$s" "$DIR/slens_rollout_mixed.s${s}of${SHARDS}.jlns" "$HERE/fit.s$s.log" &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
