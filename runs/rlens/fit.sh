#!/usr/bin/env bash
# R-lens refit with the fixed LRP backward (2026-11-11: attention linearized at the true forward; the old backward's
# attention was linearized at the LRP graph's own forward, which drifts ~1.3% from the true one, so its per-probe VJPs
# were 1.5-3.5% off in deep blocks). Same corpus, windows and estimator as rlens_rollout_mixed.jlns (--lrp --xpos
# --skip-first 16 --target-layer 59, 128-token windows of data/mixed_ids.bin) but one uniform pass: all 3,941 windows
# (stride 128) x 16 probes = 63k probes, the same windows and probe budget as the S-lens fit (runs/slens/fit.sh), so
# the two are directly comparable. The old file had 57k probes over 3,930 windows in uneven stages.
# ~0.62 s backward per probe (0.67 on GPU1, 350 W cap) + a ~1.47 s accumulator update per --acc-batch probes:
# GPU0 6 (peak 23.0 GB), GPU1 4 (23.4 GB with the display's 1.5 GB): ~14.4 / 16.6 s per window, ~9.1 h for both shards.
#
# Two shards, one per GPU (--shard i/2: window c goes to shard c % 2). The lens server on GPU1 has to be stopped
# first. Shard accumulators (9.2 GB each, plus a .tmp while checkpointing: ~37 GB at peak) go to lensfit/ on the big
# disk, NOT data/ (a symlink to /mnt/models/jlens, which has ~30 GB free). When both are done, merge them:
#   python3 base-model-welfare/homeo/jlns_merge.py lensfit/rlens_rollout_mixed_v2.jlns \
#       lensfit/rlens_rollout_mixed_v2.s0of2.jlns lensfit/rlens_rollout_mixed_v2.s1of2.jlns
# Swapping it in for the served lens (serve/config.sh JLENS) is a separate decision; the old file has a backup in
# /data2/homeo/artifacts/jlens/.
# Checkpoints every 50 windows per shard; rerunning this script resumes both shards from their checkpoints.
# usage: runs/rlens/fit.sh        (logs: runs/rlens/fit.s0.log, fit.s1.log)
#        SHARDS=1 GPU=0 runs/rlens/fit.sh   (one process, all windows)
set -euo pipefail
ROOT=/home/bepis/prog/llm-tests
MODEL=${MODEL:-/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf}
SHARDS=${SHARDS:-2}
DIR=${DIR:-$ROOT/lensfit}
HERE=$ROOT/base-model-welfare/runs/rlens
mkdir -p "$DIR"
cd "$ROOT"
# per GPU, probes staged per accumulator update (results equal to ~1e-6):
# GPU1 also drives the display (~1.5 GB), so its shard gets a smaller batch.
# After two failed attempts a shard retries with half its batch.
BATCH=(${BATCH:-6 4})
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
# the binary: pinned to a build of llama.cpp 00c5dbc80 (the tested R path) for the 2026-11-11 overnight run, while
# --mid / --basis were being developed in the main build
BIN=${JLENS_FIT:-llama.cpp/build-avx2/bin/jlens-fit-00c5dbc}
fit() {
  env CUDA_VISIBLE_DEVICES="$2" "$BIN" -m "$MODEL" --tokens-file data/mixed_ids.bin \
    --chunk-len 128 --lrp --target-layer 59 --xpos --skip-first 16 --n-probes 16 --acc-batch "$B" --seed 42 \
    --save-every 50 \
    "${SH[@]}" --out "$3" "${IN[@]}" >> "$4" 2>&1
}
if [ "$SHARDS" -eq 1 ]; then
  run 0 "${GPU:-0}" "$DIR/rlens_rollout_mixed_v2.jlns" "$HERE/fit.log"
  exit
fi
pids=()
for s in $(seq 0 $((SHARDS - 1))); do
  run "$s" "$s" "$DIR/rlens_rollout_mixed_v2.s${s}of${SHARDS}.jlns" "$HERE/fit.s$s.log" &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
