#!/usr/bin/env bash
# 2026-11-12 late morning: the overnight sequence stalled (R refit shard 0 hit the pinned binary's NaN at window 2736 at
# 05:40; shard 1 finished at 09:56 on the current binary). Reordered by value:
#   1. neuron activation pass (homeo-neurons) on both GPUs
#   2. GPU validation of the night's code (FP16 tangent matmuls, --max-block) and the per-window Jacobian norms (S, R)
#   3. lens server back on GPU1; R refit shard 0 resumed on GPU0 with the current binary (from window 2699), merged
#   4. CPU analyses into runs/lens_diag/analysis_*.txt
# Every step logs its own failure and the sequence goes on.
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
D=$ROOT/base-model-welfare/runs/lens_diag
SV=$ROOT/base-model-welfare/serve
L=$ROOT/lensfit
M=/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf
BIN=$ROOT/llama.cpp/build-avx2/bin/jlens-fit
A=$ROOT/neuronlens/acts
mkdir -p "$D" "$A"
cd "$ROOT"
log() { echo "=== $(date '+%F %T') $*"; }

log "1. neuron activation pass: rollouts (1,970 windows) + FineWeb (6,000 windows) of 256 tokens, both GPUs"
echo "$(date +%F),neuron-acts,\"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf\",\"none (informational): unperturbed teacher-forced forward passes, MLP activations recorded (homeo-neurons)\",0.000,0,7970,\"n/a\",0.000,\"activation pass for the neuron catalog: data/mixed_ids.bin + 6,000 windows of data/fineweb_ids.bin, 256 tokens each\"" >> "$ROOT/base-model-welfare/logs/welfare_log.csv"
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s "$ROOT/llama.cpp/build-avx2/bin/homeo-neurons" -m "$M" --tokens data/mixed_ids.bin --tokens data/fineweb_ids.bin \
    --window 256 --max-docs 6000 --shard $s/2 -t 24 --out "$A/neurons.s$s.bin" > "$D/neurons.s$s.log" 2>&1 &
done
wait
for s in 0 1; do log "   shard $s: $(tail -1 "$D/neurons.s$s.log")"; done
if [ -f "$A/neurons.s0.bin" ] && [ -f "$A/neurons.s1.bin" ]; then
  for n in 51:6232 55:20795 30:19426 29:4817 37:2791 35:9267 54:14643 45:16367 60:6956 60:3040 39:16928 41:22151 36:11854; do
    nice python3 base-model-welfare/homeo/neurons_query.py "$A/neurons.s0.bin" "$A/neurons.s1.bin" --neuron $n --k 10
  done > "$D/analysis_regulation_neurons.txt" 2>&1 &
  nice python3 base-model-welfare/homeo/neurons_query.py "$A/neurons.s0.bin" "$A/neurons.s1.bin" --random 40 12 --k 4 \
    > "$D/analysis_random_neurons_L40.txt" 2>&1 &
fi

log "2a. FP16 tangent matmuls: S vs R transpose check (TF32 gave 5.2e-4 / 6.8e-4) and S pass timing"
for Lb in 20 59; do
  CUDA_VISIBLE_DEVICES=0 "$BIN" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 --n-chunks 1 --skip-first 16 \
    --slens --tangent-check --target-layer $Lb --dim-batch 1 2>&1 | command grep -E "relative operator|linearity|failed|rror"
done > "$D/validate_fp16.txt" 2>&1 &
CUDA_VISIBLE_DEVICES=1 bash -c "for mb in -1 20; do \"$BIN\" -m \"$M\" --tokens-file data/mixed_ids.bin --chunk-len 128 --n-chunks 1 --xpos --skip-first 16 --slens --n-probes 16 --dim-batch 8 --max-block \$mb 2>&1 | command grep -E '^chunk|tangent graph|rror' | tail -3; done" > "$D/validate_timing.txt" 2>&1 &
wait
cat "$D/validate_fp16.txt" "$D/validate_timing.txt"

log "2b. per-window Jacobian norms, S (2 random probes per window) then R (1), both GPUs"
rm -f "$D"/window_norms_S.s*.tsv "$D"/window_norms_R.s*.tsv
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s "$BIN" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 --xpos --skip-first 16 --slens \
    --dim-batch 2 --seed 7 --shard $s/2 --window-norms "$D/window_norms_S.s$s.tsv" > "$D/wn_S.s$s.log" 2>&1 &
done
wait
log "   S: $(cat "$D"/window_norms_S.s*.tsv | wc -l) windows"
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s "$BIN" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 --xpos --skip-first 16 --lrp \
    --target-layer 59 --n-probes 1 --seed 7 --shard $s/2 --window-norms "$D/window_norms_R.s$s.tsv" > "$D/wn_R.s$s.log" 2>&1 &
done
wait
log "   R: $(cat "$D"/window_norms_R.s*.tsv | wc -l) windows"
python3 base-model-welfare/homeo/window_norms_analysis.py "$D/window_norms_S" --top 25 > "$D/analysis_window_norms_S.txt" 2>&1 &
python3 base-model-welfare/homeo/window_norms_analysis.py "$D/window_norms_R" --top 25 > "$D/analysis_window_norms_R.txt" 2>&1 &

log "3. lens server on GPU1; R refit shard 0 resumed on GPU0"
if ! pgrep -x llama-server > /dev/null; then
  (cd "$SV" && CUDA_VISIBLE_DEVICES=1 nohup bash lens_server.sh > logs/lens_server.log 2>&1 & echo $! > "$SV/logs/lens_server.pid")
fi
OUT0=$L/rlens_rollout_mixed_v2.s0of2.jlns; OUT1=$L/rlens_rollout_mixed_v2.s1of2.jlns
echo "=== $(date '+%F %T') lens_after.sh: resuming with the current build" >> "$ROOT/base-model-welfare/runs/rlens/fit.s0.log"
if CUDA_VISIBLE_DEVICES=0 "$BIN" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 --lrp --target-layer 59 --xpos \
    --skip-first 16 --n-probes 16 --acc-batch 6 --seed 42 --save-every 50 --shard 0/2 --out "$OUT0" --in "$OUT0" \
    >> "$ROOT/base-model-welfare/runs/rlens/fit.s0.log" 2>&1; then
  log "   shard 0 done; merging"
  if python3 base-model-welfare/homeo/jlns_merge.py "$L/rlens_rollout_mixed_v2.jlns" "$OUT0" "$OUT1"; then
    sleep 5
    for s in 0 1; do mv "$L/rlens_rollout_mixed_v2.s${s}of2.jlns" "$L/keep.rlens_rollout_mixed_v2.s${s}of2.jlns"; done
    nice python3 base-model-welfare/homeo/jlns_splithalf.py "$L/keep.rlens_rollout_mixed_v2.s0of2.jlns" "$L/keep.rlens_rollout_mixed_v2.s1of2.jlns" \
      --json "$L/rlens_rollout_mixed_v2.splithalf.json" > "$D/analysis_splithalf_R_v2.txt" 2>&1
    nice python3 base-model-welfare/homeo/lens_read_agreement.py --r-halves "$L/keep.rlens_rollout_mixed_v2.s0of2.jlns" \
      "$L/keep.rlens_rollout_mixed_v2.s1of2.jlns" > "$D/analysis_read_agreement_R_v2.txt" 2>&1
  else
    log "   merge failed"
  fi
else
  log "   shard 0 failed (see rlens/fit.s0.log)"
fi
wait
log "all done"
