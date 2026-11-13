#!/usr/bin/env bash
# Morning after the 2026-11-11 overnight lens fits: validation of the night's code, then the per-window Jacobian-norm
# diagnostic (are the S/R lenses' huge noise levels caused by a few outlier windows?). Waits for runs/lensfit_chain.sh
# to finish, stops the lens server its exit trap started, runs everything on both GPUs (~1 h), then the neuron
# activation pass (homeo-neurons, ~30-40 min, state in neuronlens/acts/), and restarts the server.
# Results: runs/lens_diag/ (logs, window_norms_{S,R}.s{0,1}.tsv, R split-half json).
# usage: nohup bash base-model-welfare/runs/lens_diag_morning.sh >> base-model-welfare/runs/lens_diag/run.log 2>&1 &
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
D=$ROOT/base-model-welfare/runs/lens_diag
SV=$ROOT/base-model-welfare/serve
M=/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf
BIN=$ROOT/llama.cpp/build-avx2/bin/jlens-fit
mkdir -p "$D"
cd "$ROOT"
log() { echo "=== $(date '+%F %T') $*"; }
log "waiting for the overnight chain"
while pgrep -f "runs/lensfit_chain[.]sh" > /dev/null; do sleep 30; done
log "chain finished: $(tail -2 base-model-welfare/runs/lensfit_chain.log | tr '\n' ' ')"
sleep 20
for p in $(pgrep -x llama-server); do
  tr '\0' ' ' < /proc/$p/cmdline | command grep -q -- "--port 8056" && kill "$p" && log "stopped the lens server ($p)"
done
for i in $(seq 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -lt 3000 ] && break; sleep 2; done

log "1. FP16 tangent matmuls: S vs R transpose check (was 5.2e-4 / 6.8e-4 with TF32) and linearity"
for L in 20 59; do
  CUDA_VISIBLE_DEVICES=0 "$BIN" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 --n-chunks 1 --skip-first 16 \
    --slens --tangent-check --target-layer $L --dim-batch 1 2>&1 | command grep -E "relative operator|linearity|failed|rror"
done
log "2. S pass timing (random, 16 directions, 1 window), full and --max-block 20"
for mb in -1 20; do
  CUDA_VISIBLE_DEVICES=0 "$BIN" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 --n-chunks 1 --xpos --skip-first 16 \
    --slens --n-probes 16 --dim-batch 16 --max-block $mb 2>&1 | command grep -E "^chunk|tangent graph|rror" | tail -2
done

log "3. per-window Jacobian norms, S (2 random probes per window, all blocks), both GPUs"
rm -f "$D"/window_norms_S.s*.tsv "$D"/window_norms_R.s*.tsv
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s "$BIN" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 --xpos --skip-first 16 --slens \
    --dim-batch 2 --seed 7 --shard $s/2 --window-norms "$D/window_norms_S.s$s.tsv" > "$D/wn_S.s$s.log" 2>&1 &
done
wait
log "   S done: $(cat "$D"/window_norms_S.s*.tsv | wc -l) windows"
log "4. per-window Jacobian norms, R (target 59 as the R-lens, 1 random probe per window), both GPUs"
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s "$BIN" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 --xpos --skip-first 16 --lrp \
    --target-layer 59 --n-probes 1 --seed 7 --shard $s/2 --window-norms "$D/window_norms_R.s$s.tsv" > "$D/wn_R.s$s.log" 2>&1 &
done
wait
log "   R done: $(cat "$D"/window_norms_R.s*.tsv | wc -l) windows"

log "5. neuron activation pass (homeo-neurons): rollouts (1,970 windows) + FineWeb (6,000 windows) of 256 tokens, both GPUs"
mkdir -p "$ROOT/neuronlens/acts"
echo "$(date +%F),neuron-acts,\"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf\",\"none (informational): unperturbed teacher-forced forward passes, MLP activations recorded (homeo-neurons)\",0.000,0,7970,\"n/a\",0.000,\"activation pass for the neuron catalog: data/mixed_ids.bin + 6,000 windows of data/fineweb_ids.bin, 256 tokens each\"" >> "$ROOT/base-model-welfare/logs/welfare_log.csv"
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s "$ROOT/llama.cpp/build-avx2/bin/homeo-neurons" -m "$M" --tokens data/mixed_ids.bin --tokens data/fineweb_ids.bin \
    --window 256 --max-docs 6000 --shard $s/2 -t 16 --out "$ROOT/neuronlens/acts/neurons.s$s.bin" > "$D/neurons.s$s.log" 2>&1 &
done
wait
log "   $(tail -1 "$D/neurons.s0.log")  |  $(tail -1 "$D/neurons.s1.log")"

log "6. restarting the lens server"
if ! pgrep -x llama-server > /dev/null; then
  (cd "$SV" && CUDA_VISIBLE_DEVICES=1 nohup bash lens_server.sh > logs/lens_server.log 2>&1 & echo $! > "$SV/logs/lens_server.pid")
fi
log "7. split-half of the R refit (kept shards)"
K0=$ROOT/lensfit/keep.rlens_rollout_mixed_v2.s0of2.jlns; K1=$ROOT/lensfit/keep.rlens_rollout_mixed_v2.s1of2.jlns
if [ -f "$K0" ] && [ -f "$K1" ]; then
  nice python3 base-model-welfare/homeo/jlns_splithalf.py "$K0" "$K1" --json "$ROOT/lensfit/rlens_rollout_mixed_v2.splithalf.json"
else
  log "   R shards not kept?"
fi
log "8. analyses (CPU): window norms, R refit read agreement, the regulation neurons' top firings"
python3 base-model-welfare/homeo/window_norms_analysis.py "$D/window_norms_S" --top 25 > "$D/analysis_window_norms_S.txt" 2>&1
python3 base-model-welfare/homeo/window_norms_analysis.py "$D/window_norms_R" --top 25 > "$D/analysis_window_norms_R.txt" 2>&1
[ -f "$K0" ] && nice python3 base-model-welfare/homeo/lens_read_agreement.py --r-halves "$K0" "$K1" > "$D/analysis_read_agreement_R_v2.txt" 2>&1
A="$ROOT/neuronlens/acts"
for n in 51:6232 55:20795 30:19426 29:4817 37:2791 35:9267 54:14643 45:16367 60:6956 60:3040; do
  nice python3 base-model-welfare/homeo/neurons_query.py "$A/neurons.s0.bin" "$A/neurons.s1.bin" --neuron $n --k 10
done > "$D/analysis_regulation_neurons.txt" 2>&1
nice python3 base-model-welfare/homeo/neurons_query.py "$A/neurons.s0.bin" "$A/neurons.s1.bin" --random 40 12 --k 4 > "$D/analysis_random_neurons_L40.txt" 2>&1
log "all done"
