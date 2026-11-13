#!/usr/bin/env bash
# 2026-11-13: the exact R-lens for the neuron catalog (the user approved ~2.3 days of both GPUs): runs/lensfit_mid.sh,
# R only, both sites (block outputs and MLP inputs), target 60, 460 windows spread evenly over data/mixed_ids.bin
# (stride 1,024), exact basis probing on the batched adjoint (GPU0 --r-batch 64 ~13.5 min per window, GPU1 48
# ~14.7 min; GPU1's 230 windows set the wall time, ~56 h). Expected split-half (wiki 03, noise budget): ~0.065 at block
# 40, ~0.03 at 50. Checkpoints every 4 windows; a crashed shard resumes. Then the lens server back on GPU1 (it keeps
# serving the v2cv lens; swapping in the exact one is a separate decision).
# usage: nohup bash base-model-welfare/runs/rlens_exact.sh >> base-model-welfare/runs/rlens_exact.log 2>&1 &
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
SV=$ROOT/base-model-welfare/serve
cd "$ROOT"
echo "=== $(date '+%F %T') exact R-lens fit: 460 windows, both GPUs"
echo "$(date +%F),lens-fit,\"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf\",\"none (informational): unperturbed teacher-forced forward passes plus derivatives (R-lens backward by the batched adjoint, exact basis probing) over rollout text; no steering, no generation\",0.000,0,460,\"n/a\",0.000,\"exact R-lens (target 60, block outputs and MLP inputs) for the neuron catalog: 460 windows of data/mixed_ids.bin, 6,144 backward directions each\"" >> "$ROOT/base-model-welfare/logs/welfare_log.csv"
ONLY=r R_WINDOWS=460 SAVE_EVERY=4 bash "$ROOT/base-model-welfare/runs/lensfit_mid.sh"
echo "=== $(date '+%F %T') lensfit_mid.sh exited $?"
if ! pgrep -x llama-server > /dev/null; then
  (cd "$SV" && CUDA_VISIBLE_DEVICES=1 nohup bash lens_server.sh > logs/lens_server.log 2>&1 & echo $! > "$SV/logs/lens_server.pid")
  echo "=== $(date '+%F %T') lens server restarted on GPU1"
fi
