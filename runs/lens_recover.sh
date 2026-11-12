#!/usr/bin/env bash
# Recovery of the 2026-11-11 overnight R-lens refit (rlens_rollout_mixed_v2). Shard 1 stopped at window 455: the
# pinned binary (00c5dbc80) still split the MLP's gate / up with views of the activation, whose backward ggml builds
# from 0 * (the forward activation), and that graph's own (drifting) forward overflowed to inf on this window, so
# 0 * inf = NaN reached the VJPs. The current binary takes gate / up from views of the weight and computes the
# backward only (checked to read no forward value), the same estimator up to rounding. So: resume shard 1 with it on
# GPU1 from its checkpoint (window 400), wait for shard 0 (still running on the pinned binary), merge (the
# keep_shards.sh watcher keeps the halves), then run runs/lens_diag_morning.sh, which restarts the lens server at the
# end.
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
L=$ROOT/lensfit
R=$ROOT/base-model-welfare/runs
M=/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf
OUT1=$L/rlens_rollout_mixed_v2.s1of2.jlns
OUT0=$L/rlens_rollout_mixed_v2.s0of2.jlns
log() { echo "=== $(date '+%F %T') $*"; }
cd "$ROOT"
log "resuming shard 1 on GPU1 with the current binary"
ok1=0
for attempt in 1 2 3; do
  echo "=== $(date '+%F %T') lens_recover.sh: resuming with $(git -C llama.cpp rev-parse --short HEAD)+ (current build)" >> "$R/rlens/fit.s1.log"
  if CUDA_VISIBLE_DEVICES=1 "$ROOT/llama.cpp/build-avx2/bin/jlens-fit" -m "$M" --tokens-file data/mixed_ids.bin --chunk-len 128 \
      --lrp --target-layer 59 --xpos --skip-first 16 --n-probes 16 --acc-batch 4 --seed 42 --save-every 50 --shard 1/2 \
      --out "$OUT1" --in "$OUT1" >> "$R/rlens/fit.s1.log" 2>&1; then ok1=1; break; fi
  log "shard 1 attempt $attempt failed"
  sleep 60
done
[ $ok1 = 1 ] || { log "shard 1 failed; stopping (lens server not restarted)"; exit 1; }
log "shard 1 done; waiting for shard 0"
while pgrep -f "jlens-fit-00c5dbc .*s0of[2]" > /dev/null; do sleep 30; done
command grep -q "^saved accumulators" "$R/rlens/fit.s0.log" || { log "shard 0 did not finish cleanly; stopping"; exit 1; }
log "merging"
python3 base-model-welfare/homeo/jlns_merge.py "$L/rlens_rollout_mixed_v2.jlns" "$OUT0" "$OUT1" || exit 1
python3 - "$L/rlens_rollout_mixed_v2.jlns" <<'EOF' || { log "merged file does not cover every window; keeping the shards"; exit 1; }
import struct, sys
with open(sys.argv[1], 'rb') as f:
    h = struct.unpack('<4I2Q', f.read(32)); f.seek(32 + h[3] * h[2] * h[2] * 4); t = f.read()
sys.exit(0 if struct.unpack('<Q', t[20:28])[0] == 3941 else 1)
EOF
sleep 5
rm "$OUT0" "$OUT1"
log "R refit merged -> $L/rlens_rollout_mixed_v2.jlns; running the morning diagnostics"
bash "$R/lens_diag_morning.sh"
