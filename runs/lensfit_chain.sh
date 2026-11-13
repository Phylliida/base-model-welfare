#!/usr/bin/env bash
# Overnight chain (2026-11-11): the S-lens fit (runs/slens/fit.sh, ~4.7 h), then the R-lens refit with the fixed
# backward (runs/rlens/fit.sh, ~9.1 h), each sharded over both GPUs. Each is merged into lensfit/<name>.jlns and its
# shard files are deleted once the merged file covers every window. Whatever happens, the lens server is restarted
# at the end (with the old R-lens, serve/config.sh JLENS; swapping in the refit is a separate decision).
# Stop the lens server first (it holds GPU1). Rerunning skips the stages whose merged file exists and resumes the rest.
# usage: nohup bash base-model-welfare/runs/lensfit_chain.sh >> base-model-welfare/runs/lensfit_chain.log 2>&1 &
set -euo pipefail
ROOT=/home/bepis/prog/llm-tests
L=$ROOT/lensfit
R=$ROOT/base-model-welfare/runs
SV=$ROOT/base-model-welfare/serve
log() { echo "=== $(date '+%F %T') $*"; }
restart_server() {
  if pgrep -x llama-server > /dev/null; then log "a llama-server is already running; not starting the lens server"; return; fi
  log "restarting the lens server"
  (cd "$SV" && CUDA_VISIBLE_DEVICES=1 nohup bash lens_server.sh > logs/lens_server.log 2>&1 & echo $! > "$SV/logs/lens_server.pid")
}
trap restart_server EXIT
cd "$ROOT"
stage() { # name fit-script
  local out=$L/$1.jlns
  if [ -f "$out" ]; then log "$out exists, skipping $1"; return; fi
  log "fitting $1"
  bash "$2"
  python3 "$ROOT/base-model-welfare/homeo/jlns_merge.py" "$out" "$L/$1.s0of2.jlns" "$L/$1.s1of2.jlns"
  # keep the shards unless the merged file covers all 3,941 windows
  python3 - "$out" <<'EOF'
import struct, sys
with open(sys.argv[1], 'rb') as f:
    h = struct.unpack('<4I2Q', f.read(32)); f.seek(32 + h[3] * h[2] * h[2] * 4); t = f.read()
nc = struct.unpack('<Q', t[20:28])[0]
sys.exit(0 if nc == 3941 else f'merged next_chunk {nc}, not 3941: keeping the shard files')
EOF
  rm "$L/$1.s0of2.jlns" "$L/$1.s1of2.jlns"
  log "$1 done -> $out"
}
stage slens_rollout_mixed "$R/slens/fit.sh"
stage rlens_rollout_mixed_v2 "$R/rlens/fit.sh"
log "all done"
