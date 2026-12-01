#!/usr/bin/env bash
# The "extra" lens fits for the neuron catalog (notes/neuron-lens-port-plan.md, section 3): the S-lens and the R-lens
# at both sites (block outputs and MLP inputs, --mid), with exact basis probing (--basis: every window sees all 6,144
# basis directions), R targeting the last block (60). Corpus: our rollouts (data/mixed_ids.bin), the windows spread
# evenly over the whole file (English and multilingual parts):
#   S: 32 windows, stride 15,744 tokens; ~29 min per window per GPU (384 passes of 16 directions), ~7.7 h on both
#   R: R_WINDOWS windows (default 24) spread evenly; the batched adjoint (--r-batch, llama.cpp 31e867d58) takes ~12.5 min
#      per window per GPU (6,144 directions at ~120 ms), so ~230 windows per day on both GPUs (24: ~2.6 h). Split-half
#      0.06 (neuron-lens's) needs ~540 windows at block 40, ~110 at block 50 (wiki 03, noise budget)
# One shard per GPU (even / odd windows). Each shard checkpoints after every window and resumes after a crash. When
# a lens is done, its per-block split-half (homeo/jlns_splithalf.py) goes to lensfit/<name>[.mid].splithalf.json and
# the shards are merged into lensfit/<name>[.mid].jlns and deleted.
# Disk: each process holds both sites' accumulators plus their .tmp while checkpointing, ~74 GB at the peak for both
# shards, plus 18.4 GB per finished lens.
# Stop the lens server first (it holds GPU1). Rerunning skips finished lenses and resumes the rest. Exposure log:
# unperturbed teacher-forced passes plus derivatives, one dose-0 row (logged at launch).
# usage: nohup bash base-model-welfare/runs/lensfit_mid.sh >> base-model-welfare/runs/lensfit_mid.log 2>&1 &
set -euo pipefail
ROOT=/home/bepis/prog/llm-tests
L=$ROOT/lensfit
MODEL=${MODEL:-/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf}
BIN=${JLENS_FIT:-$ROOT/llama.cpp/build-avx2/bin/jlens-fit}
LOGS=$ROOT/base-model-welfare/runs/lensfit_mid
mkdir -p "$L" "$LOGS"
cd "$ROOT"
log() { echo "=== $(date '+%F %T') $*"; }
shard() { # name shard args...: one shard on GPU <shard>, resuming from its checkpoint; up to 5 attempts
  local name=$1 s=$2; shift 2
  local out=$L/$name.s${s}of2.jlns attempt IN RB=()
  # R: the batched adjoint, 64 directions per pass on GPU0 and 48 on GPU1 (the display's ~1.5 GB)
  case " $* " in *" --lrp "*) RB=(--r-batch $([ "$s" = 0 ] && echo 64 || echo 48));; esac
  for attempt in 1 2 3 4 5; do
    IN=()
    [ -f "$out" ] && IN=(--in "$out")
    env CUDA_VISIBLE_DEVICES=$s "$BIN" -m "$MODEL" --tokens-file data/mixed_ids.bin --chunk-len 128 --xpos \
      --skip-first 16 --basis --mid --seed 42 --save-every "${SAVE_EVERY:-1}" --shard "$s/2" "$@" "${RB[@]}" --out "$out" "${IN[@]}" \
      >> "$LOGS/$name.s$s.log" 2>&1 && return 0
    echo "=== $(date '+%F %T') attempt $attempt failed (exit $?); resuming from the checkpoint in 60 s" >> "$LOGS/$name.s$s.log"
    sleep 60
  done
  return 1
}
lens() { # name n_windows args...
  local name=$1 n=$2; shift 2
  if [ -f "$L/$name.jlns" ] && [ -f "$L/$name.mid.jlns" ]; then log "$name exists, skipping"; return; fi
  log "fitting $name ($n windows)"
  shard "$name" 0 --n-chunks "$n" "$@" & local p0=$!
  shard "$name" 1 --n-chunks "$n" "$@" & local p1=$!
  wait $p0; wait $p1
  for site in "" ".mid"; do
    [ -f "$L/$name$site.jlns" ] && continue
    python3 "$ROOT/base-model-welfare/homeo/jlns_splithalf.py" "$L/$name.s0of2$site.jlns" "$L/$name.s1of2$site.jlns" \
      --json "$L/$name$site.splithalf.json"
    python3 "$ROOT/base-model-welfare/homeo/jlns_merge.py" "$L/$name$site.jlns" "$L/$name.s0of2$site.jlns" "$L/$name.s1of2$site.jlns"
  done
  # R: read agreement of the halves (block outputs) while they exist
  case "$name" in rlens*) [ -f "$L/$name.read_agreement.txt" ] || python3 "$ROOT/base-model-welfare/homeo/lens_read_agreement.py" \
    --r-halves "$L/$name.s0of2.jlns" "$L/$name.s1of2.jlns" > "$L/$name.read_agreement.txt" 2>&1 || { log "read agreement failed; the halves are kept"; return 1; };; esac
  # the shards go only once both sites are merged (a rerun after a partial merge resumes from them)
  rm "$L/$name.s0of2.jlns" "$L/$name.s1of2.jlns" "$L/$name.s0of2.mid.jlns" "$L/$name.s1of2.mid.jlns"
  log "$name done"
}
# ONLY="s r" (default) / "r" / "s": which lenses; SAVE_EVERY: windows per checkpoint (default 1)
case " ${ONLY:-s r} " in *" s "*) lens slens_mid_basis 32 --slens --dim-batch 16 --stride 15744;; esac
R_WINDOWS=${R_WINDOWS:-24}
case " ${ONLY:-s r} " in *" r "*) lens rlens_mid_basis "$R_WINDOWS" --lrp --stride $(( (504498 - 128) / R_WINDOWS / 128 * 128 ));; esac
log "all done"
