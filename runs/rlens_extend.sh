#!/usr/bin/env bash
# 2026-11-16: more windows for the exact R-lens (lensfit/rlens_mid_basis, 460 windows at 1,024·i) until a deadline
# (default 2026-11-17 12:00; the user wants the GPUs back then). The new windows sit halfway between the old ones: a
# copy of data/mixed_ids.bin shifted by 512 tokens, stride 3,072, up to 164 windows, so none overlap an old window. Same
# estimator as runs/lensfit_mid.sh (target 60, both sites, exact basis, batched adjoint 64/48). Checkpoints every 2
# windows (~28 min); each shard stops right after its last checkpoint that lands before the deadline, and is killed at
# the deadline at the latest. Then, CPU only: the new shards are merged into lensfit/rlens_ext{,.mid}.jlns, compared
# with the old fit (split-half of the new halves, old vs new, read agreement), and old + new are merged into
# lensfit/rlens_mid_basis_ext{,.mid}.jlns. The old 460-window files stay. The lens server is not restarted.
# usage: nohup bash base-model-welfare/runs/rlens_extend.sh >> base-model-welfare/runs/rlens_extend.log 2>&1 &
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
L=$ROOT/lensfit
LOGS=$ROOT/base-model-welfare/runs/lensfit_mid
H=$ROOT/base-model-welfare/homeo
MODEL=/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf
BIN=$ROOT/llama.cpp/build-avx2/bin/jlens-fit
DEADLINE=$(date -d "${DEADLINE:-2026-11-17 12:00}" +%s)
TOK=$L/mixed_ids_off512.bin
N=164
STRIDE=3072
STOP=$L/rlens_ext.stop
mkdir -p "$LOGS"
cd "$ROOT"
log() { echo "=== $(date '+%F %T') $*"; }
log "extending the exact R-lens until $(date -d @"$DEADLINE" '+%F %T'): up to $N new windows, both GPUs"
echo "$(date +%F),lens-fit,\"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf\",\"none (informational): unperturbed teacher-forced forward passes plus derivatives (R-lens backward by the batched adjoint, exact basis probing) over rollout text; no steering, no generation\",0.000,0,$N,\"n/a\",0.000,\"exact R-lens extension (target 60, both sites): up to $N more windows of data/mixed_ids.bin, halfway between the first fit's 460, until the user's deadline\"" >> "$ROOT/base-model-welfare/logs/welfare_log.csv"
[ -f "$TOK" ] || tail -c +$((512 * 4 + 1)) data/mixed_ids.bin > "$TOK"
rm -f "$STOP".*

shard() { # s: one shard on GPU s, resuming from its checkpoint; up to 5 attempts; ends quietly once stopped
  local s=$1 out=$L/rlens_ext.s${1}of2.jlns rb attempt IN p
  rb=$([ "$s" = 0 ] && echo 64 || echo 48)
  for attempt in 1 2 3 4 5; do
    [ -f "$STOP.$s" ] && return 0
    IN=()
    [ -f "$out" ] && IN=(--in "$out")
    env CUDA_VISIBLE_DEVICES=$s "$BIN" -m "$MODEL" --tokens-file "$TOK" --chunk-len 128 --xpos --skip-first 16 --basis \
      --mid --seed 42 --save-every 2 --shard "$s/2" --n-chunks $N --lrp --stride $STRIDE --r-batch "$rb" --out "$out" \
      "${IN[@]}" >> "$LOGS/rlens_ext.s$s.log" 2>&1 &
    p=$!
    echo $p > "$L/rlens_ext.pid.$s"
    wait $p && return 0
    [ -f "$STOP.$s" ] && return 0
    echo "=== $(date '+%F %T') attempt $attempt failed; resuming from the checkpoint in 60 s" >> "$LOGS/rlens_ext.s$s.log"
    sleep 60
  done
  return 1
}

watch() { # s shard_pid: stop shard s after its last checkpoint before the deadline, at the latest at the deadline
  local s=$1 sp=$2 lg=$LOGS/rlens_ext.s$1.log last now n seen dt
  last=$(date +%s)
  seen=$(command grep -c "^jlens-fit: checkpoint at" "$lg" 2>/dev/null); seen=${seen:-0}
  while kill -0 "$sp" 2>/dev/null; do
    sleep 20
    now=$(date +%s)
    n=$(command grep -c "^jlens-fit: checkpoint at" "$lg" 2>/dev/null); n=${n:-0}
    if [ "$n" -gt "$seen" ]; then
      dt=$((now - last)); seen=$n; last=$now
      if [ $((now + dt)) -gt "$DEADLINE" ]; then
        touch "$STOP.$s"; kill "$(cat "$L/rlens_ext.pid.$s")" 2>/dev/null
        log "shard $s stopped after a checkpoint (the next one, ~$((dt / 60)) min away, would pass the deadline)"; return
      fi
    fi
    if [ "$now" -ge "$DEADLINE" ]; then
      touch "$STOP.$s"; kill "$(cat "$L/rlens_ext.pid.$s")" 2>/dev/null
      log "shard $s killed at the deadline (work since its last checkpoint is lost)"; return
    fi
  done
}

shard 0 & p0=$!
shard 1 & p1=$!
sleep 5
watch 0 $p0 & w0=$!
watch 1 $p1 & w1=$!
wait $p0; e0=$?
wait $p1; e1=$?
wait $w0 $w1
sleep 5
rm -f "$L"/rlens_ext.s?of2*.tmp
log "shards ended (exit $e0 / $e1): $(tail -n 3 "$LOGS/rlens_ext.s0.log" | command grep -o 'chunk [0-9]*/[0-9]*' | tail -1), $(tail -n 3 "$LOGS/rlens_ext.s1.log" | command grep -o 'chunk [0-9]*/[0-9]*' | tail -1)"
for s in 0 1; do [ -f "$L/rlens_ext.s${s}of2.jlns" ] && [ -f "$L/rlens_ext.s${s}of2.mid.jlns" ] || { log "shard $s has no checkpoint; stopping"; exit 1; }; done

ok=1
for site in "" ".mid"; do
  python3 "$H/jlns_merge.py" "$L/rlens_ext$site.jlns" "$L/rlens_ext.s0of2$site.jlns" "$L/rlens_ext.s1of2$site.jlns" || ok=0
  python3 "$H/jlns_splithalf.py" "$L/rlens_ext.s0of2$site.jlns" "$L/rlens_ext.s1of2$site.jlns" --json "$L/rlens_ext$site.splithalf.json" || ok=0
  python3 "$H/jlns_splithalf.py" "$L/rlens_mid_basis$site.jlns" "$L/rlens_ext$site.jlns" --json "$L/rlens_old_vs_ext$site.splithalf.json" || ok=0
done
python3 "$H/lens_read_agreement.py" --r-halves "$L/rlens_mid_basis.jlns" "$L/rlens_ext.jlns" > "$L/rlens_old_vs_ext.read_agreement.txt" 2>&1 || ok=0
python3 "$H/lens_read_agreement.py" --r-halves "$L/rlens_ext.s0of2.jlns" "$L/rlens_ext.s1of2.jlns" > "$L/rlens_ext.read_agreement.txt" 2>&1 || ok=0
[ "$ok" = 1 ] || { log "a merge or an analysis failed; the shards are kept"; exit 1; }
# the new halves go once their merge exists (rlens_ext keeps the new windows apart from the old for later comparisons)
rm "$L"/rlens_ext.s0of2.jlns "$L"/rlens_ext.s1of2.jlns "$L"/rlens_ext.s0of2.mid.jlns "$L"/rlens_ext.s1of2.mid.jlns
for site in "" ".mid"; do
  python3 "$H/jlns_merge.py" "$L/rlens_mid_basis_ext$site.jlns" "$L/rlens_mid_basis$site.jlns" "$L/rlens_ext$site.jlns"
done
log "all done"
