#!/usr/bin/env bash
# 2026-11-30: the exact, trimmed S-lens (both sites: block outputs and MLP inputs) for the neuron catalog.
# Windows: lensfit/slens_windows.bin, the 3,882 128-token grid windows of data/mixed_ids.bin left after dropping the 59
# S monster windows (max over blocks 2-60 of |K_w|/median >= 10 in runs/lens_diag/window_norms_S.*; that cuts
# E|K_w|^2 from 17-109x the median^2 to 1.4-2.1x), shuffled (lensfit/slens_windows.txt), so any prefix is a uniform
# sample over rollout depths and the even/odd shards are random halves. Exact basis probing (6,144 tangent directions
# per window), --dim-batch 64: GPU0 ~16.3 min per window, GPU1 ~18.4 (the display), ~165 windows a day on both.
# Open-ended: it runs until lensfit/slens_exact.deadline (a `date -d` string, re-read every 20 s; write it at any
# time) or the last window. Each shard stops right after its last checkpoint before the deadline (checkpoints every
# SAVE_EVERY windows, default 2), and is killed at the deadline at the latest. Then, CPU only: merge each site into
# lensfit/slens_exact{,.mid}.jlns, split-half JSONs, S read agreement of the halves, and the halves are deleted.
# Disk: the four shard files take 36.8 GB, plus up to 36.8 GB of .tmp while both checkpoint.
# usage: nohup bash base-model-welfare/runs/slens_exact.sh >> base-model-welfare/runs/slens_exact.log 2>&1 &
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
L=$ROOT/lensfit
LOGS=$ROOT/base-model-welfare/runs/lensfit_mid
H=$ROOT/base-model-welfare/homeo
MODEL=/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf
BIN=$ROOT/llama.cpp/build-avx2/bin/jlens-fit
TOK=$L/slens_windows.bin
N=${N:-3882}
NAME=slens_exact
DL=$L/$NAME.deadline
STOP=$L/$NAME.stop
mkdir -p "$LOGS"
cd "$ROOT"
log() { echo "=== $(date '+%F %T') $*"; }
deadline() { [ -f "$DL" ] && date -d "$(cat "$DL")" +%s 2>/dev/null || echo 9999999999; }
log "exact trimmed S-lens: up to $N windows, both GPUs, deadline file $DL"
echo "$(date +%F),lens-fit,\"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf\",\"none (informational): unperturbed teacher-forced forward passes plus forward-mode tangents (S-lens, exact basis probing) over rollout text; no steering, no generation\",0.000,0,$N,\"n/a\",0.000,\"exact trimmed S-lens (both sites) for the neuron catalog: up to $N windows of lensfit/slens_windows.bin (data/mixed_ids.bin minus 59 monster windows), open-ended until the user's deadline\"" >> "$ROOT/base-model-welfare/logs/welfare_log.csv"
rm -f "$STOP".*

shard() { # s: one shard on GPU s, resuming from its checkpoint; up to 5 attempts; ends quietly once stopped
  local s=$1 out=$L/$NAME.s${1}of2.jlns attempt IN p
  for attempt in 1 2 3 4 5; do
    [ -f "$STOP.$s" ] && return 0
    IN=()
    [ -f "$out" ] && IN=(--in "$out")
    env CUDA_VISIBLE_DEVICES=$s "$BIN" -m "$MODEL" --tokens-file "$TOK" --chunk-len 128 --stride 128 --n-chunks "$N" \
      --xpos --skip-first 16 --basis --mid --slens --dim-batch 64 --save-every "${SAVE_EVERY:-2}" --shard "$s/2" \
      --out "$out" "${IN[@]}" >> "$LOGS/$NAME.s$s.log" 2>&1 &
    p=$!
    echo $p > "$L/$NAME.pid.$s"
    wait $p && return 0
    [ -f "$STOP.$s" ] && return 0
    echo "=== $(date '+%F %T') attempt $attempt failed; resuming from the checkpoint in 60 s" >> "$LOGS/$NAME.s$s.log"
    sleep 60
  done
  return 1
}

watch() { # s shard_pid: stop shard s after its last checkpoint before the deadline, at the latest at the deadline
  local s=$1 sp=$2 lg=$LOGS/$NAME.s$1.log last now n seen dt end
  last=$(date +%s)
  seen=$(command grep -c "^jlens-fit: checkpoint at" "$lg" 2>/dev/null); seen=${seen:-0}
  while kill -0 "$sp" 2>/dev/null; do
    sleep 20
    now=$(date +%s); end=$(deadline)
    n=$(command grep -c "^jlens-fit: checkpoint at" "$lg" 2>/dev/null); n=${n:-0}
    if [ "$n" -gt "$seen" ]; then
      dt=$((now - last)); seen=$n; last=$now
      if [ $((now + dt)) -gt "$end" ]; then
        touch "$STOP.$s"; kill "$(cat "$L/$NAME.pid.$s")" 2>/dev/null
        log "shard $s stopped after a checkpoint (the next one, ~$((dt / 60)) min away, would pass the deadline)"; return
      fi
    fi
    if [ "$now" -ge "$end" ]; then
      touch "$STOP.$s"; kill "$(cat "$L/$NAME.pid.$s")" 2>/dev/null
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
rm -f "$L"/$NAME.s?of2*.tmp
log "shards ended (exit $e0 / $e1): $(command grep -o 'checkpoint at chunk [0-9]*' "$LOGS/$NAME.s0.log" | tail -1), $(command grep -o 'checkpoint at chunk [0-9]*' "$LOGS/$NAME.s1.log" | tail -1)"
for s in 0 1; do [ -f "$L/$NAME.s${s}of2.jlns" ] && [ -f "$L/$NAME.s${s}of2.mid.jlns" ] || { log "shard $s has no checkpoint; stopping"; exit 1; }; done

ok=1
for site in "" ".mid"; do
  python3 "$H/jlns_splithalf.py" "$L/$NAME.s0of2$site.jlns" "$L/$NAME.s1of2$site.jlns" --json "$L/$NAME$site.splithalf.json"
  python3 "$H/jlns_merge.py" "$L/$NAME$site.jlns" "$L/$NAME.s0of2$site.jlns" "$L/$NAME.s1of2$site.jlns" || ok=0
done
python3 "$H/lens_read_agreement.py" --s-halves "$L/$NAME.s0of2.mid.jlns" "$L/$NAME.s1of2.mid.jlns" > "$L/$NAME.read_agreement.txt" 2>&1
[ "$ok" = 1 ] || { log "a merge failed; the shards are kept"; exit 1; }
rm "$L"/$NAME.s0of2.jlns "$L"/$NAME.s1of2.jlns "$L"/$NAME.s0of2.mid.jlns "$L"/$NAME.s1of2.mid.jlns
log "all done"
