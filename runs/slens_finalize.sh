#!/usr/bin/env bash
# 2026-11-30: the end of runs/slens_exact.sh, run by hand after both shards have stopped. Its orchestrator was stopped
# on day 1 because it deleted the halves even when an analysis failed (audit finding); the shard loops and deadline
# watchers kept running. This does the same steps, but the halves are deleted only once both merges, both split-half
# JSONs and the read-agreement text exist and the analyses exited 0.
# usage: bash base-model-welfare/runs/slens_finalize.sh >> base-model-welfare/runs/slens_exact.log 2>&1
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
L=$ROOT/lensfit
H=$ROOT/base-model-welfare/homeo
NAME=${NAME:-slens_exact}  # runs/slens_exact.sh exports it
log() { echo "=== $(date '+%F %T') $*"; }
if ps -eo args | command grep -q "^[^ ]*jlens-fit .*$NAME\.s[01]of2"; then log "a $NAME shard is still running; not finalizing"; exit 1; fi
rm -f "$L"/$NAME.s?of2*.tmp
for s in 0 1; do [ -f "$L/$NAME.s${s}of2.jlns" ] && [ -f "$L/$NAME.s${s}of2.mid.jlns" ] || { log "shard $s has no checkpoint; stopping"; exit 1; }; done
log "finalizing: $(command grep -o 'checkpoint at chunk [0-9]*' "$ROOT/base-model-welfare/runs/lensfit_mid/$NAME.s0.log" | tail -1), $(command grep -o 'checkpoint at chunk [0-9]*' "$ROOT/base-model-welfare/runs/lensfit_mid/$NAME.s1.log" | tail -1)"
ok=1
for site in "" ".mid"; do
  python3 "$H/jlns_splithalf.py" "$L/$NAME.s0of2$site.jlns" "$L/$NAME.s1of2$site.jlns" --json "$L/$NAME$site.splithalf.json" || ok=0
  python3 "$H/jlns_merge.py" "$L/$NAME$site.jlns" "$L/$NAME.s0of2$site.jlns" "$L/$NAME.s1of2$site.jlns" || ok=0
done
python3 "$H/lens_read_agreement.py" --s-halves "$L/$NAME.s0of2.mid.jlns" "$L/$NAME.s1of2.mid.jlns" > "$L/$NAME.read_agreement.txt" 2>&1 || ok=0
for f in $NAME.jlns $NAME.mid.jlns $NAME.splithalf.json $NAME.mid.splithalf.json $NAME.read_agreement.txt; do
  [ -s "$L/$f" ] || { log "missing or empty: $f"; ok=0; }
done
[ "$ok" = 1 ] || { log "something failed; the halves are kept"; exit 1; }
rm "$L"/$NAME.s0of2.jlns "$L"/$NAME.s1of2.jlns "$L"/$NAME.s0of2.mid.jlns "$L"/$NAME.s1of2.mid.jlns
log "all done"
