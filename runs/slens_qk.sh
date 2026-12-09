#!/usr/bin/env bash
# 2026-12-08: the exact S-lens under the q/k norm rule (jlens-fit --qk-norm-true; runs/qk_norm_diag/summary.txt: the
# rule removes the heavy per-window tail of ordinary windows and 40 of the 59 old monsters).
#  1. per-window S Jacobian norms under the new rule (8 random --xpos probes, seed 7) for the 3,482 kept windows that
#     runs/qk_norm_diag didn't measure (lensfit/slens_windows.bin chunks 400-3881), both GPUs; with the diagnostic's
#     459 that is all 3,941 grid windows of data/mixed_ids.bin
#  2. the monster rule of 11-30, re-derived under the new rule: max over blocks 2-60 of |K_w| / median >= 10 (median over
#     all 3,941 windows) -> lensfit/slens_qk_monsters.txt
#  3. lensfit/slens_qk_windows.{bin,txt}: every other window, shuffled (numpy default_rng(20261208)), so any prefix is a
#     uniform sample and the shards are random halves
#  4. the exact fit: runs/slens_exact.sh with NAME=slens_qk, EXTRA=--qk-norm-true (both sites, basis probing, both GPUs,
#     open-ended until lensfit/slens_qk.deadline holds an absolute time; then slens_finalize.sh, gated)
# Tokens: kept windows from lensfit/slens_windows.bin, the old monsters from lensfit/mixed_ids_off512.bin (window w =
# its chunk w - 4), so the models disk need not be mounted.
# usage: nohup bash base-model-welfare/runs/slens_qk.sh >> base-model-welfare/runs/slens_qk.log 2>&1 &
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
L=$ROOT/lensfit
R=$ROOT/base-model-welfare/runs
D=$R/slens_qk_wn
Q=$R/qk_norm_diag
MODEL=${MODEL:-$ROOT/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf}
BIN=$ROOT/llama.cpp/build-avx2/bin/jlens-fit
mkdir -p "$D"
cd "$ROOT"
log() { echo "=== $(date '+%F %T') $*"; }
[ -f "$MODEL" ] || { log "model not found: $MODEL"; exit 1; }
pgrep -x jlens-fit > /dev/null && { log "a jlens-fit is running; refusing"; exit 1; }
[ -s "$Q/wn_new.tsv" ] && [ "$(wc -l < "$Q/wn_new.tsv")" = 459 ] || { log "runs/qk_norm_diag/wn_new.tsv incomplete"; exit 1; }
[ -e "$L/slens_qk.s0of2.jlns" ] && { log "lensfit/slens_qk.s0of2.jlns exists: resume with slens_exact.sh directly"; exit 1; }

if [ "$(cat "$D"/wn.s*.tsv 2>/dev/null | wc -l)" != 3482 ]; then
  log "1. new-rule window norms, kept windows 400-3881 of lensfit/slens_windows.bin, both GPUs"
  echo "$(date +%F),lens-diagnostic,\"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf\",\"none (informational): unperturbed teacher-forced forward passes plus forward-mode tangents over rollout text; no steering, no generation\",0.000,0,3482,\"n/a\",0.000,\"per-window S Jacobian norms under --qk-norm-true for the monster list of the new exact S fit\"" >> "$ROOT/base-model-welfare/logs/welfare_log.csv"
  rm -f "$D"/wn.s*.tsv
  for s in 0 1; do
    CUDA_VISIBLE_DEVICES=$s "$BIN" -m "$MODEL" --tokens-file "$L/slens_windows.bin" --chunk-len 128 --xpos --skip-first 16 \
      --slens --qk-norm-true --dim-batch 8 --seed 7 --start-chunk 400 --n-chunks 3882 --shard $s/2 \
      --window-norms "$D/wn.s$s.tsv" > "$D/wn.s$s.log" 2>&1 &
  done
  wait
  n=$(cat "$D"/wn.s*.tsv | wc -l)
  [ "$n" = 3482 ] || { log "window norms incomplete ($n of 3482); stopping"; exit 1; }
fi
log "   window norms: $(cat "$D"/wn.s*.tsv | wc -l) + 459 windows"

log "2-3. monster list and the fit's windows file"
python3 -I - <<'EOF' || { log "window file build failed"; exit 1; }
import numpy as np
root = '/home/bepis/prog/llm-tests'
L, Q, D = f'{root}/lensfit', f'{root}/base-model-welfare/runs/qk_norm_diag', f'{root}/base-model-welfare/runs/slens_qk_wn'
kept = [int(l) for l in open(f'{L}/slens_windows.txt') if not l.startswith('#') and l.strip()]
assert len(kept) == 3882
norms = {}
def add(w, v):
    assert w not in norms, w
    assert len(v) == 61
    norms[w] = v
diag = {int(l.split()[0]): int(l.split()[1]) for l in open(f'{Q}/windows.txt') if not l.startswith('#')}
for line in open(f'{Q}/wn_new.tsv'):
    v = line.split()
    add(diag[int(v[0])], np.array(v[1:], dtype=float))
for s in (0, 1):
    for line in open(f'{D}/wn.s{s}.tsv'):
        v = line.split()
        add(kept[int(v[0])], np.array(v[1:], dtype=float))
ws = sorted(norms)
assert ws == list(range(3941)), (len(ws), ws[:5], ws[-5:])
K = np.stack([norms[w] for w in ws])
assert np.isfinite(K).all()
med = np.median(K, axis=0)
ratio = (K[:, 2:61] / med[2:61]).max(axis=1)
monsters = [w for w, r in zip(ws, ratio) if r >= 10]
old = set(range(3941)) - set(kept)
with open(f'{L}/slens_qk_monsters.txt', 'w') as f:
    f.write('# S monster windows under --qk-norm-true (2026-12-08): max over blocks 2-60 of |K_w| / median >= 10, 8 probes a\n'
            '# window (runs/qk_norm_diag + runs/slens_qk_wn); window, max ratio, old monster (11-30 list)\n')
    for w in sorted(monsters, key=lambda w: -ratio[w]):
        f.write(f'{w}\t{ratio[w]:.1f}\t{"yes" if w in old else "no"}\n')
fit = [w for w in ws if w not in set(monsters)]
rng = np.random.default_rng(20261208)
fit = [fit[i] for i in rng.permutation(len(fit))]
off = np.fromfile(f'{L}/mixed_ids_off512.bin', dtype='<i4')
sw = np.fromfile(f'{L}/slens_windows.bin', dtype='<i4').reshape(-1, 128)
pos = {w: k for k, w in enumerate(kept)}
def tokens(w):
    if w in pos: return sw[pos[w]]
    a = off[128 * (w - 4): 128 * (w - 3)]
    assert w >= 4 and len(a) == 128
    return a
np.stack([tokens(w) for w in fit]).astype('<i4').tofile(f'{L}/slens_qk_windows.bin')
with open(f'{L}/slens_qk_windows.txt', 'w') as f:
    f.write(f'# S-lens exact fit windows under --qk-norm-true (2026-12-08): the 128-token grid windows w of data/mixed_ids.bin\n'
            f'# (tokens 128w..128w+127) minus the {len(monsters)} monsters of lensfit/slens_qk_monsters.txt, shuffled\n'
            f'# (numpy default_rng(20261208)). Line k = chunk k of lensfit/slens_qk_windows.bin.\n')
    f.write(''.join(f'{w}\n' for w in fit))
print(f'{len(monsters)} monsters ({len(set(monsters) & old)} of the old 59, {len(set(monsters) - old)} new); '
      f'{len(fit)} fit windows; median |K| at blocks 2/40/60: {med[2]:.0f} / {med[40]:.0f} / {med[60]:.0f}')
open(f'{L}/slens_qk.n', 'w').write(f'{len(fit)}\n')
EOF
N=$(cat "$L/slens_qk.n")
log "   $N fit windows; monsters in lensfit/slens_qk_monsters.txt"

free=$(df --output=avail -BG "$L" | tail -1 | tr -dc 0-9)
[ "$free" -ge 80 ] || { log "only ${free} GB free on the lens disk (the shards peak at ~74 GB); not starting the fit"; exit 1; }
log "4. the exact fit (runs/slens_exact.sh, NAME=slens_qk; ${free} GB free)"
NAME=slens_qk TOK=$L/slens_qk_windows.bin N=$N EXTRA=--qk-norm-true MODEL=$MODEL \
  DESC="exact trimmed S-lens under --qk-norm-true (both sites): up to $N windows of lensfit/slens_qk_windows.bin (data/mixed_ids.bin minus the new-rule monsters), open-ended until the deadline the user picks" \
  bash "$R/slens_exact.sh"
