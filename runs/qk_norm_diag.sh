#!/usr/bin/env bash
# 2026-12-08: does the q/k norm rule (jlens-fit --qk-norm-true, neuron-lens 0e2b6c8: queries and keys take the
# pre-attention norm's true derivative, values keep the LN rule) tame the S-lens's heavy-tailed windows?
#  1. checks (GPU0): S tangent vs R backward transpose with the new rule (targets 1, 20, 59; MLP input at 30), the old
#     rule at 20 for the baseline error, on a typical window and on the worst monster; the batched R adjoint vs autodiff
#  2. per-window Jacobian norms (--window-norms, 8 random --xpos probes per window, seed 7: the same probes under both
#     rules) on the 59 S monster windows + the first 400 of the shuffled kept windows: old rule on GPU1 (from the
#     start), new rule on GPU0 (after the checks)
#  3. summary: per block median / p99 / max, E|K_w|^2 / median^2, top-1% share of sum |K_w|^2, for the random windows
#     alone and with the monsters; each monster's new / old norm
# Windows come from lensfit/mixed_ids_off512.bin (data/mixed_ids.bin from token 512: original window w = its chunk
# w - 4), since the models disk may not be mounted. Output: runs/qk_norm_diag/.
# usage: nohup bash base-model-welfare/runs/qk_norm_diag.sh >> base-model-welfare/runs/qk_norm_diag/run.log 2>&1 &
set -uo pipefail
ROOT=/home/bepis/prog/llm-tests
D=$ROOT/base-model-welfare/runs/qk_norm_diag
M=${MODEL:-$ROOT/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf}
BIN=$ROOT/llama.cpp/build-avx2/bin/jlens-fit
W=$D/windows.bin
mkdir -p "$D"
cd "$ROOT"
log() { echo "=== $(date '+%F %T') $*"; }
[ -f "$M" ] || { log "model not found: $M"; exit 1; }
pgrep -f "jlens-fit" > /dev/null && { log "a jlens-fit is running; refusing"; exit 1; }

log "building the window file"
python3 -I - "$D" <<'EOF' || { echo "window file build failed"; exit 1; }
import sys, numpy as np
D = sys.argv[1]
root = '/home/bepis/prog/llm-tests'
off = np.fromfile(f'{root}/lensfit/mixed_ids_off512.bin', dtype='<i4')
def window(w):
    assert w >= 4, w
    a = off[128 * (w - 4): 128 * (w - 3)]
    assert len(a) == 128
    return a
# the monster rule of lensfit/slens_windows.txt: max over blocks 2-60 of |K_w| / median >= 10 (old window norms)
rows = {}
for s in (0, 1):
    for line in open(f'{root}/base-model-welfare/runs/lens_diag/window_norms_S.s{s}.tsv'):
        v = line.split()
        rows[int(v[0])] = np.array(v[1:], dtype=float)
ws = sorted(rows)
K = np.stack([rows[w] for w in ws])
ratio = (K[:, 2:61] / np.median(K[:, 2:61], axis=0)).max(axis=1)
monsters = [w for w, r in zip(ws, ratio) if r >= 10]
kept = [int(l) for l in open(f'{root}/lensfit/slens_windows.txt') if not l.startswith('#') and l.strip()]
rand = kept[:400]  # the shuffled kept windows: a uniform sample
assert len(monsters) == 59, len(monsters)
assert not set(monsters) & set(rand)
order = rand + monsters  # chunk 0 (a typical window) is what --tangent-check reads
np.concatenate([window(w) for w in order]).astype('<i4').tofile(f'{D}/windows.bin')
with open(f'{D}/windows.txt', 'w') as f:
    f.write('# chunk -> original window of data/mixed_ids.bin, kind (r: random kept, m: S monster)\n')
    for c, w in enumerate(order):
        f.write(f'{c}\t{w}\t{"r" if c < len(rand) else "m"}\n')
worst = monsters[int(np.argmax([ratio[ws.index(w)] for w in monsters]))]
window(worst).astype('<i4').tofile(f'{D}/worst_monster.bin')
print(f'{len(rand)} random + {len(monsters)} monsters; worst monster window {worst}')
EOF

echo "$(date +%F),lens-diagnostic,\"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf\",\"none (informational): unperturbed teacher-forced forward passes plus forward-mode tangents and R-lens backward passes over rollout text; no steering, no generation\",0.000,0,459,\"n/a\",0.000,\"q/k norm rule diagnostic: S vs R transpose checks and per-window S Jacobian norms under the old and the --qk-norm-true rules on 459 windows\"" >> "$ROOT/base-model-welfare/logs/welfare_log.csv"

wn() { # gpu rule-flag out
  CUDA_VISIBLE_DEVICES=$1 "$BIN" -m "$M" --tokens-file "$W" --chunk-len 128 --xpos --skip-first 16 --slens $2 \
    --dim-batch 8 --seed 7 --window-norms "$3" > "$3.log" 2>&1
}
log "old-rule window norms on GPU1 (background)"
rm -f "$D"/wn_old.tsv "$D"/wn_new.tsv "$D"/chk_*.log "$D"/summary.txt
wn 1 "" "$D/wn_old.tsv" & p_old=$!

log "checks on GPU0"
n_chk=0
chk() { # label token-file args...: full output in chk_<n>.log, the result lines in checks.txt
  local lab=$1 tf=$2; shift 2
  n_chk=$((n_chk + 1))
  echo "--- $lab (chk_$n_chk.log)"
  CUDA_VISIBLE_DEVICES=0 "$BIN" -m "$M" --tokens-file "$tf" --chunk-len 128 --n-chunks 1 --skip-first 16 "$@" \
    > "$D/chk_$n_chk.log" 2>&1 || echo "FAILED: exit $?"
  command grep -E "relative operator|batched path|linearity|worst relative|qk-norm|jlens-fit: [a-z-]|rror|failed|abort" "$D/chk_$n_chk.log" \
    | command grep -v -E "^  pair|jlens-fit: (tangent graph|dt compute|compute buffer|[0-9]+ tokens from|--qk-norm-true:)"
}
{
  for L in 1 20 59; do chk "S vs R, new rule, block $L, typical window" "$W" --slens --qk-norm-true --tangent-check --target-layer $L --dim-batch 4; done
  chk "S vs R, new rule, block 30 MLP input, typical window" "$W" --slens --qk-norm-true --tangent-check --target-layer 30 --mid --dim-batch 1
  chk "S vs R, old rule, block 20, typical window (baseline)" "$W" --slens --tangent-check --target-layer 20 --dim-batch 1
  chk "S vs R, new rule, block 20, worst monster" "$D/worst_monster.bin" --slens --qk-norm-true --tangent-check --target-layer 20 --dim-batch 1
  chk "S vs R, old rule, block 20, worst monster (baseline)" "$D/worst_monster.bin" --slens --tangent-check --target-layer 20 --dim-batch 1
  chk "batched R adjoint vs autodiff, new rule, target 59 + MLP inputs" "$W" --lrp --qk-norm-true --xpos --adjoint-check --target-layer 59 --mid
} > "$D/checks.txt" 2>&1
log "checks done:"; cat "$D/checks.txt"

# gate: every new-rule transpose check < 5e-3 relative operator error, the adjoint check < 5e-3 (F16 adjoint: <1e-3 historically; a missing rule is 7-23%), no failed check
if python3 -I - "$D/checks.txt" <<'EOF'
import re, sys
txt = open(sys.argv[1]).read()
bad = []
if 'FAILED' in txt: bad.append('a check failed')
for sec in txt.split('--- ')[1:]:
    head = sec.splitlines()[0]
    ops = [float(x) for x in re.findall(r'relative operator error \(rms over \d+ random pairs\) ([0-9.e+-]+)', sec)]
    adj = [float(x) for x in re.findall(r'worst relative difference ([0-9.e+-]+)', sec)]
    if 'new rule' in head and 'S vs R' in head and (not ops or max(ops) > 5e-3): bad.append(f'{head}: {ops}')
    if 'adjoint' in head and (not adj or max(adj) > 5e-3): bad.append(f'{head}: {adj}')
print('gate:', 'PASS' if not bad else 'FAIL ' + '; '.join(bad))
sys.exit(1 if bad else 0)
EOF
then
  log "new-rule window norms on GPU0"
  wn 0 "--qk-norm-true" "$D/wn_new.tsv"; r_new=$?
else
  log "checks did not pass: no new-rule window norms (the old-rule run on GPU1 finishes on its own)"
  r_new=1
fi
wait $p_old; r_old=$?
log "window norms done (exit old $r_old, new $r_new): $(wc -l < "$D/wn_old.tsv") / $(wc -l < "$D/wn_new.tsv") windows"

if [ ! -s "$D/wn_old.tsv" ] || [ ! -s "$D/wn_new.tsv" ]; then log "missing window norms: no summary"; log "stopped"; exit 1; fi
python3 -I - "$D" > "$D/summary.txt" 2>&1 <<'EOF'
import sys, numpy as np
D = sys.argv[1]
kind = {int(l.split()[0]): l.split()[2] for l in open(f'{D}/windows.txt') if not l.startswith('#')}
orig = {int(l.split()[0]): int(l.split()[1]) for l in open(f'{D}/windows.txt') if not l.startswith('#')}
def load(p):
    r = {}
    for line in open(p):
        v = line.split()
        r[int(v[0])] = np.array(v[1:], dtype=float)
    return r
old, new = load(f'{D}/wn_old.tsv'), load(f'{D}/wn_new.tsv')
cs = sorted(set(old) & set(new))
O = np.stack([old[c] for c in cs]); N = np.stack([new[c] for c in cs])
m = np.array([kind[c] == 'm' for c in cs])
print(f'{len(cs)} windows ({(~m).sum()} random, {m.sum()} monsters); |K_w| / n_valid per block, 8 probes per window, same probes under both rules')
def stats(X):
    med = np.median(X, axis=0)
    e2 = (X ** 2).mean(axis=0) / med ** 2
    s = np.sort(X ** 2, axis=0)[::-1]
    k = max(1, int(round(0.01 * len(X))))
    top = s[:k].sum(axis=0) / s.sum(axis=0)
    return med, np.percentile(X, 99, axis=0), X.max(axis=0), e2, top
blocks = [0, 1, 2, 5, 10, 20, 30, 40, 50, 55, 60]
for lab, sel in (('random windows only', ~m), ('random + monsters', np.ones_like(m))):
    print(f'\n{lab}: rule | median  p99  max | E|K|^2/median^2 | top-1% share of sum |K|^2')
    so, sn = stats(O[sel]), stats(N[sel])
    for b in blocks:
        print(f'  block {b:2d}  old {so[0][b]:9.3g} {so[1][b]:9.3g} {so[2][b]:9.3g} | {so[3][b]:8.2f} | {so[4][b]:.2f}'
              f'    new {sn[0][b]:9.3g} {sn[1][b]:9.3g} {sn[2][b]:9.3g} | {sn[3][b]:8.2f} | {sn[4][b]:.2f}')
r = N / O
print('\nper-window new / old norm, median (p10-p90) over windows:')
for b in blocks:
    print(f'  block {b:2d}  random {np.median(r[~m, b]):.3f} ({np.percentile(r[~m, b], 10):.3f}-{np.percentile(r[~m, b], 90):.3f})'
          f'   monsters {np.median(r[m, b]):.3f} ({np.percentile(r[m, b], 10):.3f}-{np.percentile(r[m, b], 90):.3f})')
medO, medN = np.median(O[~m], axis=0), np.median(N[~m], axis=0)
sO = (O[:, 2:61] / medO[2:61]).max(axis=1); sN = (N[:, 2:61] / medN[2:61]).max(axis=1)
print(f'\nmonster rule (max over blocks 2-60 of |K_w| / random-window median >= 10): old {int((sO >= 10).sum())}, new {int((sN >= 10).sum())} of {len(cs)} windows')
print('each monster, window: old max ratio -> new max ratio')
for i in np.where(m)[0][np.argsort(-sO[m])]:
    print(f'  {orig[cs[i]]:5d}: {sO[i]:9.1f} -> {sN[i]:9.1f}')
EOF
r_sum=$?
log "summary (exit $r_sum):"; cat "$D/summary.txt"
log "all done"
