#!/usr/bin/env python3
"""Directions for the targeted predictability-homeostat test (2026-12-01): is L59.pushback.1, the one solid pushback
direction whose only natural-text correlate is next-token entropy (held-out kappa 0.23), a predictability homeostat?

Writes basis.f32 ([K][n_embd], orthonormal rows, for homeo-ident --probe-rows) and basis.json (names, cosines before
orthogonalization), from probes/directions/score/probe_dirs.f32 (rows oriented to their family's pole; for
predictability +u is "less predictable"):
  0 L59.pushback.0  the break thermostat, the strongest L59 pushback (positive control for kappa)
  1 L59.pushback.1  the target: entropy only (r +0.28), held-out kappa 0.23
  2 L59.pushback.2  entropy + sentence ends, held-out kappa 0.14
  3 L59.amplify.1   amplified predictability (kappa -0.25): should amplify
  4-11              random directions (numpy seed 20261201), the baseline
Gram-Schmidt in this order, so the named directions change only by their (printed) overlaps with earlier rows.
Also checks that the prefix windows run.sh uses are fresh: none within 64 tokens of a window of the probing runs that
found these directions (runs/score/{sweep,screen}_offsets.txt, the ident / validate windows 500000 + i * 100003).

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/predict_homeo/make_basis.py
"""
import json
import os

import torch  # noqa: F401  (torch first: it loads the libz numpy needs on this machine)
import numpy as np  # noqa: E402

ROOT = '/home/bepis/prog/llm-tests/'
D = ROOT + 'base-model-welfare/runs/predict_homeo/'
NAMED = ['L59.pushback.0', 'L59.pushback.1', 'L59.pushback.2', 'L59.amplify.1']
N_RAND = 8
OFFSET, STRIDE, N_PREFIX, PLEN = 600997, 63001, 128, 256  # must match run.sh


def main():
    meta = json.load(open(ROOT + 'base-model-welfare/probes/directions/score/probe_dirs.json'))
    names, n = meta['names'], meta['n_embd']
    P = np.fromfile(ROOT + 'base-model-welfare/probes/directions/score/probe_dirs.f32', dtype=np.float32).reshape(len(names), n)
    rows = [P[names.index(x)].astype(np.float64) for x in NAMED]
    rng = np.random.default_rng(20261201)
    rows += [rng.standard_normal(n) for _ in range(N_RAND)]
    labels = NAMED + [f'random.{i}' for i in range(N_RAND)]
    raw = np.stack([r / np.linalg.norm(r) for r in rows])
    cos = raw @ raw.T
    Q = []
    for r in raw:
        v = r.copy()
        for q in Q:
            v -= (v @ q) * q
        Q.append(v / np.linalg.norm(v))
    Q = np.stack(Q)
    kept = [float(raw[i] @ Q[i]) for i in range(len(Q))]
    assert np.abs(Q @ Q.T - np.eye(len(Q))).max() < 1e-6
    Q.astype(np.float32).tofile(D + 'basis.f32')
    dirs = {x['name']: x for x in meta['directions']}
    info = {'rows': labels, 'k': len(labels), 'layer': 59, 'source': 'probes/directions/score/probe_dirs.f32',
            'cos_before_orthogonalization': np.round(cos, 4).tolist(), 'cos_with_original_row': kept,
            'kappa_heldout': {x: dirs[x]['heldout'] for x in NAMED}, 'family': {x: dirs[x]['family_label'] for x in NAMED},
            'reading_plus': {x: dirs[x]['high'] for x in NAMED},
            'prefixes': {'offset': OFFSET, 'stride': STRIDE, 'n': N_PREFIX, 'len': PLEN}}
    json.dump(info, open(D + 'basis.json', 'w'), indent=1)
    print('rows:', labels)
    print('largest |cos| between named rows before orthogonalization:', f'{np.abs(cos[:4, :4] - np.eye(4)).max():.4f}')
    print('cos of each orthogonalized row with its original:', ' '.join(f'{x:.4f}' for x in kept))

    # fresh prefixes
    used = []
    for f in ('sweep_offsets.txt', 'screen_offsets.txt'):
        used += [int(x) for x in open(ROOT + 'base-model-welfare/runs/score/' + f).read().split()]
    used += [500000 + i * 100003 for i in range(32)]
    used = np.array(sorted(used))
    n_tok = os.path.getsize('/mnt/models/jlens/fineweb_ids.bin') // 4
    mine = OFFSET + STRIDE * np.arange(N_PREFIX)
    assert mine[-1] + PLEN <= n_tok, 'windows run past the token file'
    gap = np.abs(mine[:, None] - used[None, :]).min()
    print(f'prefix windows: {N_PREFIX} at {OFFSET} + i * {STRIDE}; closest earlier probing window start {gap} tokens away '
          f'(need > {PLEN + 64})')
    assert gap > PLEN + 64, 'prefix windows overlap the probing runs'


if __name__ == '__main__':
    main()
