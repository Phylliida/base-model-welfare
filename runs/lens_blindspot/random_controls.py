#!/usr/bin/env python3
"""Each regulated-direction writer against 100 random size-matched neurons of its own block (2026-12-01): is the writer an
outlier, or the low end of a broad spread? (The first comparison used one control per writer; the user asked for 100.)

Per block L of the 9 writers (plan.json): the pool is the block's neurons whose + pole write size (act_top x |γ_post ⊙
W_down[:, n]|) is within 0.5-2x the writer's (widened to 0.33-3x if fewer than 100), minus the 183 regulation-family
neurons (top-3 writers at |cos| >= 0.2 of a regulated direction) and the writer; 100 are drawn (numpy seed 20261201).
Plus the writer and its earlier single control. For each neuron, its unit write û is injected after block L and one
first-order pass (torch.func.jvp, batched over 10 neurons with vmap; float32 forward of homeo/neuronlens/torch_glm.py) over
2 windows of 128 tokens gives, over positions 1..127:
  half_life:  blocks until what is left along û falls to 0.5 (NaN if never)
  along60:    what is left along û after block 60
  dh60:       the whole perturbation's size after block 60, |dh| / |û|
  out:        first-order KL per unit write², 1/2 Var_p(dz) at every 4th position from 16 (dz the logit change)
The writer's percentile among the 100 per metric goes to random_controls.json and the summary printed at the end, with
the per-block profiles (along: what is left along û after each later block; norm: |dh| / |û|) for the depth-profile figure
(plot_random.py). Blocks already in the json with profiles are skipped.

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/random_controls.py [--threads 48]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/homeo')
sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/runs/lens_blindspot')
from neuronlens import common as C  # noqa: E402
from neuronlens.torch_glm import GLM  # noqa: E402
from neuronlens.edges import act_tops  # noqa: E402
from exp_torch import windows  # noqa: E402
from depth_profile import family  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

OUT = C.ROOT / 'base-model-welfare' / 'runs' / 'lens_blindspot'
T, N_WIN, N_RAND, K = 128, 2, 100, 10
ROWS = torch.arange(16, T - 1, 4)
METRICS = ('half_life', 'along60', 'dh60', 'out')


def pick(L, J, act, fam, rng):
    f = C.N_FF
    wn = pq.read_table(C.neuron_table('reads', L), columns=['w_norm'])['w_norm'].to_numpy()[:f]
    size = act[L, :f].numpy() * wn
    excl = {n for (l, n) in fam if l == L} | {J}
    for lo, hi in ((0.5, 2.0), (1 / 3, 3.0), (0.25, 4.0)):
        pool = [n for n in np.nonzero((size >= lo * size[J]) & (size <= hi * size[J]))[0] if n not in excl]
        if len(pool) >= N_RAND:
            break
    return sorted(rng.choice(pool, size=min(N_RAND, len(pool)), replace=False).tolist()), (lo, hi), len(pool)


def metrics(m, base, L, U):
    """U [k, D] unit writes injected after block L; returns dict of [k] arrays averaged over the windows."""
    blocks = list(range(L + 1, C.N_LAYER))
    k = U.shape[0]
    along = np.zeros((k, len(blocks))); norm = np.zeros((k, len(blocks))); out = np.zeros(k)
    for b in base:
        h0 = b['h'][L]

        def f(x):
            hs = []
            h = x
            for mm in blocks:
                h = m.block(mm, h)
                hs.append(h)
            z = m.head(h, ROWS)
            return (torch.stack(hs) if hs else h[None, :0]), z

        def tangent(u):
            return torch.func.jvp(f, (h0,), (u.expand_as(h0),))[1]
        dh, dz = torch.func.vmap(tangent)(U)
        with torch.no_grad():
            if blocks:
                along += torch.einsum('kmtd,kd->km', dh[:, :, 1:], U).numpy() / (T - 1) / len(base)
                norm += dh[:, :, 1:].norm(dim=-1).mean(-1).numpy() / len(base)
            p = b['z'].softmax(-1)
            dzc = dz - (p[None] * dz).sum(-1, keepdim=True)
            out += (0.5 * (p[None] * dzc.pow(2)).sum(-1).mean(-1)).numpy() / len(base)
    hl = np.full(k, np.nan)
    for i in range(k):
        idx = np.nonzero(along[i] <= 0.5)[0]
        if len(idx):
            hl[i] = blocks[idx[0]] - L
    return dict(half_life=hl, along60=along[:, -1] if blocks else np.ones(k), dh60=norm[:, -1] if blocks else np.ones(k), out=out,
                along=along, norm=norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=48)
    a = ap.parse_args()
    plan = json.load(open(OUT / 'plan.json'))
    writers = {p['layer']: p['neuron'] for p in plan if p['role'] == 'writer'}
    old_ctrl = {p['layer']: p['neuron'] for p in plan if p['role'] == 'control'}
    fam = family()
    act = act_tops()
    rng = np.random.default_rng(20261201)
    sets = {}
    for L in sorted(writers):
        rand, rng_win, n_pool = pick(L, writers[L], act, fam, rng)
        sets[L] = dict(random=rand, window=rng_win, pool=n_pool)
        print(f'L{L}: {len(rand)} random of a pool of {n_pool} (write size {rng_win[0]:.2f}-{rng_win[1]:.1f}x the writer\'s)', flush=True)
    t0 = time.time()
    m = GLM(threads=a.threads)
    print(f'weights loaded in {time.time() - t0:.0f}s', flush=True)
    base = []
    with torch.no_grad():
        for w in windows()[:N_WIN]:
            w = w[:T]
            hs = m.run(m.embed(w), 0, C.N_LAYER, keep=set(writers))
            base.append({'h': {L: hs[L] for L in writers}, 'z': m.head(hs[C.N_LAYER], ROWS)})
    res_path = OUT / 'random_controls.json'
    res = json.load(open(res_path)) if res_path.exists() else {}
    for L in sorted(writers):
        if 'along' in res.get(str(L), {}):
            continue
        neurons = [writers[L], old_ctrl[L]] + sets[L]['random']
        W = C.mlp(L)['write']
        allm = {key: [] for key in METRICS + ('along', 'norm')}
        for i in range(0, len(neurons), K):
            idx = neurons[i:i + K]
            U = W[:, idx].T.contiguous()
            U = U / U.norm(dim=1, keepdim=True)
            mt = metrics(m, base, L, U)
            for key in allm:
                allm[key] += mt[key].tolist()
            print(f'{time.strftime("%H:%M:%S")} L{L}: {min(i + K, len(neurons))}/{len(neurons)} neurons ({time.time() - t0:.0f}s)', flush=True)
        r = dict(writer=writers[L], control=old_ctrl[L], random=sets[L]['random'], pool=sets[L]['pool'], window=sets[L]['window'],
                 blocks=list(range(L + 1, C.N_LAYER)), **{key: v for key, v in allm.items()})
        rnd = {key: np.array(allm[key][2:], dtype=float) for key in METRICS}
        pct = {}
        for key in METRICS:
            x, w_ = rnd[key], allm[key][0]
            ok = ~np.isnan(x)
            if key == 'half_life':  # NaN = never halves = slowest; the writer's percentile among them by speed
                xs = np.where(ok, x, np.inf); ww = np.inf if w_ is None or np.isnan(w_) else w_
                pct[key] = float((xs < ww).mean() * 100)
            else:
                pct[key] = float((x[ok] < w_).mean() * 100)
        r['writer_percentile'] = pct
        res[str(L)] = r
        tmp = res_path.with_suffix('.json.tmp')
        json.dump(res, open(tmp, 'w'), indent=1)
        os.replace(tmp, res_path)
    print('\nblock | writer vs 100 random size-matched neurons: value (percentile among them) | random median [10th-90th]')
    for L in sorted(writers):
        r = res[str(L)]
        line = f'  L{L}'
        for key in ('half_life', 'along60', 'dh60', 'out'):
            x = np.array(r[key][2:], dtype=float)
            q = np.nanpercentile(x, [10, 50, 90]) if np.any(~np.isnan(x)) else [np.nan] * 3
            line += f' | {key} {r[key][0]:.3g} ({r["writer_percentile"][key]:.0f}%) [{q[1]:.3g}: {q[0]:.3g}-{q[2]:.3g}]'
        print(line)


if __name__ == '__main__':
    main()
