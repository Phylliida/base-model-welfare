#!/usr/bin/env python3
"""Figure for wiki 14: each writer against 100 random size-matched neurons of its block (random_controls.json), for
half-life along the write, whole perturbation size at block 60 and output effect per unit write². Writes
base-model-wiki/figures/14-random-controls.svg.

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/plot_random.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = '/home/bepis/prog/llm-tests/'
R = json.load(open(ROOT + 'base-model-welfare/runs/lens_blindspot/random_controls.json'))
FAMILY = {29: 'sentence position', 30: 'sentence position', 35: 'proper names', 37: 'proper names', 39: 'proper names',
          51: 'late predictability', 54: 'late predictability', 55: 'late predictability', 60: 'L60'}
COLOR = {'sentence position': '#2a6f97', 'proper names': '#b5651d', 'late predictability': '#6a4c93', 'L60': '#2d6a4f'}
SHORT = {'sentence position': 'sent. position', 'proper names': 'proper names', 'late predictability': 'late predict.',
         'L60': 'final block'}
NEVER = 12  # where "never halves" is drawn on the half-life panel

layers = sorted(int(L) for L in R)
rng = np.random.default_rng(0)
panels = (('half_life', 'half-life along the write (blocks)', False, [L for L in layers if L != 60]),
          ('dh60', 'whole perturbation at block 60 (× injected)', True, [L for L in layers if L != 60]),
          ('out', 'output effect per unit write² (first-order KL)', True, layers))
fig, axes = plt.subplots(3, 1, figsize=(10, 10.5))
fig.patch.set_facecolor('white')
for ax, (key, ylabel, log, Ls) in zip(axes, panels):
    for x, L in enumerate(Ls):
        v = np.array(R[str(L)][key], dtype=float)
        if key == 'half_life':
            v = np.where(np.isnan(v), NEVER, v)
            jit = rng.uniform(-0.25, 0.25, len(v) - 2)
            ys = v[2:] + rng.uniform(-0.25, 0.25, len(v) - 2)  # integers, jittered so ties show
        else:
            jit = rng.uniform(-0.25, 0.25, len(v) - 2)
            ys = v[2:]
        ax.scatter(x + jit, ys, s=9, color='#9a9a9a', alpha=0.6, lw=0, label='100 random size-matched' if x == 0 else None)
        ax.scatter([x + 0.33], [v[1]], s=40, marker='D', facecolor='none', edgecolor='#555555', lw=1.2,
                   label='earlier single control' if x == 0 else None)
        fam = FAMILY[L]
        ax.scatter([x], [v[0]], s=90, marker='*', color=COLOR[fam], zorder=5, label='writer' if x == 0 else None)
    ax.set_xticks(range(len(Ls)))
    ax.set_xticklabels([f'L{L}:{R[str(L)]["writer"]}\n{SHORT[FAMILY[L]]}' for L in Ls], fontsize=8)
    for t, L in zip(ax.get_xticklabels(), Ls):
        t.set_color(COLOR[FAMILY[L]])
    ax.set_ylabel(ylabel, fontsize=9)
    if log:
        ax.set_yscale('log')
    if key == 'half_life':
        ax.set_yticks([1, 2, 4, 6, 8, 10, NEVER])
        ax.set_yticklabels(['1', '2', '4', '6', '8', '10', 'never'])
        ax.set_ylim(0, NEVER + 1)
    ax.grid(axis='y', color='#eeeeee')
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(fontsize=8, frameon=False, loc='upper left', ncol=3)
axes[0].set_title('Writers against 100 random neurons of the same block and write size',
                  fontsize=10)
fig.tight_layout()
plt.rcParams['svg.fonttype'] = 'none'
fig.savefig(ROOT + 'base-model-wiki/figures/14-random-controls.svg')
fig.savefig('/tmp/claude-1000/-home-bepis-prog-llm-tests/dee744ce-632c-4a4c-a07e-e4db44d1fe50/scratchpad/14-random-controls.png', dpi=80)
print('wrote figures/14-random-controls.svg')
