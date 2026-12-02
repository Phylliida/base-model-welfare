#!/usr/bin/env python3
"""Figure for wiki 14: what is left of each write along its own direction after each later block (depth_profile.json),
writer vs its size-matched control, one panel per pair. Writes base-model-wiki/figures/14-depth-profiles.svg.

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/plot_depth.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = '/home/bepis/prog/llm-tests/'
R = json.load(open(ROOT + 'base-model-welfare/runs/lens_blindspot/depth_profile.json'))
FAMILY = {29: 'sentence position', 30: 'sentence position', 35: 'proper names', 37: 'proper names', 39: 'proper names',
          51: 'late predictability', 54: 'late predictability', 55: 'late predictability'}
COLOR = {'sentence position': '#2a6f97', 'proper names': '#b5651d', 'late predictability': '#6a4c93'}

pairs = {}
for r in R:
    pairs.setdefault(r['layer'], {})[r['role']] = r
layers = sorted(pairs)
fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey=True)
fig.patch.set_facecolor('white')
for ax, L in zip(axes.flat, layers):
    w, c = pairs[L]['writer'], pairs[L]['control']
    fam = FAMILY[L]
    for r, style, col, lab in ((w, '-', COLOR[fam], f"writer L{L}:{w['neuron']}"), (c, '--', '#7a7a7a', f"control L{L}:{c['neuron']}")):
        x = [L] + r['blocks']
        y = [1.0] + r['along']
        ax.plot(x, y, style, color=col, lw=2, label=lab)
    ax.axhline(0, color='#bbbbbb', lw=0.8)
    ax.axhline(0.5, color='#dddddd', lw=0.8, ls=':')
    ax.set_xlim(L, 60)
    ax.set_ylim(-0.1, 1.15)
    ax.set_title(f'L{L} · {fam}', fontsize=10, color=COLOR[fam])
    ax.legend(fontsize=7.5, frameon=False, loc='upper right' if L < 50 else 'lower left')
    ax.tick_params(labelsize=8)
    ax.set_facecolor('white')
for ax in axes[1]:
    ax.set_xlabel('block', fontsize=9)
for ax in axes[:, 0]:
    ax.set_ylabel('left along the write', fontsize=9)
fig.suptitle('Regulated-direction writes are erased within 1-4 blocks; size-matched ordinary writes fade slowly or persist\n'
             '(first-order perturbation projected on the injected write, float32 forward, 4 windows)', fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.93))
out = ROOT + 'base-model-wiki/figures/14-depth-profiles.svg'
import os  # noqa: E402
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, format='svg', facecolor='white')
print('wrote', out)
