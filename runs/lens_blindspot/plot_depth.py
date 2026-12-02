#!/usr/bin/env python3
"""Figure for wiki 14: what is left of each write along its own direction after each later block (depth_profile.json),
writer vs its size-matched control, one panel per pair. Writes base-model-wiki/figures/14-depth-profiles.svg.

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/plot_depth.py
"""
import json
import os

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


def figure(key, ylabel, ylim, title, out_name, ref=None):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey=True)
    fig.patch.set_facecolor('white')
    for ax, L in zip(axes.flat, layers):
        w, c = pairs[L]['writer'], pairs[L]['control']
        fam = FAMILY[L]
        for r, style, col, lab in ((w, '-', COLOR[fam], f"writer L{L}:{w['neuron']}"), (c, '--', '#7a7a7a', f"control L{L}:{c['neuron']}")):
            ax.plot([L] + r['blocks'], [1.0] + r[key], style, color=col, lw=2, label=lab)
        if ref is not None:
            ax.axhline(ref, color='#cccccc', lw=0.8)
        ax.axhline(0, color='#bbbbbb', lw=0.8)
        ax.set_xlim(L, 60)
        ax.set_ylim(*ylim)
        ax.set_title(f'L{L} · {fam}', fontsize=10, color=COLOR[fam])
        ax.legend(fontsize=7.5, frameon=False, loc='upper right' if (L < 50) == (key == 'along') else 'upper left')
        ax.tick_params(labelsize=8)
        ax.set_facecolor('white')
    for ax in axes[1]:
        ax.set_xlabel('block', fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=9)
    fig.suptitle(title, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT + 'base-model-wiki/figures/' + out_name
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, format='svg', facecolor='white')
    plt.close(fig)
    print('wrote', out)


figure('along', 'left along the write', (-0.1, 1.15),
       'What is left of each write along its own direction. Writers lose it in 1-4 blocks, controls in 4-7 at blocks 29-39 (both end low);\n'
       'at blocks 51-55 controls keep it intact (first-order perturbation, float32 forward, 4 windows)', '14-depth-profiles.svg', ref=0.5)
figure('norm', 'whole perturbation |dh| / |δ|', (0, 6),
       'The whole perturbation\'s size. Controls\' writes are carried forward and grow 1.4-5.3x; writers\' stay near or below\n'
       'their injected size (0.2-2.0x): damped rather than transformed (first-order, float32 forward, 4 windows)', '14-perturbation-size.svg', ref=1.0)
