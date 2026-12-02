#!/usr/bin/env python3
"""Figures for wiki 14: the depth profiles of each writer against its 100 random size-matched neurons (random_controls.json
with profiles), the random ones drawn as faint grey lines that blur into a band. What is left along the write after each
later block, and the whole perturbation's size. Writes base-model-wiki/figures/14-depth-profiles-random.svg and
14-perturbation-size-random.svg (blocks without profiles yet are left empty).

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/plot_random_depth.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams['svg.fonttype'] = 'none'
ROOT = '/home/bepis/prog/llm-tests/'
R = json.load(open(ROOT + 'base-model-welfare/runs/lens_blindspot/random_controls.json'))
FAMILY = {29: 'sentence position', 30: 'sentence position', 35: 'proper names', 37: 'proper names', 39: 'proper names',
          51: 'late predictability', 54: 'late predictability', 55: 'late predictability'}
COLOR = {'sentence position': '#2a6f97', 'proper names': '#b5651d', 'late predictability': '#6a4c93'}
SCRATCH = '/tmp/claude-1000/-home-bepis-prog-llm-tests/dee744ce-632c-4a4c-a07e-e4db44d1fe50/scratchpad/'


def figure(key, ylabel, ylim, title, out_name, ref):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey=True)
    fig.patch.set_facecolor('white')
    for ax, L in zip(axes.flat, sorted(FAMILY)):
        fam = FAMILY[L]
        ax.set_title(f'L{L} · {fam}', fontsize=10, color=COLOR[fam])
        ax.set_xlim(L, 60)
        ax.set_ylim(*ylim)
        ax.axhline(ref, color='#cccccc', lw=0.8)
        ax.axhline(0, color='#bbbbbb', lw=0.8)
        ax.tick_params(labelsize=8)
        r = R.get(str(L), {})
        if key not in r:
            ax.text(0.5, 0.5, 'not run yet', transform=ax.transAxes, ha='center', color='#999999')
            continue
        xs = [L] + r['blocks']
        for i, ys in enumerate(r[key][2:]):
            ax.plot(xs, [1.0] + ys, '-', color='#808080', alpha=0.07, lw=2.5, solid_capstyle='round',
                    label='100 random size-matched' if i == 0 else None)
        ax.plot(xs, [1.0] + r[key][0], '-', color=COLOR[fam], lw=2.2, label=f'writer L{L}:{r["writer"]}')
        leg = ax.legend(fontsize=7.5, frameon=False, loc='upper right' if (L < 50) == (key == 'along') else 'upper left')
        leg.legend_handles[0].set_alpha(0.5)
    for ax in axes[1]:
        ax.set_xlabel('block', fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=9)
    fig.suptitle(title, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ROOT + 'base-model-wiki/figures/' + out_name, format='svg', facecolor='white')
    fig.savefig(SCRATCH + out_name.replace('.svg', '.png'), dpi=80, facecolor='white')
    plt.close(fig)
    print('wrote figures/' + out_name)


figure('along', 'left along the write', (-0.2, 1.3),
       'What is left of each write along its own direction: writer (colour) against 100 random size-matched neurons of its block (grey)\n'
       '(first-order perturbation, float32 forward, 2 windows of 128 tokens)', '14-depth-profiles-random.svg', ref=0.5)
figure('norm', 'whole perturbation |dh| / |δ|', (0, 7),
       'The whole perturbation\'s size: writer (colour) against 100 random size-matched neurons of its block (grey)\n'
       '(first-order perturbation, float32 forward, 2 windows of 128 tokens)', '14-perturbation-size-random.svg', ref=1.0)
