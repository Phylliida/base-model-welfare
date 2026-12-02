#!/usr/bin/env python3
"""The regulation relays as circuit drawings for wiki 14 (2026-12-01): base-model-wiki/figures/14-regulation-circuits.html,
three panels (sentence-length homeostat, proper names, late predictability) laid out by block, built from
depth_profile.json, neuronlens/direction_neurons.json and the direction families in probe_dirs.json. SVG text stays text
(searchable); PNG previews go to the scratchpad.

An arrow runs from a writer to what erases its write; the label is the fraction of the injected write cancelled along its
own direction (a neuron's LN-rule share; for the mechanism boxes the attention total or the post-MLP-norm part, exact minus
LN-rule MLP). Filled boxes: regulation-family neurons (top-3 writers of a regulated direction, |cos| >= 0.2); dashed:
other neurons. Cancellers more than WINDOW blocks after their writer are listed under the panel instead of drawn.

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/draw_circuits.py
"""
import html
import io
import json
import os

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype'] = 'none'
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

ROOT = '/home/bepis/prog/llm-tests/'
OUT_HTML = ROOT + 'base-model-wiki/figures/14-regulation-circuits.html'
PREVIEW = '/tmp/claude-1000/-home-bepis-prog-llm-tests/dee744ce-632c-4a4c-a07e-e4db44d1fe50/scratchpad/circuits_{}.png'
TOP, WINDOW = 4, 12
INK, MUTED = '#1f2328', '#6e7781'
STYLE = {'writer': ('#cfe3f2', '#1d5c85', '-'), 'fam': ('#efe3cf', '#8a5a1c', '-'), 'other': ('#ffffff', '#8c8c8c', '--'),
         'mech': ('#e6e1ee', '#5b3f86', '-')}

R = {(r['layer'], r['neuron']): r for r in json.load(open(ROOT + 'base-model-welfare/runs/lens_blindspot/depth_profile.json'))}
plan = json.load(open(ROOT + 'base-model-welfare/runs/lens_blindspot/plan.json'))
writers = {p['layer']: p['neuron'] for p in plan if p['role'] == 'writer'}
dirs = {d['name']: d for d in json.load(open(ROOT + 'base-model-welfare/probes/directions/score/probe_dirs.json'))['directions']}
memb = {}
for name, d in json.load(open(ROOT + 'neuronlens/direction_neurons.json')).items():
    ws = d.get('writers') if isinstance(d, dict) else None
    for lw, nw, cos in (ws if isinstance(ws, list) else [])[:3]:
        if abs(cos) >= 0.2:
            memb.setdefault((int(lw), int(nw)), []).append(name)


def fam_label(key):
    names = memb.get(key, [])
    fams = sorted({dirs[n].get('family_label', '?') for n in names if n in dirs})
    if not fams:
        return ''
    return fams[0] if len(fams) == 1 else f'{len(names)} directions'


PANELS = [
    ('Sentence-length homeostat', 'sentence position: the pushback.0 directions of blocks 29-44, the family of the block-40 boundary thermostat', [29, 30]),
    ('Proper names', 'the pushback.1 directions of blocks 31-43', [35, 37, 39]),
    ('Late predictability', 'L52 pushback.0, the amplify.1 directions of blocks 49-57, and the unidentified late pushbacks of blocks 52-56', [51, 54, 55, 60]),
]


def build(writer_layers):
    nodes, edges, far = {}, [], []
    att = [L for L in writer_layers if (L, writers[L]) in R and R[(L, writers[L])]['att_total'] < -0.15]
    for L in writer_layers:
        n = writers[L]
        key = (L, n)
        r = R.get(key)
        left = f"{r['along'][-1] * 100:.0f}% left at block 60" if r else 'last block'
        nodes[key] = dict(kind='writer', block=L, label=f'L{L}:{n}', sub=('writer · ' + left))
        if r is None:  # block 60: straight into the final norm
            nodes[('fn',)] = dict(kind='mech', block=L + 0.5, label='final norm', sub='acts as a temperature knob (R² 0.65)')
            edges.append((key, ('fn',), ''))
            continue
        norm_part = r['mlp_total'] - sum(r['mlp_ln_rule'])
        if norm_part < -0.2:
            nodes[('norm', L)] = dict(kind='mech', block=L + 1.5, label='post-MLP norms', sub=f"blocks {L + 1}-{L + 5}")
            edges.append((key, ('norm', L), f'{-norm_part:.2f}'))
        if L in att:
            if ('att',) not in nodes:
                lo, hi = min(att) + 1, min(max(att) + 6, 60)
                nodes[('att',)] = dict(kind='mech', block=(lo + hi) / 2, label='attention', sub=f'blocks {lo}-{hi}')
            edges.append((key, ('att',), f"{-r['att_total']:.2f}"))
        for c in r['cancel'][:TOP]:
            ck = (c['layer'], c['neuron'])
            if c['layer'] - L > WINDOW:
                far.append(f"L{L}:{n} → L{c['layer']}:{c['neuron']} ({-c['share']:.2f})")
                continue
            if ck not in nodes:
                kind = 'writer' if c['layer'] in writers and writers[c['layer']] == c['neuron'] else ('fam' if c['family'] else 'other')
                nodes[ck] = dict(kind=kind, block=c['layer'], label=f"L{c['layer']}:{c['neuron']}", sub=fam_label(ck))
            edges.append((key, ck, f"{-c['share']:.2f}"))
    return nodes, edges, far


def draw(title, nodes, edges, idx):
    col, row, bw, bh = 2.35, 1.2, 1.95, 0.78
    cols = sorted({v['block'] for v in nodes.values() if v['kind'] != 'mech'})  # occupied blocks only, evenly spaced
    xmap = lambda b: float(np.interp(b, cols, range(len(cols)), left=b - cols[0], right=len(cols) - 1 + b - cols[-1])) * col
    lo, hi = 0, max(xmap(v['block']) for v in nodes.values()) / col
    depth = {}
    order = {'writer': 0, 'fam': 1, 'other': 2}
    for k, v in sorted(nodes.items(), key=lambda kv: (order.get(kv[1]['kind'], 3), kv[1]['block'], kv[1]['label'])):
        v['x'] = xmap(v['block'])
        if v['kind'] == 'writer':
            v['y'] = 0.0
        elif v['kind'] != 'mech':
            b = v['block']
            depth[b] = depth.get(b, 0) + 1
            v['y'] = -row * depth[b]
    lane = -row * (max(depth.values(), default=0) + 1.15)
    for v in nodes.values():
        if v['kind'] == 'mech':
            v['y'] = lane
    fig_w = max(7.0, ((hi - lo) * col + bw + 0.6) * 0.92)
    fig_h = 0.9 + (-lane + bh) * 0.92
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    placed = []
    for (a, b, lab) in edges:
        va, vb = nodes[a], nodes[b]
        if abs(va['y'] - vb['y']) < 1e-6:  # same row: side to side
            p0, p1 = (va['x'] + bw / 2, va['y']), (vb['x'] - bw / 2, vb['y'])
        else:  # downward: bottom edge to top edge
            p0, p1 = (va['x'] + min(max(vb['x'] - va['x'], -0.6), 0.6), va['y'] - bh / 2), (vb['x'], vb['y'] + bh / 2)
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=10, lw=1.0, color=MUTED, shrinkA=1, shrinkB=1, zorder=1))
        if lab:  # the first point along the arrow, from near its head back, that is clear of every box and earlier label
            for t in (0.72, 0.62, 0.82, 0.52, 0.9, 0.42, 0.32, 0.22):
                lx, ly = p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])
                if not any(abs(lx - u['x']) < bw / 2 + 0.18 and abs(ly - u['y']) < bh / 2 + 0.1 for u in nodes.values()) and \
                        not any(abs(lx - qx) < 0.45 and abs(ly - qy) < 0.22 for qx, qy in placed):
                    break
            placed.append((lx, ly))
            ax.text(lx, ly, lab, fontsize=7.5, color=INK, ha='center', va='center', zorder=3,
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none'))
    for k, v in nodes.items():
        fc, ec, ls = STYLE[v['kind']]
        ax.add_patch(FancyBboxPatch((v['x'] - bw / 2, v['y'] - bh / 2), bw, bh, boxstyle='round,pad=0.02,rounding_size=0.12',
                                    fc=fc, ec=ec, lw=1.6 if v['kind'] == 'writer' else 1.0, ls=ls, zorder=2))
        ax.text(v['x'], v['y'] + (0.13 if v['sub'] else 0), v['label'], fontsize=8.5, ha='center', va='center', color=INK,
                weight='bold', zorder=4)
        if v['sub']:
            ax.text(v['x'], v['y'] - 0.17, v['sub'], fontsize=6.4, ha='center', va='center', color=INK, zorder=4)
    for b in cols:
        ax.text(xmap(b), bh / 2 + 0.22, f'block {b}', fontsize=7, ha='center', color=MUTED)
    ax.set_xlim(-bw / 2 - 0.25, (hi - lo) * col + bw / 2 + 0.25)
    ax.set_ylim(lane - bh / 2 - 0.2, bh / 2 + 0.5)
    ax.axis('off')
    fig.patch.set_facecolor('white')
    fig.tight_layout(pad=0.2)
    fig.savefig(PREVIEW.format(idx), format='png', dpi=80, facecolor='white')
    buf = io.StringIO()
    fig.savefig(buf, format='svg', facecolor='white')
    plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index('<svg'):]


def main():
    parts = []
    for i, (title, desc, wl) in enumerate(PANELS):
        nodes, edges, far = build(wl)
        svg = draw(title, nodes, edges, i)
        rows = ''.join(f"<tr><td>{html.escape(nodes[a]['label'])}</td><td>{html.escape(nodes[b]['label'])}</td>"
                       f"<td>{html.escape(nodes[b]['sub'])}</td><td class='num'>{lab}</td></tr>" for a, b, lab in edges if lab)
        parts.append(f"<section><h2>{html.escape(title)}</h2><p class='desc'>{html.escape(desc)}</p>"
                     f"<div class='fig'>{svg}</div>"
                     + (f"<p class='far'>Also erasing, more than {WINDOW} blocks later: {html.escape('; '.join(far))}</p>" if far else '')
                     + f"<details><summary>Edges as a table</summary><table><tr><th>writer</th><th>erased by</th><th>family</th>"
                       f"<th>share of the write</th></tr>{rows}</table></details></section>")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Regulation relays in GLM-4-32B-Base</title>
<style>
  body {{ margin: 0; background: #ffffff; color: {INK}; font: 15px/1.55 -apple-system, "Segoe UI", system-ui, sans-serif; }}
  main {{ max-width: 1180px; margin: 0 auto; padding-block: 28px 60px; padding-inline: 18px; }}
  h1 {{ font-size: 1.55rem; margin: 0 0 6px; }} h2 {{ font-size: 1.15rem; margin: 34px 0 2px; }}
  p {{ max-width: 70ch; }} .desc, .far {{ color: {MUTED}; font-size: 0.9rem; margin-top: 0; }}
  .fig {{ overflow-x: auto; border: 1px solid #d0d7de; border-radius: 6px; padding: 8px; background: #fff; }}
  .fig svg {{ height: auto; max-width: none; }}
  .key {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.85rem; margin: 10px 0 4px; }}
  .sw {{ display: inline-block; width: 18px; height: 12px; border-radius: 3px; vertical-align: -1px; margin-right: 5px; }}
  table {{ border-collapse: collapse; font-size: 0.85rem; margin-top: 6px; }}
  td, th {{ border-bottom: 1px solid #eaeef2; padding: 3px 10px 3px 0; text-align: left; }} .num {{ font-variant-numeric: tabular-nums; }}
  details {{ margin-top: 6px; }} img {{ max-width: 100%; }}
</style></head><body><main>
<h1>Regulation relays in GLM-4-32B-Base</h1>
<p>A write along a regulated direction loses its own direction within 1-4 blocks while its perturbation stays small, damped mostly by other neurons
from the same regulation families (and, late, by attention); size-matched ordinary writes rotate away more slowly while growing 3-5x at mid depth, or pass through intact late. First-order (exact at these doses), float32
forward of the dequantized Q4_K_S weights, 4 rollout windows, all positions. Wiki page 14, 2026-12-01.</p>
<div class="key">
  <span><span class="sw" style="background:{STYLE['writer'][0]};border:2px solid {STYLE['writer'][1]}"></span>writer studied (best-aligned neuron of a regulated direction)</span>
  <span><span class="sw" style="background:{STYLE['fam'][0]};border:1px solid {STYLE['fam'][1]}"></span>other regulation-family neuron</span>
  <span><span class="sw" style="background:#fff;border:1px dashed #8c8c8c"></span>other neuron</span>
  <span><span class="sw" style="background:{STYLE['mech'][0]};border:1px solid {STYLE['mech'][1]}"></span>mechanism (norms, attention, final norm)</span>
</div>
<p class="desc">An arrow runs from a writer to what erases its write; the number is the fraction of the write it cancels along the write's own direction.
"x% left" is what survives along the write at block 60.</p>
<p class="desc">The full version, with all 12 cancellers of each writer and every neuron's top-10 R-lens tokens: <a href="14-regulation-circuits-full.html">14-regulation-circuits-full.html</a>.</p>
{''.join(parts)}
<section><h2>Depth profiles</h2><p class="desc">What is left of each write along its own direction after each later block: writer (solid) and its size-matched control (dashed).</p>
<img src="14-depth-profiles.svg" alt="Depth profiles of the eight writer and control pairs">
<p class="desc">At blocks 29-39 both writes end low along their own direction; the difference there is speed and, below, what happens to the energy:
the controls' perturbations are carried forward and grow, the writers' stay near their injected size.</p>
<img src="14-perturbation-size.svg" alt="Whole perturbation size of the eight writer and control pairs"></section>
</main></body></html>
"""
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    open(OUT_HTML, 'w').write(page)
    print('wrote', OUT_HTML)


if __name__ == '__main__':
    main()
