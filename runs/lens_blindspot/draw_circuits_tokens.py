#!/usr/bin/env python3
"""The full regulation relays for wiki 14 (2026-12-01): every writer with all 12 of its top cancellers (depth_profile.json)
and the mechanism boxes, each neuron with its top-10 R-lens tokens. Writes base-model-wiki/figures/14-regulation-circuits-full.html
(plain HTML cards laid out by block, arrows as inline SVG; hovering a card highlights its edges).

Tokens: the stage 1 R-lens write read (`write_R`: softmax(W_U · norm(J^out_L w)), the combined exact R lens
rlens_mid_basis_ext, block output) of the direction the neuron writes in the circuit, computed here with reads.py's own
layer_reads for just these neurons (stage 1 tables exist for only 11 layers; where one exists the lists are checked equal). A writer's is its + pole (the injected û). A canceller's is the
pole that opposes the writer's û: its first-order activation change has the sign of -(w_c · û), so the pole is -sign(w_c · û).
A neuron that cancels writers with both signs shows both poles.

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/draw_circuits_tokens.py
"""
import html
import json
import sys

sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/homeo')
from neuronlens import common as C  # noqa: E402
from neuronlens.reads import layer_reads  # noqa: E402
import torch  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = '/home/bepis/prog/llm-tests/'
OUT_HTML = ROOT + 'base-model-wiki/figures/14-regulation-circuits-full.html'
N_TOK = 10
CARD_W, COL_W, GAP, BAND, PAD = 210, 236, 18, 64, 24
LINE, TOKROW = 15, 17
INK, MUTED = '#1f2328', '#6e7781'
EDGE_COLORS = ['#1d6fb8', '#c2410c', '#15803d', '#7e22ce']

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

PANELS = [
    ('Sentence-length homeostat', 'sentence position: the pushback.0 directions of blocks 29-44, the family of the block-40 boundary thermostat', [29, 30]),
    ('Proper names', 'the pushback.1 directions of blocks 31-43', [35, 37, 39]),
    ('Late predictability', 'L52 pushback.0, the amplify.1 directions of blocks 49-57, and the unidentified late pushbacks of blocks 52-56', [51, 54, 55, 60]),
]

_writes, _lens, _checked = {}, {}, set()


def write_vec(L, n):
    if L not in _writes:
        _writes[L] = C.W(f'blk.{L}.post_ffw_norm.weight')[:, None] * C.W(f'blk.{L}.ffn_down.weight')
    return _writes[L][:, n]


def token_ids(L, n, pole):
    """Raw vocab ids of the top N_TOK write_R tokens of neuron n's pole, as stage 1 computes them."""
    if not _lens:
        _lens['keep'] = C.kept()
        _lens['U'] = C.W('output.weight')[_lens['keep']]
        _lens['g'] = C.W('output_norm.weight')
        _lens['J'] = C.Lens('R_out')
    if ('J', L) not in _lens:
        _lens['J', L] = _lens['J'][L]
    r = layer_reads(write_vec(L, n)[:, None], _lens['U'], _lens['g'], _lens['J', L], signs=(pole,), k=N_TOK, kz=1)
    return _lens['keep'][r['ids'][pole][0]].tolist()


CACHE = ROOT + 'base-model-welfare/runs/lens_blindspot/circuit_tokens.json'
try:
    _cache = json.load(open(CACHE))
except FileNotFoundError:
    _cache = {}


def tokens(L, n, pole):
    key = f'{L}:{n}:{pole:+d}'
    if key not in _cache:
        v = C.vocab()
        ids = token_ids(L, n, pole)
        _cache[key] = {'ids': ids, 'tokens': [v[i] for i in ids]}
    return _cache[key]['tokens']


def check_against_tables(keys):
    """The direct reads equal the stage 1 tables where those exist (same lens file)."""
    ok = bad = 0
    for L, n, pole in keys:
        p = C.neuron_table('reads', L)
        if not p.exists():
            continue
        t = pq.read_table(p, columns=['neuron', 'pole', 'write_R_ids'], filters=[('neuron', '=', n), ('pole', '=', pole)]).to_pydict()
        same = list(t['write_R_ids'][0][:N_TOK]) == token_ids(L, n, pole)
        ok += same
        bad += not same
        if not same:
            print(f'  mismatch L{L}:{n} pole {pole}')
    print(f'direct reads vs stage 1 tables: {ok} equal, {bad} differ')


def fam_text(key):
    names = memb.get(key, [])
    fams = sorted({dirs[n].get('family_label', '?') for n in names if n in dirs})
    return ', '.join(fams), ', '.join(names)


def build(writer_layers):
    nodes, edges = {}, []

    def node(key, kind, block, label):
        if key not in nodes:
            fams, names = fam_text(key) if kind != 'mech' else ('', '')
            nodes[key] = dict(kind=kind, block=block, label=label, fams=fams, names=names, roles=[], poles=set())
        return nodes[key]

    att = [L for L in writer_layers if (L, writers[L]) in R and R[(L, writers[L])]['att_total'] < -0.15]
    for wi, L in enumerate(writer_layers):
        n = writers[L]
        key = (L, n)
        r = R.get(key)
        w = node(key, 'writer', L, f'L{L}:{n}')
        w['kind'] = 'writer'
        w['poles'].add(1)
        w['roles'].insert(0, (None, f"writer · {r['along'][-1] * 100:.0f}% left along û at block 60" if r else 'writer · straight into the final norm'))
        if r is None:
            m = node(('fn',), 'mech', L, 'final norm')
            m['roles'].append((wi, 'acts as a temperature knob for this write (R² 0.61-0.69); the R-lens LN rule drops this term'))
            edges.append((key, ('fn',), wi))
            continue
        u = write_vec(L, n)
        u = u / u.norm()
        norm_part = r['mlp_total'] - sum(r['mlp_ln_rule'])
        if norm_part < -0.2:
            m = node(('norm', L), 'mech', L + 1.5, f'post-MLP norms, blocks {L + 1}-{L + 5}')
            m['roles'].append((wi, f'their rescaling cancels {-norm_part:.2f} of L{L}:{n}'))
            edges.append((key, ('norm', L), wi))
        if L in att:
            lo, hi = min(att) + 1, min(max(att) + 6, 60)
            m = node(('att',), 'mech', (lo + hi) / 2, f'attention, blocks {lo}-{hi}')
            m['roles'].append((wi, f"cancels {-r['att_total']:.2f} of L{L}:{n}"))
            edges.append((key, ('att',), wi))
        for c in r['cancel']:
            ck = (c['layer'], c['neuron'])
            kind = 'writer' if writers.get(c['layer']) == c['neuron'] else ('fam' if c['family'] else 'other')
            cn = node(ck, kind, c['layer'], f"L{c['layer']}:{c['neuron']}")
            pole = -1 if float(write_vec(*ck) @ u) > 0 else 1
            cn['poles'].add(pole)
            cn['roles'].append((wi, f"erases {-c['share']:.3f} of L{L}:{n} ({'+' if pole > 0 else '−'} pole)"))
            edges.append((key, ck, wi))
    return nodes, edges


def studied(v):
    """A writer of this panel (it has the writer role line), as opposed to another panel's writer appearing as a canceller."""
    return any(r[0] is None for r in v['roles'])


def n_lines(v, text):
    return -(-len(text) // 30) if v['kind'] == 'mech' else 1  # mechanism lines wrap at ~30 characters


def card_h(v):
    h = 10 + 19 + LINE * sum(n_lines(v, t) for _, t in v['roles']) + (LINE if v['kind'] != 'mech' else 0)
    if v['kind'] != 'mech':
        h += len(v['poles']) * (4 + TOKROW * ((N_TOK + 1) // 2) + (LINE if len(v['poles']) > 1 else 0))
    return h + 8


def layout(nodes):
    cols = sorted({v['block'] for v in nodes.values() if v['kind'] != 'mech'})
    ci = lambda b: min(range(len(cols)), key=lambda i: (abs(cols[i] - b), i))
    for v in nodes.values():
        v['h'] = card_h(v)
        v['col'] = ci(v['block'])
        v['x'] = PAD + v['col'] * COL_W
    top_h = max(v['h'] for v in nodes.values() if studied(v))
    order = {'writer': 0, 'fam': 1, 'other': 2}
    stack = {}
    for k, v in sorted(nodes.items(), key=lambda kv: (order.get(kv[1]['kind'], 3), kv[1]['block'], kv[1]['label'])):
        if studied(v):
            v['y'] = PAD + 18
        elif v['kind'] != 'mech':
            y = stack.get(v['col'], PAD + 18 + top_h + BAND)
            v['y'] = y
            stack[v['col']] = y + v['h'] + GAP
    lane = max(stack.values(), default=PAD + 18 + top_h + BAND) + 30
    mstack = {}
    for k, v in nodes.items():
        if v['kind'] == 'mech':
            v['y'] = mstack.get(v['col'], lane)
            mstack[v['col']] = v['y'] + v['h'] + GAP
    width = PAD * 2 + (len(cols) - 1) * COL_W + CARD_W
    height = max(v['y'] + v['h'] for v in nodes.values()) + PAD
    return cols, width, height, PAD + 18 + top_h


def route(a, b, wi, band_y, n_w):
    sx, sy = a['x'] + CARD_W / 2 - 30 + 20 * wi, a['y'] + a['h']
    tx, ty = b['x'], b['y'] + 22 + 6 * wi
    gx = tx - 6 - 4 * wi
    by = band_y + 12 + (BAND - 24) * wi / max(n_w - 1, 1)
    pts = [(sx, sy), (sx, by), (gx, by), (gx, ty), (tx, ty)]  # down to the band, across, down the target's left gutter, in
    r = 6  # corner radius
    d = f'M{pts[0][0]:.1f},{pts[0][1]:.1f}'
    for i in range(1, len(pts) - 1):
        (x0, y0), (x1, y1), (x2, y2) = pts[i - 1], pts[i], pts[i + 1]
        l0 = max(abs(x1 - x0) + abs(y1 - y0), 1e-6)
        l1 = max(abs(x2 - x1) + abs(y2 - y1), 1e-6)
        rr = min(r, l0 / 2, l1 / 2)
        ax, ay = x1 - (x1 - x0) / l0 * rr, y1 - (y1 - y0) / l0 * rr
        bx, by2 = x1 + (x2 - x1) / l1 * rr, y1 + (y2 - y1) / l1 * rr
        d += f' L{ax:.1f},{ay:.1f} Q{x1:.1f},{y1:.1f} {bx:.1f},{by2:.1f}'
    d += f' L{pts[-1][0]:.1f},{pts[-1][1]:.1f}'
    return d


def tok_html(s):
    s = s.replace('⏎', '↵')
    s = s.replace(' ', '␣') if s.strip() == '' else (('␣' + s[1:]) if s.startswith(' ') else s)
    return f'<span class="tok" title="{html.escape(s)}">{html.escape(s)}</span>'


def card(k, v, writer_layers):
    kid = '-'.join(str(x) for x in k)
    cls = {'writer': 'writer', 'fam': 'fam', 'other': 'other', 'mech': 'mech'}[v['kind']]
    if v['kind'] == 'writer' and not studied(v):
        cls = 'fam'  # a studied writer of another panel appearing as a canceller
    out = [f'<div class="card {cls}" id="n{kid}" data-id="{kid}" style="left:{v["x"]}px;top:{v["y"]}px;width:{CARD_W}px;height:{v["h"]}px">',
           f'<div class="lab">{html.escape(v["label"])}</div>']
    for wi, text in v['roles']:
        col = INK if wi is None else EDGE_COLORS[wi % len(EDGE_COLORS)]
        out.append(f'<div class="line" style="color:{col}" title="{html.escape(text)}">{html.escape(text)}</div>')
    if v['kind'] != 'mech':
        _checked.update((v['block'], int(k[1]), p) for p in v['poles'])
        fam = v['fams'] or 'not a top-3 writer of a regulated direction'
        out.append(f'<div class="line fam-l" title="{html.escape(v["names"] or fam)}">{html.escape(fam)}</div>')
        for pole in sorted(v['poles'], reverse=True):
            if len(v['poles']) > 1:
                out.append(f'<div class="line pole">{"+" if pole > 0 else "−"} pole</div>')
            out.append('<div class="toks">' + ''.join(tok_html(s) for s in tokens(v['block'], int(k[1]), pole)) + '</div>')
    out.append('</div>')
    return ''.join(out)


def panel(title, desc, writer_layers):
    nodes, edges = build(writer_layers)
    cols, width, height, band_y = layout(nodes)
    n_w = len(writer_layers)
    paths = []
    for a, b, wi in edges:
        ida, idb = '-'.join(map(str, a)), '-'.join(map(str, b))
        paths.append(f'<path class="edge" data-a="{ida}" data-b="{idb}" d="{route(nodes[a], nodes[b], wi, band_y, n_w)}" '
                     f'stroke="{EDGE_COLORS[wi % len(EDGE_COLORS)]}" marker-end="url(#arr{wi % len(EDGE_COLORS)})"/>')
    heads = ''.join(f'<marker id="arr{i}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">'
                    f'<path d="M0,0 L8,4 L0,8 z" fill="{c}"/></marker>' for i, c in enumerate(EDGE_COLORS))
    blocks = ''.join(f'<div class="blk" style="left:{PAD + i * COL_W}px;width:{CARD_W}px">block {b}</div>' for i, b in enumerate(cols))
    legend = ''.join(f'<span class="wl" style="color:{EDGE_COLORS[i % len(EDGE_COLORS)]}">━ L{L}:{writers[L]}</span>'
                     for i, L in enumerate(writer_layers))
    cards = ''.join(card(k, v, writer_layers) for k, v in nodes.items())
    n_neur = sum(1 for v in nodes.values() if v['kind'] != 'mech')
    return (f'<section><h2>{html.escape(title)}</h2><p class="desc">{html.escape(desc)}. {n_neur} neurons. '
            f'Edges by writer: {legend}</p><div class="scroll"><div class="canvas" style="width:{width}px;height:{height}px">'
            f'<svg width="{width}" height="{height}"><defs>{heads}</defs>{"".join(paths)}</svg>{blocks}{cards}</div></div></section>')


def main():
    parts = [panel(*p) for p in PANELS]
    json.dump(_cache, open(CACHE, 'w'), indent=0, ensure_ascii=False)
    if _lens:  # computed fresh this run
        check_against_tables(sorted(_checked))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Regulation relays with lens tokens</title>
<style>
  :root {{ --ink: {INK}; --muted: {MUTED}; --bg: #ffffff; --line: #d0d7de; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 -apple-system, "Segoe UI", system-ui, sans-serif; }}
  main {{ padding: 24px 16px 60px; }}
  .intro {{ max-width: 980px; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 6px; }} h2 {{ font-size: 1.15rem; margin: 30px 0 2px; }}
  p {{ max-width: 78ch; }} .desc {{ color: var(--muted); font-size: 0.9rem; margin-top: 0; }}
  .wl {{ font-weight: 600; margin-right: 10px; white-space: nowrap; }}
  .scroll {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 6px; background: #fbfcfd; }}
  .canvas {{ position: relative; }}
  .canvas svg {{ position: absolute; left: 0; top: 0; pointer-events: none; }}
  .edge {{ fill: none; stroke-width: 1.3; opacity: 0.55; transition: opacity .12s; }}
  .canvas.focus .edge {{ opacity: 0.07; }} .canvas.focus .edge.hl {{ opacity: 1; stroke-width: 2.2; }}
  .canvas.focus .card {{ opacity: 0.35; }} .canvas.focus .card.hl {{ opacity: 1; }}
  .blk {{ position: absolute; top: 6px; font-size: 11px; color: var(--muted); text-align: center; }}
  .card {{ position: absolute; box-sizing: border-box; border-radius: 7px; padding: 5px 7px; font-size: 11.5px; line-height: {LINE}px;
           background: #fff; border: 1px solid #8c8c8c; overflow: hidden; transition: opacity .12s; z-index: 1; }}
  .card.writer {{ background: #e3eff8; border: 2px solid #1d5c85; }}
  .card.fam {{ background: #f6eddf; border-color: #8a5a1c; }}
  .card.other {{ border-style: dashed; }}
  .card.mech {{ background: #ece7f3; border-color: #5b3f86; }}
  .lab {{ font-weight: 700; font-size: 13px; line-height: 19px; }}
  .line {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .card.mech .line {{ white-space: normal; }}
  .fam-l {{ color: var(--muted); }} .pole {{ color: var(--muted); margin-top: 3px; }}
  .toks {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0 4px; margin-top: 4px; }}
  .tok {{ font: 11px/{TOKROW}px ui-monospace, "SFMono-Regular", Menlo, monospace; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
          background: rgba(0,0,0,0.045); border-radius: 3px; padding: 0 4px; margin-bottom: 0; height: {TOKROW - 1}px; }}
  .key {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.85rem; margin: 10px 0 4px; }}
  .sw {{ display: inline-block; width: 18px; height: 12px; border-radius: 3px; vertical-align: -1px; margin-right: 5px; }}
</style></head><body><main>
<div class="intro">
<h1>Regulation relays, with R-lens tokens</h1>
<p>Each regulated-direction writer studied on wiki page 14, with all 12 of its strongest cancellers along its own direction, and the mechanisms (post-MLP norm rescaling,
attention, the final norm) where they cancel a large part. First-order effect of the writer's unit write after its block, float32 forward of the dequantized
Q4_K_S weights, 4 rollout windows, all positions (<code>runs/lens_blindspot/depth_profile.py</code>; drawn by <code>draw_circuits_tokens.py</code>).
The compact version with only the 4 strongest cancellers is <a href="14-regulation-circuits.html">14-regulation-circuits.html</a>.</p>
<p><b>Numbers</b>: "erases 0.072 of L29:4817" is the fraction of that writer's injected write the neuron cancels along the write's own direction (LN-rule share).
<b>Tokens</b>: the top {N_TOK} R-lens tokens (combined exact R lens, 608 windows, block output) of the direction the neuron writes in the circuit:
the + pole for a writer, the pole opposing the writer's direction for a canceller. ␣ is a leading space, ↵ a newline. At mid depth the R lens is weak
(read agreement 0.68 at block 40) and these writes are 60-85% annihilated downstream, so read the writers' lists as leakage rather than meaning.</p>
<div class="key">
  <span><span class="sw" style="background:#e3eff8;border:2px solid #1d5c85"></span>writer studied</span>
  <span><span class="sw" style="background:#f6eddf;border:1px solid #8a5a1c"></span>regulation-family neuron (top-3 writer of a regulated direction, |cos| ≥ 0.2)</span>
  <span><span class="sw" style="background:#fff;border:1px dashed #8c8c8c"></span>other neuron</span>
  <span><span class="sw" style="background:#ece7f3;border:1px solid #5b3f86"></span>mechanism</span>
  <span>Hover a card to highlight its edges.</span>
</div></div>
{''.join(parts)}
</main>
<script>
document.querySelectorAll('.canvas').forEach(cv => {{
  const edges = [...cv.querySelectorAll('.edge')];
  cv.querySelectorAll('.card').forEach(c => {{
    c.addEventListener('mouseenter', () => {{
      const id = c.dataset.id, near = new Set([id]);
      edges.forEach(e => {{ const on = e.dataset.a === id || e.dataset.b === id; e.classList.toggle('hl', on);
        if (on) {{ near.add(e.dataset.a); near.add(e.dataset.b); }} }});
      cv.querySelectorAll('.card').forEach(o => o.classList.toggle('hl', near.has(o.dataset.id)));
      cv.classList.add('focus');
    }});
    c.addEventListener('mouseleave', () => cv.classList.remove('focus'));
  }});
}});
</script></body></html>
"""
    open(OUT_HTML, 'w').write(page)
    print('wrote', OUT_HTML)


if __name__ == '__main__':
    main()
