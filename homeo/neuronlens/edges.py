#!/usr/bin/env python3
"""Stage 4 of the neuron-lens port: direct weight edges between neuron poles
(neuronlens/catalog/glm-4-32b-base-32k/neurons/edges/L{LL}.parquet, their schema).

Ported from stdlogits/neuron-lens (`scripts/16_edges.py`), MIT License, Copyright (c) 2026 a9lim and treetowntree.
The direct path from pole A (layer l) to pole B of a later layer m is the size of A's write along B's read:
- cos: A's unit write ±w_A (γ_post_ffw ⊙ W_down[:, n], common.mlp) against B's unit read direction (reads.read_rows:
  â ± b̂, the up row alone on SiLU's negative lobe);
- push = cos · act_top_A · ‖w_A‖ · mlp_scale_l / rms_m: how far one of A's typical top firings moves B's normalized
  MLP input along B's read. rms_m is the median RMS of the residual entering block m's MLP norm, mlp_scale_l the
  median scale of block l's post_ffw_norm (GLM has the Gemma-4 sandwich norms, no layer scalars), both over 64
  documents spread through the activation corpus, positions from 1 (tools/homeo/homeo-resstats ->
  neuronlens/resstats.tsv).
Per pole, the TOP strongest in-edges (from all earlier layers) and out-edges (to all later layers) by |push| among
|cos| >= 5/sqrt(d), as in_/out_{layer,neuron,pole,push,cos} (-1 / NaN padding).

Inputs: act_top per pole (median of the top 24 document maxima) from our activation pass (neuronlens/acts/
neurons.s{0,1}.bin, homeo/neurons_query.State); lobe signs from common.lobe_signs (+1 until the acts tables carry
neg_lobe). The run checkpoints its lists after every target layer (neuronlens/edges_state.pt) and resumes from it.

usage (from ~/prog/llm-tests): python3 base-model-welfare/homeo/neuronlens/edges.py [--device cpu|cuda] [--threads 48]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neuronlens import common as C  # noqa: E402
from neuronlens.reads import read_rows  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402

SIGMAS = 5.0
STATS = C.ROOT / 'neuronlens' / 'resstats.tsv'
STATE = C.ROOT / 'neuronlens' / 'edges_state.pt'
SUMMARY = C.ROOT / 'neuronlens' / 'summary'
ACTS = [C.ROOT / 'neuronlens' / 'acts' / f'neurons.s{s}.bin' for s in (0, 1)]


def residual_stats() -> tuple:
    rows = [l.split('\t') for l in STATS.read_text().splitlines() if l and not l.startswith(('#', 'layer'))]
    rms = torch.tensor([float(r[1]) for r in rows])
    scale = torch.tensor([float(r[5]) for r in rows])
    if len(rms) != C.N_LAYER:
        sys.exit(f'{STATS}: {len(rms)} layers')
    return rms, scale


def act_tops() -> torch.Tensor:
    """[L, 2f]: each pole's act_top, + poles then -. Theirs is `val[:24].median(0).clamp_min(0)` over the -inf padded
    top list (06_activations.py), and torch.median of an even count is the lower middle value: the 13th largest."""
    sys.path.insert(0, str(C.ROOT / 'base-model-welfare' / 'homeo'))
    from neurons_query import State
    st = State([str(p) for p in ACTS])
    out = torch.zeros(C.N_LAYER, 2 * C.N_FF)
    for L in range(C.N_LAYER):
        tv = st.layer(L)[3]  # [2, nf, K] pole-signed, descending, -inf padded
        out[L] = torch.from_numpy(np.clip(tv[:, :, 12], 0, None).reshape(-1)).float()
    return out


def poles(layer: int, act: torch.Tensor, dev) -> tuple:
    """A layer's unit writes [d, f], each pole's write size at its typical top firing (act_top · ‖w‖, [2f]) and its
    unit read directions [2f, d]."""
    w = C.mlp(layer)
    norm = w['write'].norm(dim=0)
    a = w['gate'] / w['gate'].norm(dim=1, keepdim=True)
    b = w['up'] / w['up'].norm(dim=1, keepdim=True)
    read = read_rows(a, b, C.lobe_signs(layer)[0])
    return (w['write'] / norm).to(dev), (act * torch.cat([norm, norm])).to(dev), (read / read.norm(dim=1, keepdim=True)).to(dev)


def merge(best: tuple, new: tuple, k: int) -> tuple:
    cat = [torch.cat([a, b], 1) for a, b in zip(best, new)]
    top = cat[0].topk(k, dim=1).indices
    return tuple(c.gather(1, top) for c in cat)


def pair_lists(read, w, size, g: float, floor: float, k: int, l: int, m: int) -> tuple:
    """The candidates one layer pair (A in layer l, B in layer m) adds: B's in-list entries [2f_B, k] and A's
    out-list entries [2f_A, k], each (score, id, push, cos), plus each B pole's largest |cos| (for the null).
    Theirs builds cos = cat([c, -c]) [2f B, 2f A] and ranks score = |push| (-1 below the floor) along both axes; the
    same lists without the doubled matrix: A's two poles share |c| and differ only in sign and size, so the in-lists
    take the top k of each A pole's half and merge them, and the out-lists rank B by |c| alone (size and gain are
    constant along a column) on a contiguous transpose. Only the order of exact ties can differ."""
    f = w.shape[1]
    c = read @ w  # [2f B poles, f A neurons]
    a = c.abs()
    amax = a.amax(1)
    ok = a >= floor
    pin = None
    for p, sgn in ((0, 1.0), (1, -1.0)):  # A's + poles (rows 0..f-1), then - poles (rows f..2f-1)
        sz = size[p * f:(p + 1) * f] * g
        t = torch.where(ok, a * sz, -1.0).topk(k, dim=1)
        cs = sgn * c.gather(1, t.indices)
        cand = (t.values, l * 2 * f + p * f + t.indices, cs * sz[t.indices], cs)
        pin = cand if pin is None else merge(pin, cand, k)
    del ok
    aT = a.T.contiguous()  # [f A, 2f B]
    del a
    t = torch.where(aT >= floor, aT, -1.0).topk(k, dim=1)
    del aT
    cT = c.T.gather(1, t.indices)  # [f, k]
    del c
    sc, cs, pu = [], [], []
    for p, sgn in ((0, 1.0), (1, -1.0)):
        sz = size[p * f:(p + 1) * f, None] * g
        sc.append(torch.where(t.values >= 0, t.values * sz, -1.0))
        cs.append(sgn * cT)
        pu.append(sgn * cT * sz)
    pout = (torch.cat(sc), (m * 2 * f + t.indices).repeat(2, 1), torch.cat(pu), torch.cat(cs))
    return pin, pout, amax


def compute(k: int, dev) -> tuple:
    rms, mlp_scale = residual_stats()
    act = act_tops()
    L = C.N_LAYER
    t0 = time.perf_counter()
    units = [poles(layer, act[layer], dev) for layer in range(L)]
    print(f'{time.strftime("%H:%M:%S")} units of {L} layers in {time.perf_counter() - t0:.0f}s', flush=True)
    d, f = units[0][0].shape
    floor = SIGMAS / d ** 0.5
    empty = lambda: (torch.full((2 * f, k), -1.0, device=dev), torch.full((2 * f, k), -1, device=dev),
                     torch.full((2 * f, k), float('nan'), device=dev), torch.full((2 * f, k), float('nan'), device=dev))
    rot = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(0)))[0].to(dev)
    # the checkpoint is only resumed with the inputs it was computed from
    fp = {'k': k, 'sigmas': SIGMAS, 'lobe': C.lobe_signs(0)[1], 'act_top': '13th largest of the top list (torch.median of 24)',
          'stats': [str(STATS), STATS.stat().st_size, STATS.stat().st_mtime], 'acts': [[str(p), p.stat().st_size, p.stat().st_mtime] for p in ACTS]}
    if STATE.exists():
        s = torch.load(STATE, weights_only=False)
        if s.get('fingerprint') != fp:
            sys.exit(f'{STATE} was computed from other inputs ({s.get("fingerprint")}); delete it to start over')
        ins, outs, prev, m0 = [tuple(t.to(dev) for t in x) for x in s['ins']], [tuple(t.to(dev) for t in x) for x in s['outs']], s['prev'], s['next_m']
        print(f'resuming at target layer {m0} from {STATE}', flush=True)
    else:
        ins, outs, prev, m0 = [empty() for _ in range(L)], [empty() for _ in range(L)], torch.full((L, 2, 2 * f), float('nan')), 1
    t0 = time.perf_counter()
    for m in range(m0, L):
        read = units[m][2]
        for l in range(m):
            w, size, _ = units[l]
            pin, pout, amax = pair_lists(read, w, size, (mlp_scale[l] / rms[m]).item(), floor, k, l, m)
            ins[m] = merge(ins[m], pin, k)
            outs[l] = merge(outs[l], pout, k)
            if l == m - 1:
                prev[m, 0], prev[m, 1] = amax.cpu(), (read @ (rot @ w)).abs().amax(1).cpu()
        tmp = STATE.with_suffix('.pt.tmp')
        torch.save({'ins': [tuple(t.cpu() for t in x) for x in ins], 'outs': [tuple(t.cpu() for t in x) for x in outs],
                    'prev': prev, 'next_m': m + 1, 'fingerprint': fp}, tmp)
        os.replace(tmp, STATE)
        print(f'{time.strftime("%H:%M:%S")} L{m}: in from L0-L{m - 1}, {time.perf_counter() - t0:.0f}s', flush=True)
    return [tuple(t.cpu() for t in x) for x in ins], [tuple(t.cpu() for t in x) for x in outs], rms, mlp_scale, prev, fp


def columns(cols: dict, side: str, lists: tuple, f: int) -> None:
    score, ids, push, cos = lists
    ok = score >= 0
    ids = torch.where(ok, ids, -1)
    layer, row = ids.div(2 * f, rounding_mode='floor'), ids % (2 * f)
    cols[f'{side}_layer'] = C.fixed(torch.where(ok, layer, -1).to(torch.int16))
    cols[f'{side}_neuron'] = C.fixed(torch.where(ok, row % f, -1).to(torch.int16))
    cols[f'{side}_pole'] = C.fixed(torch.where(ok, 1 - 2 * (row // f), 0).to(torch.int8))
    cols[f'{side}_push'] = C.fixed(torch.where(ok, push, float('nan')))
    cols[f'{side}_cos'] = C.fixed(torch.where(ok, cos, float('nan')))


def summary(ins, outs, rms, mlp_scale, prev, k: int, d: int) -> None:
    """Per quarter of the layers: their summary statistics (16_edges.summary)."""
    L, f = len(ins), ins[0][0].shape[0] // 2
    q = [(0, 14), (15, 29), (30, 44), (45, 60)]
    lines = [f'direct weight edges, {C.SLUG}: top {k} in and out per pole by |push| among |cos| >= {SIGMAS}/sqrt(d) = '
             f'{SIGMAS / d ** 0.5:.3f}; residual RMS at the MLP input ' + ', '.join(f'L{i} {r:.1f}' for i, r in enumerate(rms.tolist()) if i % 4 == 0 or i == L - 1),
             '', 'band     prev  rotated  edged  top|cos|  top push  in-edges  gap1  gap  pos   hubs | out-edged  out-edges  out gap']
    table = {}
    for lo, hi in q + [(0, L - 1)]:
        cat = lambda lists, i, a=lo, b=hi: torch.cat([lists[m][i] for m in range(a, b + 1)])
        s_in, id_in, p_in, c_in = (cat(ins, i) for i in range(4))
        s_out, id_out = cat(outs, 0), cat(outs, 1)
        own = torch.cat([torch.full((2 * f,), m) for m in range(lo, hi + 1)])
        has, has_out = s_in[:, 0] >= 0, s_out[:, 0] >= 0
        listed = id_in[s_in >= 0]
        counts = torch.bincount(listed - listed.min()).sort(descending=True).values if len(listed) else torch.zeros(1)
        n_hub = max(1, int(0.01 * (counts > 0).sum()))
        p = prev[max(lo, 1):hi + 1]
        nan = float('nan')
        row = {'poles': len(has), 'prev': p[:, 0].median().item(), 'rotated': p[:, 1].median().item(), 'edged': has.float().mean().item(),
               'top_cos': c_in[has, 0].abs().median().item() if has.any() else nan,
               'top_push': p_in[has, 0].abs().median().item() if has.any() else nan,
               'in_edges': (s_in >= 0).sum(1).float().median().item(),
               'gap1': (own[has] - id_in[has, 0] // (2 * f) == 1).float().mean().item() if has.any() else nan,
               'gap': (own[has] - id_in[has, 0] // (2 * f)).float().median().item() if has.any() else nan,
               'pos': (p_in[has, 0] > 0).float().mean().item() if has.any() else nan,
               'hubs': (counts[:n_hub].sum() / counts.sum()).item() if len(listed) else nan,
               'out_edged': has_out.float().mean().item(),
               'out_edges': (s_out >= 0).sum(1).float().median().item(),
               'out_gap': (id_out[has_out, 0] // (2 * f) - own[has_out]).float().median().item() if has_out.any() else nan}
        table[f'L{lo}-{hi}'] = row
        lines.append(f'L{lo}-{hi}'.ljust(8) + f" {row['prev']:4.3f}  {row['rotated']:7.3f}  {row['edged']:5.2f}  {row['top_cos']:8.3f}  {row['top_push']:8.3f}  "
                     f"{row['in_edges']:8.0f}  {row['gap1']:4.2f}  {row['gap']:3.0f}  {row['pos']:4.2f}  {row['hubs']:4.2f} | "
                     f"{row['out_edged']:9.2f}  {row['out_edges']:9.0f}  {row['out_gap']:7.0f}")
    text = '\n'.join(lines)
    print(text)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / f'edges_{C.SLUG}.log').write_text(text + '\n')
    (SUMMARY / f'edges_{C.SLUG}.json').write_text(json.dumps({'model': C.MODEL, 'k': k, 'sigmas': SIGMAS, 'rms': rms.tolist(),
                                                             'mlp_scale': mlp_scale.tolist(), 'bands': table}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=48)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    with torch.no_grad():
        ins, outs, rms, mlp_scale, prev, fp = compute(C.TOP, a.device)
    f = ins[0][0].shape[0] // 2
    lobe_src = fp['lobe']  # what the lists were computed with
    for layer, (i, o) in enumerate(zip(ins, outs)):
        cols = C.neuron_keys(layer, f)
        columns(cols, 'in', i, f)
        columns(cols, 'out', o, f)
        C.write(cols, C.neuron_table('edges', layer), {'lobe': lobe_src, 'stats': str(STATS), 'acts': ' '.join(map(str, ACTS))})
    summary(ins, outs, rms, mlp_scale, prev, C.TOP, C.N_EMBD)


if __name__ == '__main__':
    main()
