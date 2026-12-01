#!/usr/bin/env python3
"""Stage 5 of the neuron-lens port, firings: neurons/firings/L{LL}.parquet (their schema) and each pole's neg_lobe,
from the arrays `jlens-firings` writes (stage5_io.py).

Ported from stdlogits/neuron-lens (`scripts/17_firings.py` `tables`, `neuron_lens/firings.py` `self_map`,
`scripts/06_activations.py` neg_lobe; `neuron_lens/readout.py` `layer_reads` with `renorm=False`), MIT License,
Copyright (c) 2026 a9lim and treetowntree. Per pole, over its top firings (plan top_val > 0, documents done):
- n_firings (int16; 0 without any), parallel / orthogonal (the mean over firings of what the pole's rank-one map
  does to the part of the residual it reads, times post_ffw_norm's scale at the firing; NaN without firings);
- before_R(_z) / before_S(_z): the mean of h_mid / rms(h_mid) through the R-lens at the MLP input (J_mid) and the S-lens
  (K_mid); mlp_R(_z) / mlp_S(_z): the mean MLP write / rms(h_mid) through J_out / K_out; pred(_z): the mean of
  h_final / rms(h_final) through the unembedding without renormalizing. `_z` z-scores each token across the layer's
  poles that fired. Poles without firings get -1 / NaN lists and empty previews.
The S columns need the S-lens files (common.LENS S_out / S_mid); without them they are left out (as reads.py does)
and the layer can be redone later from the same tool output.

neg_lobe (06_activations.py): the share of a pole's top firings, weighted by top_val, whose gate pre-activation
(r_g . x, the sign of g) is negative. Written to neuronlens/stage5/neg_lobe/L{LL}.parquet (keys, neg_lobe,
neg_lobe_n) and, unless --no-acts, into neurons/acts/L{LL}.parquet (the column added or replaced in an existing acts
table, else a table of the keys and neg_lobe), where common.lobe_signs reads it. Ours uses K = 32 top firings (theirs 64).

usage (from ~/prog/llm-tests): python3 base-model-welfare/homeo/neuronlens/firings.py --out /dev/shm/nl-stage5
       [--layers 0-60] [--device cpu|cuda] [--threads 48] [--neg-lobe-only] [--no-acts]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neuronlens import common as C  # noqa: E402
from neuronlens import stage5_io as IO  # noqa: E402
from neuronlens.reads import layer_reads, s_tops, transport  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

STAGE5 = C.Path(os.environ.get('NL_STAGE5', C.ROOT / 'neuronlens' / 'stage5'))
NEG_LOBE_DIR = STAGE5 / 'neg_lobe'


def layer_reads_raw(vectors, unembed, gamma, *, k=64, kz=64, chunk=1024) -> dict:
    """Their `readout.layer_reads(..., signs=(1,), renorm=False)`: the columns keep their size (already on the final
    norm's scale, before its weight). reads.layer_reads always renormalizes, so this is its sign-+ part without it."""
    gamma = gamma.to(vectors.device, torch.float32)
    t = transport(vectors, None) * gamma[:, None]
    logits = unembed @ t.to(unembed.dtype)
    n = logits.shape[1]
    total = torch.zeros(logits.shape[0], device=logits.device)
    sq = torch.zeros_like(total)
    for s in range(0, n, chunk):
        lg = logits[:, s:s + chunk].float()
        total += lg.sum(1)
        sq += lg.pow(2).sum(1)
    mean = total / n
    std = (sq / n - mean.pow(2)).clamp_min(1e-8).sqrt()
    out = {'ids': [], 'probs': [], 'zids': [], 'z': []}
    for s in range(0, n, chunk):
        lg = logits[:, s:s + chunk].float()
        z = (lg - mean[:, None]) / std[:, None]
        top, idx = lg.topk(k, dim=0)
        out['probs'].append((top - lg.logsumexp(0, keepdim=True)).exp().T.cpu())
        out['ids'].append(idx.T.cpu())
        zt = z.topk(kz, dim=0)
        out['zids'].append(zt.indices.T.cpu())
        out['z'].append(zt.values.T.cpu())
    return {key: torch.cat(v) for key, v in out.items()}


def neuron_constants(layer: int) -> dict:
    """`firings.weights`: per neuron the inner products of its read rows (gate / up times ffn_norm's gamma) and its write
    (gamma_post_ffw * W_down column), float32."""
    w = C.mlp(layer)
    rg, ru, wr = w['gate'], w['up'], w['write'].T  # [f, d] each
    dot = lambda a, b: (a * b).sum(1)
    return {'gw': dot(rg, wr), 'uw': dot(ru, wr), 'gg': dot(rg, rg), 'uu': dot(ru, ru), 'gu': dot(rg, ru), 'ww': dot(wr, wr)}


def self_map(rec: torch.Tensor, row: torch.Tensor, w: dict, f: int) -> torch.Tensor:
    """[n, 2] parallel, orthogonal at firings with records `rec` [n, 4] (r_g.x, r_u.x, mean x^2, s_pf) of pole rows
    `row` (their `Accumulator.self_map`, times the post-MLP scale as for Gemma-type models)."""
    n = row % f
    k = torch.rsqrt(rec[:, 2].clamp_min(1e-12))
    g, u = rec[:, 0] * k, rec[:, 1] * k
    s = torch.nn.functional.silu(g) / g
    cg, cu = 0.5 * s * u * k, 0.5 * s * g * k
    par = cg * w['gw'][n] + cu * w['uw'][n]
    size2 = (cg.square() * w['gg'][n] + cu.square() * w['uu'][n] + 2 * cg * cu * w['gu'][n]) * w['ww'][n]
    return torch.stack([par, (size2 - par.square()).clamp_min(0).sqrt()], 1) * rec[:, 3:4]


def firings_of(plan: IO.Plan, out: IO.Out, layer: int, done: np.ndarray) -> tuple:
    """The layer's firings: valid [2f, K] (top_val > 0 and the document done) and the plan's arrays."""
    lay = plan.layer(layer)
    val = np.asarray(lay['top_val'])
    valid = (val > 0) & done[np.asarray(lay['top_doc'])]
    return valid, val


def neg_lobe(rec: np.ndarray, valid: np.ndarray, val: np.ndarray) -> np.ndarray:
    """[2f]: the top_val-weighted share of the pole's firings with gate < 0 (06_activations.py: size =
    val.clamp_min(0), sum(size * (gate < 0)) / sum(size).clamp_min(1e-9))."""
    size = np.where(valid, np.clip(val, 0, None), 0.0).astype(np.float64)
    neg = rec[:, :, 0] < 0
    return ((size * neg).sum(1) / np.maximum(size.sum(1), 1e-9)).astype(np.float32)


def write_neg_lobe(layer: int, nl: np.ndarray, n: np.ndarray, into_acts: bool, meta: dict) -> str:
    cols = C.neuron_keys(layer)
    cols['neg_lobe'] = pa.array(nl, pa.float32())
    cols['neg_lobe_n'] = pa.array(n.astype(np.int16), pa.int16())
    C.write(cols, NEG_LOBE_DIR / f'L{layer:02d}.parquet', meta)
    if not into_acts:
        return 'standalone'
    p = C.neuron_table('acts', layer)
    if p.exists():
        t = pq.read_table(p)
        keys = C.neuron_keys(layer)
        for k in ('layer', 'neuron', 'pole'):
            if not t.column(k).combine_chunks().equals(keys[k]):
                sys.exit(f'{p}: key column {k} is not in neuron_keys order; neg_lobe not merged')
        names = t.column_names
        col = pa.array(nl, pa.float32())
        t = t.set_column(names.index('neg_lobe'), 'neg_lobe', col) if 'neg_lobe' in names else t.append_column('neg_lobe', col)
        md = dict(t.schema.metadata or {})
        md[b'neg_lobe'] = str(meta).encode()
        tmp = p.with_suffix('.parquet.tmp')
        pq.write_table(t.replace_schema_metadata(md), tmp)
        os.replace(tmp, p)
        return 'merged into acts'
    acts = C.neuron_keys(layer)
    acts['neg_lobe'] = pa.array(nl, pa.float32())
    C.write(acts, p, meta)
    return 'new acts table (keys + neg_lobe)'


def widen(x: torch.Tensor, fired: torch.Tensor, pad) -> torch.Tensor:
    """[n, k] rows of the poles that fired as [2f, k], the others padded (theirs)."""
    out = torch.full((len(fired), x.shape[1]), pad, dtype=x.dtype)
    out[fired] = x.cpu()
    return out


def run(a) -> None:
    dev = a.device
    lowp = torch.float16 if dev.startswith('cuda') else torch.float32
    plan, out = IO.Plan(a.plan), IO.Out(a.out)
    done = out.done()
    f, K = out.n_ff, out.K
    layers = [L for L in (C.parse_layers(a.layers) if a.layers else out.rec_layers) if L in out.rec_layers]
    print(f'{out.dir}: {int(done.sum())}/{out.n_docs} documents done; rec layers {len(out.rec_layers)}, firing layers '
          f'{len(out.firing_layers)}; doing {len(layers)} layers', flush=True)
    tables = not a.neg_lobe_only
    if tables:
        keep = C.kept()
        unembed = C.W('output.weight')[keep].to(dev, lowp)
        gamma = C.W('output_norm.weight').to(dev)
        emb = C.W('token_embd.weight')[keep]
        emb = (emb - emb.mean(0)).to(dev, lowp)
        J_out, J_mid = C.Lens('R_out'), C.Lens('R_mid')
        has_s = C.have_lens('S_out') and C.have_lens('S_mid')
        K_out, K_mid = (C.Lens('S_out'), C.Lens('S_mid')) if has_s else (None, None)
        print(f'kept {len(keep)} tokens; R-lens {C.LENS["R_out"]} (+ mid); S-lens '
              f'{C.LENS["S_out"] + " (+ mid)" if has_s else "absent: no S columns"}', flush=True)
    for L in layers:
        t0 = time.perf_counter()
        valid, val = firings_of(plan, out, L, done)
        rec = np.asarray(out.rec(L))  # [2f, K, 4]
        count = valid.sum(1)
        nl = neg_lobe(rec, valid, val)
        meta = {'tool_out': str(out.dir), 'plan': a.plan, 'K': K, 'docs_done': int(done.sum())}
        where = write_neg_lobe(L, nl, count, not a.no_acts, meta)
        msg = f'L{L}: neg_lobe ({where}) past 1/2 for {int((nl > 0.5).sum())} of {int((count > 0).sum())} poles with firings'
        if tables and L in out.firing_layers and not count.any():
            msg += '; no processed firings: no firings table'
        elif tables and L in out.firing_layers:
            row, kk = np.nonzero(valid)
            r = torch.from_numpy(rec[row, kk].astype(np.float32))
            gains = self_map(r, torch.from_numpy(row), neuron_constants(L), f)
            gsum = torch.zeros(2 * f, 2).index_add_(0, torch.from_numpy(row), gains)
            cnt = torch.from_numpy(count).float()
            g = torch.where(cnt[:, None] > 0, gsum / cnt.clamp_min(1)[:, None], torch.tensor(float('nan')))
            fired = torch.from_numpy(count > 0)
            sums = out.sums(L)
            m = {site: torch.from_numpy(np.asarray(sums[i])[count > 0]) / cnt[fired][:, None]
                 for i, site in enumerate(('before', 'mlp', 'pred'))}
            cols = C.neuron_keys(L, f)
            cols['n_firings'] = pa.array(count.astype(np.int16), pa.int16())
            cols['parallel'], cols['orthogonal'] = pa.array(g[:, 0].numpy()), pa.array(g[:, 1].numpy())
            add = lambda name, ids, v: C.put(cols, name, widen(keep[ids], fired, -1), widen(v, fired, float('nan')))
            for site, J, Kl in (('before', J_mid[L], K_mid[L] if has_s else None),
                                ('mlp', J_out[L], K_out[L] if has_s else None)):
                rr = layer_reads(m[site].T.to(dev), unembed, gamma, J.to(dev), signs=(1,), k=C.TOP, kz=C.TOP)
                add(f'{site}_R', rr['ids'][1], rr['probs'][1])
                add(f'{site}_R_z', rr['zids'][1], rr['z'][1])
                if has_s:
                    cov = m[site].to(dev) @ Kl.to(dev)
                    s = s_tops(cov / cov.norm(dim=1, keepdim=True).clamp_min(1e-9), emb, (1,), C.TOP)
                    for kind, name in (('raw', f'{site}_S'), ('z', f'{site}_S_z')):
                        add(name, s[kind, 1][0], s[kind, 1][1])
            rr = layer_reads_raw(m['pred'].T.to(dev), unembed, gamma, k=C.TOP, kz=C.TOP)
            add('pred', rr['ids'], rr['probs'])
            add('pred_z', rr['zids'], rr['z'])
            tmeta = {'R_out': C.LENS['R_out'], 'R_mid': C.LENS['R_mid'], 'S_out': C.LENS['S_out'] if has_s else 'none',
                     'S_mid': C.LENS['S_mid'] if has_s else 'none', 'kept': len(keep), 'model': C.MODEL, **meta}
            C.write(cols, C.neuron_table('firings', L), tmeta)
            msg += f'; firings table: {int(fired.sum())} poles, {int(count.sum())} firings'
        print(f'{time.strftime("%H:%M:%S")} {msg} ({time.perf_counter() - t0:.0f}s)', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True, help='jlens-firings --out directory')
    ap.add_argument('--plan', default=str(C.ROOT / 'neuronlens' / 'stage5' / 'plan.bin'))
    ap.add_argument('--layers')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=48)
    ap.add_argument('--neg-lobe-only', action='store_true')
    ap.add_argument('--no-acts', action='store_true', help='write neg_lobe only to neuronlens/stage5/neg_lobe/')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    with torch.no_grad():
        run(a)


if __name__ == '__main__':
    main()
