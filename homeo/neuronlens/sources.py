#!/usr/bin/env python3
"""Stage 5 of the neuron-lens port, sources: neurons/sources/L{LL}.parquet (L01-L60, their schema) and the per-layer
summary (each kind's mean share and the split's largest error), from the arrays `jlens-firings` writes (stage5_io.py).

`merged`, `top_by_row`, `fires_with`, `head_list`, `pole_list` and the table layout (`Sources.table`,
`17_firings.source_tables`) are ported from stdlogits/neuron-lens (`neuron_lens/sources.py`, `scripts/17_firings.py`),
MIT License, Copyright (c) 2026 a9lim and treetowntree. At a pole's first n_ctx = 5 top firings the tool split the
activation exactly over the embedding, every head's write at layers <= M and every neuron's write at layers < M
(shares summing to 1). Per pole:
- emb_share, neurons_share, heads_share: each kind's mean share over the firings (0 without firings, as theirs);
- driven_head_*: the TOP heads by |mean share|; driven_*: the TOP upstream poles by |mean share| (a source outside a
  firing's top-256 counts 0 there; each source neuron in the pole its activation's sign gives);
- with_*: the earlier poles active at >= act_top/4 at the firings (from each firing's 1024 rarest active ones), present at
  two of the pole's firings (one if it has one), ranked by lift = (share of the firings) / rate; with_co that share.
- n_contexts: the firings used.

usage (from ~/prog/llm-tests): python3 base-model-welfare/homeo/neuronlens/sources.py --out /dev/shm/nl-stage5
       [--layers 1-60] [--threads 48]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neuronlens import common as C  # noqa: E402
from neuronlens import stage5_io as IO  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402

TOP = C.TOP
SUMMARY = C.Path(os.environ.get('NL_SUMMARY', C.ROOT / 'neuronlens' / 'summary'))


def merged(rows: torch.Tensor, ids: torch.Tensor, vals: torch.Tensor, n_ids: int) -> tuple:
    """Entries (row, id, value), flat: the unique (row, id) with their values summed (theirs)."""
    key = rows.long() * n_ids + ids.long()
    uniq, inv = key.unique(return_inverse=True)
    total = torch.zeros(len(uniq), dtype=vals.dtype).index_add_(0, inv, vals)
    return uniq // n_ids, uniq % n_ids, total


def top_by_row(rows, ids, vals, n_rows: int, k: int, score=None) -> tuple:
    """([n_rows, k] ids, vals): each row's k entries by largest score (default |vals|), -1 and NaN where it has fewer (theirs)."""
    score = vals.abs() if score is None else score
    first = score.argsort(descending=True, stable=True)
    order = first[rows[first].argsort(stable=True)]
    r = rows[order]
    counts = torch.bincount(r, minlength=n_rows)
    rank = torch.arange(len(r)) - (counts.cumsum(0)[r] - counts[r])
    keep = rank < k
    out_i, out_v = torch.full((n_rows, k), -1, dtype=ids.dtype), torch.full((n_rows, k), float('nan'), dtype=vals.dtype)
    out_i[r[keep], rank[keep]], out_v[r[keep], rank[keep]] = ids[order][keep], vals[order][keep]
    return out_i, out_v


def fires_with(r, ids, n, rate, floor: float, n_ids: int, n_rows: int) -> tuple:
    """(ids, lift, co), [n_rows, TOP], from the (row, pole) pairs that fired together; n [n_rows] the firings a row has.
    A pole must fire at two of a row's firings, or at its one (theirs)."""
    rows, uids, total = merged(r, ids, torch.ones(len(ids)), n_ids)
    enough = total >= torch.minimum(n[rows], torch.tensor(2.0))
    rows, uids, total = rows[enough], uids[enough], total[enough]
    co = total / n[rows]
    lift = co / rate[uids].clamp_min(floor)
    wi, wl = top_by_row(rows, uids, lift, n_rows, TOP)
    return wi, wl, top_by_row(rows, uids, co, n_rows, TOP, score=lift)[1]


def head_list(cols: dict, name: str, mean: torch.Tensor, H: int, silent: torch.Tensor) -> None:
    """<name>_head_layer, <name>_head, <name>_head_share: the TOP largest |mean share| of mean [rows, heads] (theirs)."""
    v, i = mean.abs().topk(min(TOP, mean.shape[1]), dim=1)
    pad = TOP - v.shape[1]
    ids = torch.nn.functional.pad(i, (0, pad), value=-1)
    share = torch.nn.functional.pad(mean.gather(1, i), (0, pad), value=float('nan'))
    ids[silent], share[silent] = -1, float('nan')
    cols[f'{name}_head_layer'] = C.fixed(torch.where(ids >= 0, ids // H, -1).to(torch.int16))
    cols[f'{name}_head'] = C.fixed(torch.where(ids >= 0, ids % H, -1).to(torch.int16))
    cols[f'{name}_head_share'] = C.fixed(share)


def pole_list(cols: dict, name: str, ids: torch.Tensor, value: torch.Tensor, value_name: str, f: int) -> None:
    """<name>_layer, <name>_neuron, <name>_pole, <name>_<value_name> from pole ids layer * 2f + row, -1 for none (theirs)."""
    ok = ids >= 0
    layer, row = ids.div(2 * f, rounding_mode='floor'), ids % (2 * f)
    cols[f'{name}_layer'] = C.fixed(torch.where(ok, layer, -1).to(torch.int16))
    cols[f'{name}_neuron'] = C.fixed(torch.where(ok, row % f, -1).to(torch.int16))
    cols[f'{name}_pole'] = C.fixed(torch.where(ok, 1 - 2 * (row // f), 0).to(torch.int8))
    cols[f'{name}_{value_name}'] = C.fixed(value.float())


def layer_table(plan: IO.Plan, out: IO.Out, M: int, done: np.ndarray, rate: torch.Tensor, floor: float) -> tuple:
    f, H, nc = out.n_ff, out.n_head, out.n_ctx
    lay = plan.layer(M)
    doc, val = np.asarray(lay['top_doc'])[:, :nc], np.asarray(lay['top_val'])[:, :nc]
    valid = out.slots(M)  # [2f, n_ctx]: the slots holding a processed firing
    planned = (val > 0) & done[doc]
    if (valid & ~planned).any():
        sys.exit(f'L{M}: processed slots outside the plan\'s firings')
    if int(out.meta.get('src_per_layer', '-1')) < 0 and not np.array_equal(valid, planned):
        print(f'L{M}: warning: {int((planned & ~valid).sum())} planned firings of done documents were not processed', flush=True)
    dense = torch.from_numpy(np.asarray(out.dense(M)).copy())
    n_raw = dense[:, 0]
    if not torch.equal(n_raw, torch.from_numpy(valid.sum(1)).float()):
        bad = int((n_raw != torch.from_numpy(valid.sum(1)).float()).sum())
        sys.exit(f'L{M}: {bad} poles whose dense count differs from their processed slots (an interrupted commit?)')
    n = n_raw.clamp_min(1)
    cols = C.neuron_keys(M, f)
    cols['n_contexts'] = pa.array(n_raw.numpy().astype(np.int16), pa.int16())
    cols['emb_share'] = pa.array((dense[:, 1] / n).numpy())
    cols['neurons_share'] = pa.array((dense[:, 2] / n).numpy())
    mean_heads = dense[:, 4:] / n[:, None]
    cols['heads_share'] = pa.array(mean_heads.sum(1).numpy())
    head_list(cols, 'driven', mean_heads, H, n_raw == 0)
    row, slot = np.nonzero(valid)
    if len(row):
        ids, vals = out.driven(M)
        di_, dv_ = torch.from_numpy(np.asarray(ids)[row, slot]), torch.from_numpy(np.asarray(vals)[row, slot])  # [m, rank]
        r = torch.from_numpy(row)[:, None].expand_as(di_).flatten()
        di_, dv_ = di_.flatten(), dv_.flatten()
        ok = di_ >= 0
        rows, uids, total = merged(r[ok], di_[ok], dv_[ok], M * 2 * f)
        di, dv = top_by_row(rows, uids, total / n[rows], 2 * f, TOP)
        w = torch.from_numpy(np.asarray(out.with_(M))[row, slot])  # [m, rank_with]
        wr = torch.from_numpy(row)[:, None].expand_as(w).flatten()
        w = w.flatten()
        ok = w >= 0
        wi, wl, wc = fires_with(wr[ok], w[ok], n, rate, floor, M * 2 * f, 2 * f)
    else:
        di, dv, wi = torch.full((2 * f, TOP), -1), torch.full((2 * f, TOP), float('nan')), torch.full((2 * f, TOP), -1)
        wl, wc = torch.full((2 * f, TOP), float('nan')), torch.full((2 * f, TOP), float('nan'))
    pole_list(cols, 'driven', di, dv, 'share', f)
    pole_list(cols, 'with', wi, wl, 'lift', f)
    cols['with_co'] = C.fixed(wc.float())
    tot = n_raw.sum().clamp_min(1)
    fired = n_raw > 0
    summary = {'firings': int(n_raw.sum()), 'err': float(dense[fired, 3].max()) if fired.any() else float('nan'),
               'emb': float(dense[:, 1].sum() / tot), 'neurons': float(dense[:, 2].sum() / tot),
               'heads': float(dense[:, 4:].sum() / tot)}
    return cols, summary


def run(a) -> None:
    plan, out = IO.Plan(a.plan), IO.Out(a.out)
    done = out.done()
    layers = [M for M in (C.parse_layers(a.layers) if a.layers else out.source_layers) if M in out.source_layers]
    rate = torch.from_numpy(plan.rates().reshape(-1).astype(np.float32))  # [L * 2f], indexed by pole id
    floor = 1.0 / plan.n_tokens  # theirs: 1 / every position of the corpus
    print(f'{out.dir}: {int(done.sum())}/{out.n_docs} documents done; source layers {layers[0] if layers else "-"}..'
          f'{layers[-1] if layers else "-"}', flush=True)
    summary = {}
    path = SUMMARY / f'sources_{C.SLUG}.json'
    if path.exists() and not a.no_summary:
        summary = {int(k): v for k, v in json.loads(path.read_text()).items()}
    for M in layers:
        t0 = time.perf_counter()
        cols, s = layer_table(plan, out, M, done, rate, floor)
        summary[M] = s
        meta = {'tool_out': str(out.dir), 'plan': a.plan, 'n_ctx': out.n_ctx, 'rank': out.rank, 'rank_with': out.rank_with,
                'docs_done': int(done.sum())}
        C.write(cols, C.neuron_table('sources', M), meta)
        print(f'{time.strftime("%H:%M:%S")} L{M}: {s["firings"]} firings, emb {s["emb"]:.3f} heads {s["heads"]:.3f} '
              f'neurons {s["neurons"]:.3f}, largest |sum - 1| {s["err"]:.2e} ({time.perf_counter() - t0:.0f}s)', flush=True)
    if not a.no_summary and layers:
        SUMMARY.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: summary[k] for k in sorted(summary)}))
        lines = [f'sources, {C.SLUG}: per layer, the firings split, each kind of source\'s mean share and the split\'s '
                 f'largest error (|emb + heads + neurons - 1| over the firings)', '',
                 'layer  firings    emb    heads  neurons  largest error']
        for M in sorted(summary):
            s = summary[M]
            lines.append(f'L{M:<4d} {s["firings"]:8d}  {s["emb"]:6.3f}  {s["heads"]:6.3f}  {s["neurons"]:6.3f}  {s["err"]:.2e}')
        (SUMMARY / f'sources_{C.SLUG}.log').write_text('\n'.join(lines) + '\n')
        print('\n'.join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True, help='jlens-firings --out directory')
    ap.add_argument('--plan', default=str(C.ROOT / 'neuronlens' / 'stage5' / 'plan.bin'))
    ap.add_argument('--layers')
    ap.add_argument('--threads', type=int, default=48)
    ap.add_argument('--no-summary', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    with torch.no_grad():
        run(a)


if __name__ == '__main__':
    main()
