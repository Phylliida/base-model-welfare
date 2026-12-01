#!/usr/bin/env python3
"""Stage 5 of the neuron-lens port, step 1: the plan `jlens-firings` reads (stage5_io.py has the format).

Per pole (+ poles of neurons 0..f-1, then - poles), from the stage-2 activation pass: the top documents by the
document's extreme (top_doc, top_pos, top_val, K of them), act_top and rate, defined as their
`scripts/06_activations.py` `_neuron_layer` does (ported, MIT License, Copyright (c) 2026 a9lim and treetowntree):
- act_top = the median of the top TYPICAL = 24 values (torch's median: the lower of the two middle values), >= 0;
- rate = the share of positions (>= 1) past act_top / 4, linear between the quarter-octave grid points (`past`,
  `interp`).
Source: the neurons/acts tables when every layer has one with these columns (`--from acts`), else the homeo-neurons
state files (neuronlens/acts/neurons.s{0,1}.bin, merged by neurons_query.State).

Note: edges.act_tops() takes np.nanmedian (the mean of the two middle values); theirs and this plan take the lower one.

usage (from ~/prog/llm-tests): python3 base-model-welfare/homeo/neuronlens/firings_plan.py [--out neuronlens/stage5/plan.bin]
       [--from auto|state|acts] [--n-ctx 5]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neuronlens import common as C  # noqa: E402
from neuronlens import stage5_io as IO  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

TYPICAL = 24   # act_top: median over the top this many documents (theirs)
N_CONTEXTS = 5  # source firings per pole (theirs)
EDGES = torch.tensor([0.0] + [2.0 ** (k / 4) for k in range(-40, 41)])  # theirs (float32)
STATES = [C.ROOT / 'neuronlens' / 'acts' / f'neurons.s{s}.bin' for s in (0, 1)]
ACT_COLS = ['top_doc', 'top_pos', 'top_val', 'act_top', 'rate']


def past(counts: torch.Tensor) -> torch.Tensor:
    """Counts past each grid point from bin counts (bins on dim -2) (theirs)."""
    return counts.flip(-2).cumsum(-2).flip(-2)[..., 1:, :]


def interp(E: torch.Tensor, n, t: torch.Tensor) -> torch.Tensor:
    """The share past `t` [k] from counts past the grid `E` [len(EDGES), k], linear between points (theirs)."""
    edges = EDGES.to(t.dtype)
    i = (torch.searchsorted(edges, t.contiguous(), right=True) - 1).clamp(0, len(edges) - 2)
    w = ((t - edges[i]) / (edges[i + 1] - edges[i])).clamp(0, 1)
    e = E.gather(0, i[None]).squeeze(0) * (1 - w) + E.gather(0, (i + 1)[None]).squeeze(0) * w
    return e / n


def act_top_of(val: torch.Tensor) -> torch.Tensor:
    """[2f]: the median of the top TYPICAL values per row (torch's lower median), >= 0. val [2f, K] float32."""
    return val[:, :TYPICAL].median(1).values.clamp_min(0)


def from_state():
    sys.path.insert(0, str(C.ROOT / 'base-model-welfare' / 'homeo'))
    from neurons_query import State
    st = State([str(p) for p in STATES])
    n = st.n_positions
    files = [(p, nd) for p, w, nd in st.files]
    window = st.files[0][1]
    assert all(w == window for _, w, _ in st.files)

    def layers():
        for L in range(st.n_layer):
            _, _, cnt, tv, td, tp = st.layer(L)
            val = torch.from_numpy(np.concatenate([tv[0], tv[1]])).float()  # [2f, K]
            if not torch.isfinite(val[:, :TYPICAL]).all():
                sys.exit(f'layer {L}: fewer than {TYPICAL} top documents for some pole')
            at = act_top_of(val)
            E = past(torch.from_numpy(cnt).double())  # [2, 82, f]
            rate = torch.cat([interp(E[p], n, at[p * st.n_ff:(p + 1) * st.n_ff].double()) for p in (0, 1)]).float()
            yield (np.concatenate([td[0], td[1]]).astype(np.int32), np.concatenate([tp[0], tp[1]]).astype(np.int16),
                   val.numpy(), at.numpy(), rate.numpy())
    return st.n_ff, st.topk, window, files, n, st.n_layer, layers()


def from_acts():
    sys.path.insert(0, str(C.ROOT / 'base-model-welfare' / 'homeo'))
    from neurons_query import State
    st = State([str(p) for p in STATES])  # only for the corpus layout (files, positions)
    files = [(p, nd) for p, w, nd in st.files]
    window = st.files[0][1]
    first = pq.read_table(C.neuron_table('acts', 0), columns=['top_doc'])
    K = first.column(0).type.list_size

    def layers():
        for L in range(C.N_LAYER):
            t = pq.read_table(C.neuron_table('acts', L), columns=ACT_COLS)
            col = lambda name: t.column(name).combine_chunks().flatten().to_numpy().reshape(len(t), -1)
            yield (col('top_doc').astype(np.int32), col('top_pos').astype(np.int16), col('top_val').astype(np.float32),
                   t.column('act_top').to_numpy().astype(np.float32), t.column('rate').to_numpy().astype(np.float32))
    return C.N_FF, K, window, files, st.n_positions, C.N_LAYER, layers()


def acts_ready() -> bool:
    for L in range(C.N_LAYER):
        p = C.neuron_table('acts', L)
        if not p.exists() or not set(ACT_COLS) <= set(pq.read_schema(p).names):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=str(C.ROOT / 'neuronlens' / 'stage5' / 'plan.bin'))
    ap.add_argument('--from', dest='src', default='auto', choices=('auto', 'state', 'acts'))
    ap.add_argument('--n-ctx', type=int, default=N_CONTEXTS)
    a = ap.parse_args()
    src = a.src if a.src != 'auto' else ('acts' if acts_ready() else 'state')
    t0 = time.perf_counter()
    n_ff, K, window, files, n_pos, n_layer, layers = (from_acts if src == 'acts' else from_state)()
    n_tokens = sum(nd for _, nd in files) * window
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    IO.write_plan(a.out, n_ff, K, a.n_ctx, window, files, n_pos, n_tokens, layers)
    p = IO.Plan(a.out)
    print(f'{a.out}: from {src}, {p.n_layer} layers x {2 * p.n_ff} poles x K={p.K}, n_ctx {p.n_ctx}, {p.n_docs} documents '
          f'of {p.window}, {p.n_positions} positions >= 1, {p.n_tokens} tokens; {time.perf_counter() - t0:.0f}s')


if __name__ == '__main__':
    main()
