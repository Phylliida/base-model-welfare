#!/usr/bin/env python3
"""Analysis of jlens-fit --window-norms output: per window, per block, an estimate of |J_w| / n_valid (J_w the window's
position-summed Jacobian; S: embeddings -> block l, R: block l -> target).

A random-probe lens's noise variance is proportional to sum_w |J_w|^2 (each probe's rank-1 term carries |J_w|^2 d), and
the window-sampling noise of an exact fit grows with the same tail; so the question is how concentrated that sum is.
Per block: quantiles, the share of sum |J_w|^2 in the top 1 / 5 / 10 % of windows, the even / odd split, the
correlation with token diversity; then the top windows with a text snippet.

usage: window_norms_analysis.py PREFIX [--top N]   (reads PREFIX.s0.tsv, PREFIX.s1.tsv; e.g. runs/lens_diag/window_norms_S)
"""
import sys

import torch  # noqa: F401  (numpy on this box needs torch's libz loaded first)
import numpy as np

ROOT = '/home/bepis/prog/llm-tests/'


def load(prefix):
    rows = []
    for s in (0, 1):
        try:
            rows += [line.split('\t') for line in open(f'{prefix}.s{s}.tsv') if line.strip()]
        except FileNotFoundError:
            pass
    rows.sort(key=lambda r: int(r[0]))
    return np.array([int(r[0]) for r in rows]), np.array([[float(x) for x in r[1:]] for r in rows])


def text_stats(chunks):
    ids = np.fromfile(ROOT + 'data/mixed_ids.bin', dtype=np.int32)
    win = np.stack([ids[c * 128:(c + 1) * 128] for c in chunks])
    distinct = np.array([len(np.unique(w)) for w in win]) / 128
    periodic = np.array([max((w[p:] == w[:-p]).mean() for p in range(1, 9)) for w in win])
    # copyability over the scored positions [16, 127): the share of tokens already seen earlier in the window, and of
    # bigrams already seen (what induction / copying heads latch onto)
    def seen(w):
        return np.mean([w[t] in set(w[:t]) for t in range(16, 127)])
    def bigram(w):
        bg = list(zip(w[:-1], w[1:]))
        return np.mean([bg[t - 1] in set(bg[:t - 1]) for t in range(16, 127)])
    rep = np.array([seen(w) for w in win])
    big = np.array([bigram(w) for w in win])
    return win, distinct, periodic, rep, big


def vocab():
    sys.path.insert(0, ROOT + 'llama.cpp/gguf-py')
    from gguf import GGUFReader
    r = GGUFReader('/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf')
    f = r.fields['tokenizer.ggml.tokens']
    return [bytes(f.parts[i]).decode('utf-8', errors='replace') for i in f.data]


def main():
    args = sys.argv[1:]
    top = 15
    if '--top' in args:
        i = args.index('--top')
        top = int(args[i + 1])
        del args[i:i + 2]
    prefix = args[0]
    chunks, X = load(prefix)
    nb = X.shape[1]
    print(f'{prefix}: {len(chunks)} windows, {nb} blocks; non-finite entries: {int((~np.isfinite(X)).sum())}')
    X = np.where(np.isfinite(X), X, np.nan)
    win, distinct, periodic, rep, big = text_stats(chunks)
    odd = chunks % 2 == 1
    blocks = [b for b in (0, 2, 5, 10, 20, 30, 40, 50, nb - 1) if b < nb]
    print(' block |  median     p90     p99     max | share of sum|J|^2 in top 1% / 5% / 10% | odd share | corr(log|J|, distinct)')
    for b in blocks:
        x = X[:, b]
        ok = np.isfinite(x)
        x2 = np.sort(x[ok] ** 2)[::-1]
        tot = x2.sum()
        sh = [x2[:max(1, int(len(x2) * q))].sum() / tot for q in (0.01, 0.05, 0.10)]
        oddsh = np.nansum(x[odd] ** 2) / np.nansum(x ** 2)
        corr = np.corrcoef(np.log(x[ok]), distinct[ok])[0, 1]
        q = np.nanpercentile(x, [50, 90, 99, 100])
        print(f' {b:5d} | {q[0]:7.3g} {q[1]:7.3g} {q[2]:7.3g} {q[3]:7.3g} | {sh[0]:.2f} / {sh[1]:.2f} / {sh[2]:.2f}{"":19s} | {oddsh:.2f}      | {corr:+.2f}')
    # by copyability quartile (bigram repeats): each quartile's share of sum |J_w|^2 (an even spread would be 0.25 each)
    qs = np.quantile(big, [0.25, 0.5, 0.75])
    bucket = np.digitize(big, qs)
    print(f'\nbigram-repeat quartiles: edges {np.round(qs, 3).tolist()}; share of sum|J_w|^2 per quartile (low -> high copyability):')
    for b in blocks:
        x2 = np.nan_to_num(X[:, b] ** 2)
        print(f'  block {b:2d}: ' + '  '.join(f'{x2[bucket == k].sum() / x2.sum():.2f}' for k in range(4))
              + f'   corr(log|J|, bigram repeats) {np.corrcoef(np.log(np.nan_to_num(X[:, b], nan=1.0) + 1e-30), big)[0, 1]:+.2f}'
              + f'   corr(log|J|, seen-token share) {np.corrcoef(np.log(np.nan_to_num(X[:, b], nan=1.0) + 1e-30), rep)[0, 1]:+.2f}')
    # rank windows by their total share across the deeper half of the blocks
    deep = list(range(nb // 3, nb))
    score = np.nansum((X[:, deep] / np.nanmedian(X[:, deep], axis=0)) ** 2, axis=1)
    order = np.argsort(-score)
    voc = vocab()
    print(f'\ntop {top} windows by sum over blocks {deep[0]}-{deep[-1]} of (|J_w| / median)^2:')
    for k in order[:top]:
        c = chunks[k]
        txt = ''.join(voc[t] for t in win[k]).replace('Ġ', ' ').replace('Ċ', '\\n')
        print(f'  window {c:5d} ({"odd" if c % 2 else "even"}): score {score[k]:9.3g}, distinct {distinct[k]:.2f}, periodic {periodic[k]:.2f}, '
              f'bigram rep {big[k]:.2f}  {txt[:100]!r}')


if __name__ == '__main__':
    main()
