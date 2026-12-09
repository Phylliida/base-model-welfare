#!/usr/bin/env python3
"""Add up .jlns lens accumulators fitted in parts (jlens-fit --shard i/n, one process per GPU) into one file.

The files must be fits of the same estimator: same n_embd / n_layer and the same config trailer (skip_first, xpos,
target_layer, n_tokens, lens kind, site: block outputs or MLP inputs, rules: --qk-norm-true or not). Sharded parts must be exactly the shards 0..n-1 of one n (each once). Matrices and
the probe / position counts are summed block by block (in float64, written as float32), so the result reads like a
single fit; the trailer gets shard 0 of 1 and, as next_chunk, the window N the shards' coverage ends at: every window
below N done by its shard and none at or above it (a finished fit: all of them). When the shards stopped at uneven
progress no such N exists (resuming from any value would skip or double-count windows), so next_chunk gets the
not-resumable marker 0x7fffffff, which jlens-fit refuses to resume from. Writes atomically (OUT.tmp, then rename).

usage: jlns_merge.py OUT IN1 IN2 [...]
"""
import os
import struct
import sys

import torch  # noqa: F401  (numpy on this box needs torch's libz loaded first)
import numpy as np

MAGIC, TMAGIC = 0x4A4C4E53, 0x544C4E53
NOT_RESUMABLE = 0x7fffffff  # jlens-fit's ACC_NOT_RESUMABLE
KINDS = {-1: 'unrecorded', 0: 'J-lens', 1: 'R-lens', 2: 'S-lens', 3: 'K-lens'}


def read_meta(path):
    with open(path, 'rb') as f:
        magic, ver, ne, nl = struct.unpack('<4I', f.read(16))
        if magic != MAGIC or ver != 2:
            sys.exit(f'{path}: not a version-2 .jlns accumulator')
        n_probes, n_pos = struct.unpack('<2Q', f.read(16))
        f.seek(32 + nl * ne * ne * 4)
        t = f.read()
    if len(t) < 28 or struct.unpack('<I', t[:4])[0] != TMAGIC:
        sys.exit(f'{path}: no config trailer; refusing to merge fits whose estimator cannot be checked')
    skip, xpos, target, n_tokens = struct.unpack('<4i', t[4:20])
    next_chunk, = struct.unpack('<Q', t[20:28])
    kind = struct.unpack('<i', t[28:32])[0] if len(t) >= 32 else -1
    shard, n_shards = struct.unpack('<2i', t[32:40]) if len(t) >= 40 else (0, 1)
    site = struct.unpack('<i', t[40:44])[0] if len(t) >= 44 else 0
    rules = struct.unpack('<i', t[44:48])[0] if len(t) >= 48 else 0  # 1: jlens-fit --qk-norm-true
    return dict(ne=ne, nl=nl, n_probes=n_probes, n_pos=n_pos, skip=skip, xpos=xpos, target=target, n_tokens=n_tokens,
                next_chunk=next_chunk, kind=kind, shard=shard, n_shards=n_shards, site=site, rules=rules)


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    out, ins = sys.argv[1], sys.argv[2:]
    metas = [read_meta(p) for p in ins]
    keys = ('ne', 'nl', 'skip', 'xpos', 'target', 'n_tokens', 'kind', 'site', 'rules')
    for p, m in zip(ins[1:], metas[1:]):
        diff = [k for k in keys if m[k] != metas[0][k]]
        if diff:
            sys.exit(f'{p} differs from {ins[0]} in {diff}')
    m0 = metas[0]
    if any(m['n_shards'] > 1 for m in metas):
        ns = {m['n_shards'] for m in metas}
        got = sorted(m['shard'] for m in metas)
        if len(ns) != 1 or got != list(range(ns.pop())):
            sys.exit(f'sharded parts must be shards 0..n-1 of one n, each once; got {[(m["shard"], m["n_shards"]) for m in metas]}')
    # next_chunk c of shard s of n: its windows below c are done; its first window not done is c rounded up to s mod n
    n_sh = m0['n_shards'] if any(m['n_shards'] > 1 for m in metas) else 0
    if n_sh:
        undone = [m['next_chunk'] + (m['shard'] - m['next_chunk']) % n_sh for m in metas]
        cover = min(undone)
        if max(undone) - n_sh >= cover:  # a shard has done a window at or above where another one stopped
            print(f'shards at uneven progress (first undone windows {undone}): the merged file is not resumable')
            cover = NOT_RESUMABLE
    else:
        print('unsharded parts: the merged file is not resumable')
        cover = NOT_RESUMABLE
    ne, nl = m0['ne'], m0['nl']
    n_probes = sum(m['n_probes'] for m in metas)
    n_pos = sum(m['n_pos'] for m in metas)
    print(f'{KINDS.get(m0["kind"], m0["kind"])}{" (MLP inputs)" if m0["site"] else ""}, {nl} blocks x {ne}^2, xpos {m0["xpos"]}, skip {m0["skip"]}, window {m0["n_tokens"]}: '
          f'{len(ins)} parts, {n_probes} probes, {n_pos} positions -> {out}')
    D = ne * ne
    files = [open(p, 'rb') for p in ins]
    for f in files:
        f.seek(32)
    tmp = out + '.tmp'
    with open(tmp, 'wb') as g:
        g.write(struct.pack('<4I', MAGIC, 2, ne, nl))
        g.write(struct.pack('<2Q', n_probes, n_pos))
        for layer in range(nl):
            acc = np.zeros(D, dtype=np.float64)
            for f in files:
                a = np.frombuffer(f.read(D * 4), dtype=np.float32)
                if a.size != D:
                    sys.exit('short file')
                if not np.isfinite(a).all():
                    sys.exit(f'non-finite values in block {layer} of {f.name}')
                acc += a
            g.write(acc.astype(np.float32).tobytes())
        g.write(struct.pack('<I4iQ5i', TMAGIC, m0['skip'], m0['xpos'], m0['target'], m0['n_tokens'],
                            cover, m0['kind'], 0, 1, m0['site'], m0['rules']))
    for f in files:
        f.close()
    os.replace(tmp, out)
    print('done')


if __name__ == '__main__':
    main()
