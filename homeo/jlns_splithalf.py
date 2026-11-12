#!/usr/bin/env python3
"""Split-half reliability of a lens fitted in two shards (jlens-fit --shard 0/2 and 1/2: even and odd windows).

Per block: || J_even - J_odd || / || J || (Frobenius), with J_x = M_x / n_positions_x and J the pooled mean. This is
neuron-lens's `Accumulator.split_half` (their release reports it per lens and target). For random probing it measures
probe and window noise together; for --basis it measures the window sample alone.

usage: jlns_splithalf.py SHARD0 SHARD1 [--json OUT]
"""
import json
import struct
import sys

import torch  # noqa: F401  (numpy on this box needs torch's libz loaded first)
import numpy as np


def header(path):
    with open(path, 'rb') as f:
        magic, ver, ne, nl = struct.unpack('<4I', f.read(16))
        n_probes, n_pos = struct.unpack('<2Q', f.read(16))
    if magic != 0x4A4C4E53 or ver != 2:
        sys.exit(f'{path}: not a version-2 .jlns accumulator')
    return ne, nl, n_probes, n_pos


def main():
    args = sys.argv[1:]
    out = None
    if '--json' in args:
        i = args.index('--json')
        out = args[i + 1]
        del args[i:i + 2]
    if len(args) != 2:
        sys.exit(__doc__)
    (ne, nl, p0, n0), (ne1, nl1, p1, n1) = header(args[0]), header(args[1])
    if (ne, nl) != (ne1, nl1):
        sys.exit('shape mismatch')
    a = np.memmap(args[0], dtype=np.float32, mode='r', offset=32, shape=(nl, ne * ne))
    b = np.memmap(args[1], dtype=np.float32, mode='r', offset=32, shape=(nl, ne * ne))
    sh = []
    for layer in range(nl):
        x, y = a[layer].astype(np.float64), b[layer].astype(np.float64)
        pooled = np.linalg.norm(x + y) / (n0 + n1)
        sh.append(float(np.linalg.norm(x / n0 - y / n1) / pooled) if pooled > 0 else float('nan'))
    print(f'split-half (|J_even - J_odd| / |J|), {p0}+{p1} probes, {n0}+{n1} positions:')
    print('  ' + '  '.join(f'L{layer}: {sh[layer]:.3f}' for layer in range(0, nl, 5)))
    if out:
        with open(out, 'w') as f:
            json.dump({'shards': args, 'probes': [p0, p1], 'positions': [n0, n1], 'split_half': sh}, f, indent=1)


if __name__ == '__main__':
    main()
