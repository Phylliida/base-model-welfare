#!/usr/bin/env python3
"""Identity control variate for a random-probe R-lens (or J-lens) accumulator: writes OUT with every block
J_l' = J_l - beta_l (J_T - I), beta_l = tr(J_l) / d, T the target block.

Why: each probe u adds J_w^T u u^T, and the target block is exactly (1/N) sum u u^T (its expectation is I), so the
subtraction keeps the estimate unbiased while removing the probes' sampling noise in J's identity part. On the R-lens
v2 halves the best scalar coefficient per block equalled the mean diagonal (2026-11-12), and the split-half fell from
0.71 to 0.60 at block 40, 0.62 to 0.30 at block 50 and 0.60 to 0.12 at block 58. The target block becomes I exactly.
The trailer is copied with next_chunk set to the not-resumable marker, so no fit continues on the corrected file.
Not for --basis fits (no probe noise) or S/K files (their probes live on the input side; the same idea needs block -1).

usage: jlns_cv.py IN.jlns OUT.jlns
"""
import os
import struct
import sys

import torch  # noqa: F401  (numpy on this box needs torch's libz loaded first)
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jlns_merge import MAGIC, TMAGIC, NOT_RESUMABLE, read_meta  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = sys.argv[1:]
    m = read_meta(src)
    if m['kind'] not in (0, 1):
        sys.exit(f'{src}: kind {m["kind"]}; the control variate is for R/J-lens (output-side probe) fits')
    if m['site'] != 0:
        sys.exit(f'{src}: an MLP-input (.mid) fit; its last block is not the sampled identity, so the control variate does not apply')
    ne, nl, pos, T = m['ne'], m['nl'], m['n_pos'], m['target']
    D = ne * ne
    a = np.memmap(src, dtype=np.float32, mode='r', offset=32, shape=(nl, D))
    noise = a[T].astype(np.float64) - 0.0
    noise[::ne + 1] -= pos                                   # M_T - pos I = pos (J_T - I)
    off = np.abs(noise.reshape(ne, ne) - noise.reshape(ne, ne).T).max() / np.abs(noise).max()
    print(f'{src}: target block {T}, {m["n_probes"]} probes, {pos} positions; identity-noise |J_T - I| = '
          f'{np.linalg.norm(noise) / pos:.2f} (d/sqrt(N) = {ne / np.sqrt(m["n_probes"]):.2f}), asymmetry {off:.1e}')
    if off > 1e-3:
        sys.exit('target block is not symmetric: not a probe-noise matrix; refusing')
    tmp = out + '.tmp'
    with open(tmp, 'wb') as g:
        g.write(struct.pack('<4I', MAGIC, 2, ne, nl))
        g.write(struct.pack('<2Q', m['n_probes'], pos))
        for layer in range(nl):
            x = a[layer].astype(np.float64)
            if np.any(x[:4]):
                beta = x[::ne + 1].mean() / pos
                x = x - beta * noise
                if layer % 10 == 0 or layer == T:
                    print(f'  block {layer}: beta {beta:.3f}', flush=True)
            g.write(x.astype(np.float32).tobytes())
        g.write(struct.pack('<I4iQ5i', TMAGIC, m['skip'], m['xpos'], T, m['n_tokens'], NOT_RESUMABLE, m['kind'], 0, 1,
                            m['site'], m['rules']))
    os.replace(tmp, out)
    print(f'done -> {out}')


if __name__ == '__main__':
    main()
