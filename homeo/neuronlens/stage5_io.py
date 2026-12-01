"""File formats of stage 5 (firings and sources) of the neuron-lens port: the plan that `jlens-firings` reads, and the
raw arrays it writes. Shared by firings_plan.py, firings.py, sources.py and test_stage5.py.

Plan (written by firings_plan.py, little endian):
  header: u32 magic 0x35504C4E ("NLP5"), u32 version 1, u32 n_layer, u32 n_ff, u32 K, u32 n_ctx, u32 window,
          u32 n_files, u64 n_docs, u64 n_positions (positions >= 1, the rate denominator), u64 n_tokens (every position,
          the fires-with rate floor's denominator), then per file u64 n_docs, u32 path length, path bytes;
          zero padding to a multiple of 64 bytes.
  per layer (+ poles of neurons 0..f-1, then - poles: 2f rows):
          top_doc i32[2f][K], top_pos i16[2f][K], top_val f32[2f][K] (pole-signed, descending), act_top f32[2f],
          rate f32[2f].
  Firings are the (row, k) with top_val > 0; source firings those with k < n_ctx among them.

Tool output directory (`jlens-firings --out DIR`, raw little-endian arrays, all mmap-able):
  meta.txt               key=value lines (shapes, settings)
  done.u8                [n_docs] 1 once a document is fully processed
  rec.f32                [L][2f][K][4]: r_g.x, r_u.x (the gate / up rows times ffn_norm's gamma, against h_mid), mean(x^2),
                         s_pf (post_ffw_norm's scale) at each firing; valid where the firing's document is done
  sums.LXX.f32           [3][2f][d]: per pole, the sums over its firings of h_mid/rms, mlp/rms, h_final/rms(h_final)
  src.LXX.dense.f32      [2f][4 + (M+1)H]: n (source firings done), sum of emb shares, sum of neuron shares, max |sum - 1|,
                         then the sums of the head shares (layers 0..M, head-major within a layer)
  src.LXX.driven.bin     [2f][n_ctx][rank] of (i32 pole id, f32 share): each firing's top-`rank` neuron sources by |share|
                         (pole id = layer * 2f + row, the row by the sign of the source's activation); -1 empty
  src.LXX.with.i32       [2f][n_ctx][rank_with]: each firing's fires-with candidates (pole ids), -1 padded
  src.LXX.slot.u8        [2f][n_ctx]: 1 where the firing slot was processed (driven / with written, dense summed)
"""
import os
import struct
from pathlib import Path

import torch  # noqa: F401  (numpy on this box needs torch's libz loaded first)
import numpy as np

PLAN_MAGIC, PLAN_VERSION = 0x35504C4E, 1


def write_plan(path, n_ff: int, K: int, n_ctx: int, window: int, files: list, n_positions: int, n_tokens: int,
               layers) -> None:
    """`files`: [(path, n_docs)]; `layers`: an iterable over every layer of (top_doc [2f, K] i32, top_pos [2f, K] i16,
    top_val [2f, K] f32, act_top [2f] f32, rate [2f] f32), written as it is produced."""
    layers = iter(layers)
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    n_docs = sum(n for _, n in files)
    with open(tmp, 'wb') as f:
        first = next(layers)
        n_layer_pos = 8  # patched at the end
        f.write(struct.pack('<8I', PLAN_MAGIC, PLAN_VERSION, 0, n_ff, K, n_ctx, window, len(files)))
        f.write(struct.pack('<3Q', n_docs, n_positions, n_tokens))
        for p, n in files:
            b = str(p).encode()
            f.write(struct.pack('<QI', n, len(b)) + b)
        f.write(b'\0' * ((-f.tell()) % 64))
        n_layer = 0
        for lay in _chain(first, layers):
            doc, pos, val, act_top, rate = lay
            assert doc.shape == (2 * n_ff, K) and pos.shape == doc.shape and val.shape == doc.shape
            f.write(np.ascontiguousarray(doc, dtype='<i4').tobytes())
            f.write(np.ascontiguousarray(pos, dtype='<i2').tobytes())
            f.write(np.ascontiguousarray(val, dtype='<f4').tobytes())
            f.write(np.ascontiguousarray(act_top, dtype='<f4').tobytes())
            f.write(np.ascontiguousarray(rate, dtype='<f4').tobytes())
            n_layer += 1
        f.seek(n_layer_pos)
        f.write(struct.pack('<I', n_layer))
    os.replace(tmp, path)


def _chain(first, rest):
    yield first
    yield from rest


class Plan:
    """The plan, memory-mapped: `layer(L)` -> dict of top_doc, top_pos, top_val [2f, K], act_top, rate [2f]."""

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, 'rb') as f:
            magic, ver, self.n_layer, self.n_ff, self.K, self.n_ctx, self.window, n_files = struct.unpack('<8I', f.read(32))
            if magic != PLAN_MAGIC or ver != PLAN_VERSION:
                raise SystemExit(f'{path}: not a stage-5 plan')
            self.n_docs, self.n_positions, self.n_tokens = struct.unpack('<3Q', f.read(24))
            self.files = []
            for _ in range(n_files):
                n, ln = struct.unpack('<QI', f.read(12))
                self.files.append((f.read(ln).decode(), n))
            off = f.tell()
            self.off = off + (-off) % 64
        f2, K = 2 * self.n_ff, self.K
        self.per_layer = f2 * K * 10 + f2 * 8

    def layer(self, L: int) -> dict:
        f2, K = 2 * self.n_ff, self.K
        o = self.off + L * self.per_layer
        out = {}
        for name, dt, n in (('top_doc', '<i4', f2 * K), ('top_pos', '<i2', f2 * K), ('top_val', '<f4', f2 * K),
                            ('act_top', '<f4', f2), ('rate', '<f4', f2)):
            a = np.memmap(self.path, dtype=dt, mode='r', offset=o, shape=(n,))
            out[name] = a.reshape(f2, K) if n == f2 * K else a
            o += n * np.dtype(dt).itemsize
        return out

    def rates(self) -> np.ndarray:
        """[L, 2f]: every pole's rate."""
        return np.stack([np.asarray(self.layer(L)['rate']) for L in range(self.n_layer)])

    def act_tops(self) -> np.ndarray:
        return np.stack([np.asarray(self.layer(L)['act_top']) for L in range(self.n_layer)])

    def doc_tokens(self, root) -> np.ndarray:
        """[n_docs, window] int32: every document's tokens (the windows of the plan's files, in order)."""
        out = []
        for p, n in self.files:
            p = Path(p) if os.path.isabs(p) else Path(root) / p
            out.append(np.fromfile(p, dtype=np.int32)[:n * self.window].reshape(n, self.window))
        return np.concatenate(out)


class Out:
    """The tool's output directory, memory-mapped."""

    def __init__(self, path):
        self.dir = Path(path)
        self.meta = {}
        for line in (self.dir / 'meta.txt').read_text().splitlines():
            if '=' in line:
                k, v = line.split('=', 1)
                self.meta[k.strip()] = v.strip()
        g = lambda k: int(self.meta[k])
        self.n_layer, self.n_ff, self.n_embd, self.n_head = g('n_layer'), g('n_ff'), g('n_embd'), g('n_head')
        self.K, self.n_ctx, self.rank, self.rank_with, self.n_docs = g('K'), g('n_ctx'), g('rank'), g('rank_with'), g('n_docs')
        self.firing_layers = _layers(self.meta.get('firing_layers', ''))
        self.source_layers = _layers(self.meta.get('source_layers', ''))
        self.rec_layers = _layers(self.meta.get('rec_layers', ''))

    def done(self) -> np.ndarray:
        return np.fromfile(self.dir / 'done.u8', dtype=np.uint8).astype(bool)

    def rec(self, L: int) -> np.ndarray:
        """[2f, K, 4]: r_g.x, r_u.x, mean(x^2), s_pf per firing of layer L."""
        f2, K = 2 * self.n_ff, self.K
        return np.memmap(self.dir / 'rec.f32', dtype='<f4', mode='r', offset=L * f2 * K * 16, shape=(f2, K, 4))

    def sums(self, L: int) -> np.ndarray:
        """[3, 2f, d]: before, mlp, pred sums."""
        return np.memmap(self.dir / f'sums.L{L:02d}.f32', dtype='<f4', mode='r', shape=(3, 2 * self.n_ff, self.n_embd))

    def dense(self, M: int) -> np.ndarray:
        return np.memmap(self.dir / f'src.L{M:02d}.dense.f32', dtype='<f4', mode='r',
                         shape=(2 * self.n_ff, 4 + (M + 1) * self.n_head))

    def driven(self, M: int) -> tuple:
        """([2f, n_ctx, rank] pole ids, shares)."""
        a = np.memmap(self.dir / f'src.L{M:02d}.driven.bin', dtype=np.dtype([('id', '<i4'), ('v', '<f4')]), mode='r',
                      shape=(2 * self.n_ff, self.n_ctx, self.rank))
        return a['id'], a['v']

    def slots(self, M: int) -> np.ndarray:
        """[2f, n_ctx] bool: the source-firing slots processed."""
        return np.fromfile(self.dir / f'src.L{M:02d}.slot.u8', dtype=np.uint8).reshape(2 * self.n_ff, self.n_ctx).astype(bool)

    def with_(self, M: int) -> np.ndarray:
        return np.memmap(self.dir / f'src.L{M:02d}.with.i32', dtype='<i4', mode='r',
                         shape=(2 * self.n_ff, self.n_ctx, self.rank_with))


def _layers(s: str) -> list:
    s = s.strip()
    if not s or s == 'none':
        return []
    out = []
    for part in s.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out
