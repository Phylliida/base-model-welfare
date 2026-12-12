"""Shared pieces of the GLM-4-32B-Base port of neuron-lens (notes/neuron-lens-port-plan.md): the GGUF weights, the
vocabulary and kept set, our .jlns lenses, and the catalog's table conventions.

The table helpers (`fixed`, `joined`, `put`, `neuron_keys`, `write`) and the kept-set rule are ported from
stdlogits/neuron-lens (`neuron_lens/catalog.py`), MIT License, Copyright (c) 2026 a9lim and treetowntree.

Conventions that differ from theirs and why:
- Weights come from the GGUF the rest of the stack uses (i1-Q4_K_S), dequantized to float32.
- The kept set counts the whole token files our activation pass draws from (data/mixed_ids.bin, the rollouts, and
  data/fineweb_ids.bin; 9.3M tokens, about 52k kept). The pass itself (`tools/homeo/homeo-neurons`) used their first
  1,970 and 6,000 windows of 256 tokens, only 2M tokens, which keeps only 28.6k (theirs: four activation corpora,
  whole documents, about 100k kept for a Qwen-sized vocabulary).
- Lenses are our fits (lensfit/*.jlns): M[i, j] summed over windows, J = M / n_positions, rows the output side.
"""
import functools
import os
import struct
import sys
from pathlib import Path

import torch  # noqa: F401  (numpy on this box needs torch's libz loaded first)
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, '/home/bepis/prog/llm-tests/llama.cpp/gguf-py')
# gguf's vocab.py imports mistral_common optionally but catches only ImportError; on this box mistral_common raises a
# RuntimeError (pydantic_extra_types wants pycountry). Marking it absent turns that into the ImportError gguf expects.
sys.modules.setdefault('mistral_common', None)
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

ROOT = Path('/home/bepis/prog/llm-tests')
MODEL = os.environ.get('NL_MODEL', '/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf')
SLUG = 'glm-4-32b-base-32k'
CATALOG = Path(os.environ.get('NL_CATALOG', ROOT / 'neuronlens' / 'catalog' / SLUG))
N_LAYER, N_EMBD, N_FF, N_HEAD, N_HEAD_KV = 61, 6144, 23040, 48, 2
TOP = 64        # every ranked list keeps this many (theirs)
MIN_COUNT = 5   # kept tokens: seen this many times in the activation corpus (theirs)
ACT_CORPUS = ((ROOT / 'data/mixed_ids.bin', None), (ROOT / 'data/fineweb_ids.bin', None))  # (file, tokens or None: all)

# lenses: R at block outputs / MLP inputs (target block 60), S at block outputs / MLP inputs (from the embeddings)
LENS = {
    'R_out': os.environ.get('NL_R_OUT', str(ROOT / 'lensfit/rlens_mid_basis_ext.jlns')),
    'R_mid': os.environ.get('NL_R_MID', str(ROOT / 'lensfit/rlens_mid_basis_ext.mid.jlns')),
    'S_out': os.environ.get('NL_S_OUT', str(ROOT / 'lensfit/slens_exact.jlns')),
    'S_mid': os.environ.get('NL_S_MID', str(ROOT / 'lensfit/slens_exact.mid.jlns')),
}


@functools.cache
def reader() -> GGUFReader:
    return GGUFReader(MODEL)


@functools.cache
def _tensors() -> dict:
    return {t.name: t for t in reader().tensors}


def W(name: str) -> torch.Tensor:
    """A GGUF tensor dequantized to float32, numpy order (ne1, ne0): rows are ggml rows. ffn_up is [2 n_ff, d] with
    the gate rows first; ffn_down is [d, n_ff]; output / token_embd are [vocab, d]."""
    t = _tensors()[name]
    a = dequantize(t.data, t.tensor_type).reshape([int(x) for x in reversed(t.shape)])
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def mlp(layer: int) -> dict:
    """The neuron directions as the residual sees them (their `neurons.directions`, GLM = Gemma 4's sandwich norms
    without the layer scalar): `write` [d, f] = γ_post_ffw ⊙ W_down; `gate`, `up` [f, d] = rows × γ_ffn_norm."""
    up = W(f'blk.{layer}.ffn_up.weight')
    g = W(f'blk.{layer}.ffn_norm.weight')
    write = W(f'blk.{layer}.post_ffw_norm.weight')[:, None] * W(f'blk.{layer}.ffn_down.weight')
    return {'write': write, 'gate': up[:N_FF] * g, 'up': up[N_FF:] * g}


# ---- vocabulary (GPT-2 byte-level BPE tokens in the GGUF) ----

def _byte_decoder() -> dict:
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


@functools.cache
def raw_vocab() -> list:
    """Each token decoded as HF's `tok.decode([i])` would (UTF-8, invalid bytes as �; control tokens verbatim)."""
    f = reader().fields['tokenizer.ggml.tokens']
    dec = _byte_decoder()
    out = []
    for i in f.data:
        s = bytes(f.parts[i]).decode('utf-8')
        try:
            out.append(bytes(dec[c] for c in s).decode('utf-8', errors='replace'))
        except KeyError:  # control / added tokens are stored as plain text
            out.append(s)
    return out


@functools.cache
def vocab() -> list:
    """Display form (theirs): newlines as ⏎, carriage returns as ␍."""
    return [s.replace('\n', '⏎').replace('\r', '␍') for s in raw_vocab()]


@functools.cache
def token_counts() -> torch.Tensor:
    V = len(raw_vocab())
    c = np.zeros(V, dtype=np.int64)
    for path, n in ACT_CORPUS:
        ids = np.fromfile(path, dtype=np.int32)[:n]
        c += np.bincount(ids, minlength=V)[:V]
    return torch.from_numpy(c)


@functools.cache
def kept() -> torch.Tensor:
    """Token ids every token read covers: seen MIN_COUNT+ times in the activation corpus, without byte-fallback
    pieces (decodes containing �)."""
    v = raw_vocab()
    ids = (token_counts() >= MIN_COUNT).nonzero().squeeze(1)
    return ids[torch.tensor(['�' not in v[i] for i in ids.tolist()])]


# ---- lenses ----

def jlns_header(path: str) -> tuple:
    with open(path, 'rb') as f:
        magic, ver, ne, nl = struct.unpack('<4I', f.read(16))
        n_probes, n_pos = struct.unpack('<2Q', f.read(16))
    if magic != 0x4A4C4E53 or ver != 2:
        sys.exit(f'{path}: not a version-2 .jlns accumulator')
    return ne, nl, n_probes, n_pos


def have_lens(kind: str) -> bool:
    return os.path.exists(LENS[kind])


class Lens:
    """`lens[L]` -> float32 [d_out, d_in] = M / n_positions (R: target <- block L; S: block L <- embedding)."""

    def __init__(self, kind: str):
        self.path = LENS[kind]
        ne, nl, _, self.n_pos = jlns_header(self.path)
        with open(self.path, 'rb') as f:  # the config trailer: lens kind (1 R, 2 S) and site (0 outputs, 1 MLP inputs)
            f.seek(32 + nl * ne * ne * 4)
            t = f.read()
        if len(t) >= 44:
            lens_kind, site = struct.unpack('<i', t[28:32])[0], struct.unpack('<i', t[40:44])[0]
            want = ({'R': 1, 'S': 2}[kind[0]], 1 if kind.endswith('mid') else 0)
            if (lens_kind, site) != want:
                sys.exit(f'{self.path}: lens kind {lens_kind} site {site}, but {kind} needs kind {want[0]} site {want[1]}')
        self.mm = np.memmap(self.path, dtype=np.float32, mode='r', offset=32, shape=(nl, ne, ne))  # [l, j, i] = M[i, j]

    def __getitem__(self, layer: int) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(self.mm[layer].T)) / self.n_pos


# ---- tables (theirs) ----

def neuron_table(table: str, layer: int) -> Path:
    return CATALOG / 'neurons' / table / f'L{layer:02d}.parquet'


def lobe_signs(layer: int) -> tuple:
    """[2f]: +1 for poles whose top firings ride SiLU's positive side, -1 for the negative lobe (acts' neg_lobe past
    a half). Until our acts tables carry neg_lobe (it needs the gate's sign at the top firings, which the first
    activation pass did not record), every pole is +1. Returns (signs, source)."""
    p = neuron_table('acts', layer)
    if p.exists() and 'neg_lobe' in pq.read_schema(p).names:
        t = pq.read_table(p, columns=['neg_lobe'])
        return 1 - 2 * (torch.from_numpy(t.column(0).to_numpy().copy()) > 0.5).float(), 'acts'
    return torch.ones(2 * N_FF), 'default (+1: no neg_lobe yet)'


def fixed(t: torch.Tensor) -> pa.Array:
    return pa.FixedSizeListArray.from_arrays(pa.array(t.flatten().numpy()), t.shape[1])


def joined(ids: torch.Tensor, k: int = 8) -> pa.Array:
    v = vocab()
    return pa.array([' | '.join(v[i] for i in row[:k] if i >= 0) for row in ids.tolist()])


def put(cols: dict, name: str, ids: torch.Tensor, val: torch.Tensor) -> None:
    """One token list's columns: `<name>_ids` (int32 [64]), `<name>_val` (float32 [64]), `<name>_str`."""
    cols[f'{name}_ids'] = fixed(ids.to(torch.int32))
    cols[f'{name}_val'] = fixed(val.float())
    cols[f'{name}_str'] = joined(ids)


def neuron_keys(layer: int, f: int = N_FF) -> dict:
    """+ poles of neurons 0..f-1, then - poles."""
    return {'layer': pa.array([layer] * 2 * f, pa.int16()), 'neuron': pa.array(list(range(f)) * 2, pa.int16()),
            'pole': pa.array([1] * f + [-1] * f, pa.int8())}


def write(cols: dict, path: Path, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.table(cols)
    if meta:
        t = t.replace_schema_metadata({k: str(v) for k, v in meta.items()})
    tmp = path.with_suffix('.parquet.tmp')
    pq.write_table(t, tmp)
    os.replace(tmp, path)


def parse_layers(s: str) -> list:
    out = []
    for part in s.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out
