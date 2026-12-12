"""GLM-4-32B-Base in float32 PyTorch on the CPU, with the GGUF's weights dequantized (common.W): the quantized model's
own weights, without llama.cpp's 8-bit rounding of matmul inputs. That rounding gives any perturbation, however small, a
noise floor (on the CPU path a write at 0.01x act_top after block 29 shows KL 2.4e-3, the same as at 1x), so small
causal effects need this forward. The block follows test_stage5.check_block (validated there against jlens-firings to
~1e-3 per block): sandwich norms, fused gate/up (gate first), NORM-mode RoPE on 64 of 128 head dims (base 10000),
24 query heads per KV head, causal attention from position 0, no biases.

    m = GLM(threads=24)                        # ~130 GB of float32 weights, a few minutes to dequantize
    h = m.embed(tokens)                        # [T, D]
    hs = m.run(h, 0, 61, keep={29})            # blocks [0, 61), keeping the residual after block 29
    logits = m.head(hs[61])                    # [T, V]
    out = m.run(hs[29] + delta, 30, 61)[61]    # steer: add delta after block 29, as llama.cpp's control vectors
    lg, dlg = m.jvp_head(hs[29], 30, delta)    # logits and their exact first-order change along delta
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neuronlens import common as C  # noqa: E402
import torch  # noqa: E402

D, F, H, HKV, HD, NROT, EPS = C.N_EMBD, C.N_FF, C.N_HEAD, C.N_HEAD_KV, 128, 64, 1e-5
NAMES = ('attn_norm', 'attn_q', 'attn_k', 'attn_v', 'attn_output', 'post_attention_norm', 'ffn_norm', 'ffn_up', 'ffn_down',
         'post_ffw_norm')


def rms_norm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


class GLM:
    def __init__(self, threads: int = 24, layers=range(C.N_LAYER)):
        torch.set_num_threads(threads)
        self.layers = list(layers)
        self.w = {}

        def load(l):
            return l, {n: C.W(f'blk.{l}.{n}.weight') for n in NAMES}
        with ThreadPoolExecutor(8) as ex:
            for l, d in ex.map(load, self.layers):
                self.w[l] = d
        self.emb = C.W('token_embd.weight')
        self.out = C.W('output.weight')
        self.out_norm = C.W('output_norm.weight')
        i = torch.arange(NROT // 2, dtype=torch.float64)
        self.inv_freq = (10000.0 ** (-2 * i / NROT))
        self._rope = {}

    def rope_tables(self, T: int):
        if T not in self._rope:
            th = torch.arange(T, dtype=torch.float64)[:, None] * self.inv_freq[None]
            self._rope[T] = (th.cos().float()[:, None], th.sin().float()[:, None])
        return self._rope[T]

    def rope(self, x):
        cos, sin = self.rope_tables(x.shape[0])
        x0, x1 = x[..., 0:NROT:2], x[..., 1:NROT:2]
        r = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], -1).flatten(-2)  # interleaved pairs back in place
        return torch.cat([r, x[..., NROT:]], -1)

    def block(self, l: int, h):
        att, mlp, _, _ = self.block_parts(l, h)
        return h + att + mlp

    def block_parts(self, l: int, h):
        """Block l's two residual writes (attention after post_attention_norm, MLP after post_ffw_norm; the block's
        output is h + att + mlp), the MLP activation a [T, F] and the post_ffw_norm scale per position [T]."""
        att = self.attn_write(l, h)
        mlp, a, spf = self.mlp_write(l, h + att)
        return att, mlp, a, spf

    def attn_write(self, l: int, h):
        """Attention's residual write of block l (after post_attention_norm), from the block's input h."""
        w, T = self.w[l], h.shape[0]
        x = rms_norm(h, w['attn_norm'])
        q = (x @ w['attn_q'].T).view(T, H, HD)
        k = (x @ w['attn_k'].T).view(T, HKV, HD)
        v = (x @ w['attn_v'].T).view(T, HKV, HD)
        q, k = self.rope(q), self.rope(k)
        g = H // HKV
        qg = q.view(T, HKV, g, HD)  # query head h = kv * g + j (ggml's broadcast: kv head h // g)
        s = torch.einsum('qkjd,tkd->kjqt', qg, k) / HD ** 0.5
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float('-inf'))
        z = torch.einsum('kjqt,tkd->qkjd', s.softmax(-1), v).reshape(T, D)
        return rms_norm(z @ w['attn_output'].T, w['post_attention_norm'])

    def mlp_write(self, l: int, mid):
        """The MLP's residual write of block l (after post_ffw_norm) from the mid-block residual mid = h + att, with
        the activation a [T, F] and the post_ffw_norm scale per position [T]."""
        w = self.w[l]
        y = rms_norm(mid, w['ffn_norm'])
        gu = y @ w['ffn_up'].T
        a = torch.nn.functional.silu(gu[:, :F]) * gu[:, F:]
        mr = a @ w['ffn_down'].T
        spf = torch.rsqrt(mr.pow(2).mean(-1) + EPS)
        return mr * spf[:, None] * w['post_ffw_norm'], a, spf

    def embed(self, tokens):
        return self.emb[torch.as_tensor(tokens, dtype=torch.long)]

    def run(self, h, start: int, stop: int, keep=()):
        """Blocks [start, stop) from residual h (the input of block start); returns {block: residual after it} for the
        blocks in keep and for stop - 1 under the key stop."""
        out = {}
        for l in range(start, stop):
            h = self.block(l, h)
            if l in keep:
                out[l] = h
        out[stop] = h
        return out

    def head(self, h, rows=None):
        h = h if rows is None else h[rows]
        return rms_norm(h, self.out_norm) @ self.out.T

    def jvp_head(self, h_after: torch.Tensor, start: int, delta: torch.Tensor, rows=None):
        """Logits [rows, V] from the residual after block start - 1, and their exact first-order change when delta
        ([D] or [T, D]) is added there (forward-mode autodiff through blocks [start, 61) and the final norm)."""
        d = delta.expand_as(h_after) if delta.dim() == 1 else delta
        f = lambda x: self.head(self.run(x, start, C.N_LAYER)[C.N_LAYER], rows)
        return torch.func.jvp(f, (h_after,), (d,))
