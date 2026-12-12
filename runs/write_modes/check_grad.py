"""Smoke check for capture.py on a truncated model (blocks 0-5, logits read after block 5): the score at block 3's
mid-block residual against a central finite difference of the same loss, along random directions at random positions."""
import json
import sys

sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/homeo')
import torch  # noqa: E402
from neuronlens import torch_glm as TG  # noqa: E402

torch.manual_seed(0)
NL, L, SKIP = 6, 3, 16
m = TG.GLM(threads=16, layers=range(NL))
r = json.loads(open(sys.argv[1]).readline())
tok = torch.as_tensor(r['prompt_ids'] + r['tokens'], dtype=torch.long)
T = tok.shape[0]


def loss_from_mid(mid):
    mlp, _, _ = m.mlp_write(L, mid)
    h = mid + mlp
    for l in range(L + 1, NL):
        h = m.block(l, h)
    lg = (TG.rms_norm(h, m.out_norm) @ m.out.T)[SKIP - 1:T - 1]
    return lg.double().log_softmax(-1).gather(1, tok[SKIP:, None]).sum()


with torch.no_grad():
    h = m.embed(tok)
    for l in range(L):
        h = m.block(l, h)
    mid0 = h + m.attn_write(L, h)
mid = mid0.clone().requires_grad_(True)
loss_from_mid(mid).backward()
g = mid.grad
for trial in range(4):
    s = int(torch.randint(SKIP, T - 1, ()))
    v = torch.randn(TG.D)
    v /= v.norm()
    eps = 1e-2 * mid0[s].norm().item()
    with torch.no_grad():
        d = torch.zeros_like(mid0)
        d[s] = eps * v
        fd = (loss_from_mid(mid0 + d) - loss_from_mid(mid0 - d)).item() / (2 * eps)
    an = float(g[s] @ v)
    print(f'pos {s}: analytic {an:+.5f}  finite-diff {fd:+.5f}  ratio {an / fd if fd else float("nan"):.4f}', flush=True)
print('score at position T-1 (no future target) should be 0:', float(g[T - 1].abs().max()))

# capture.py's stored score for this rollout (its first indexed rollout), against this independent computation
import os  # noqa: E402
import numpy as np  # noqa: E402
out = sys.argv[2] if len(sys.argv) > 2 else None
if out and os.path.exists(os.path.join(out, 'L03_gmid.f32')):
    idx = json.loads(open(os.path.join(out, 'index.jsonl')).readline())
    assert idx['rid'] == r['rid'], (idx, r['rid'])
    st = torch.from_numpy(np.fromfile(os.path.join(out, 'L03_gmid.f32'), dtype=np.float32,
                                      count=idx['rows'] * TG.D).reshape(idx['rows'], TG.D))
    ref = g[SKIP:T - 1].float()
    rel = (st - ref).norm() / ref.norm()
    print(f'capture.py L03_gmid vs independent score: rows {idx["rows"]} vs {ref.shape[0]}, relative error {rel:.2e}')
