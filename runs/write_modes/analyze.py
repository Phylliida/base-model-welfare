#!/usr/bin/env python3
"""Balanced write modes from capture.py's output (wiki page 16, Experiment 1; CoBRAS, Otto, Padovan & Rowley 2023).

For block L and component c (att: write Δ = attention's write, score g = gradient at the mid-block residual where it
enters; mlp: Δ = the MLP's write, g = gradient at the block output), over the rows of a set of rollouts:
    W = E[Δ̃ Δ̃ᵀ]  (Δ̃ = Δ minus its mean over the rows used),   G = E[g gᵀ]   (uncentred: scores have mean ~0)
Balanced modes come from the SVD of G^½ W^½.

With X, Y the [n, d] matrices of centred-write rows and score rows, W = XᵀX/n and G = YᵀY/n, and the nonzero
eigenvalues of GW are those of (Y Xᵀ)(Y Xᵀ)ᵀ / n², so σ(G^½W^½) = σ(Y Xᵀ)/n: the snapshot form ([n, n], CoBRAS's YᵀX
in column convention). With n > d the d×d route is cheaper; this script uses it, with eigendecompositions in float64
(W, G are 6144²):
    W = Q_w Λ_w Q_wᵀ, W^½ = Q_w Λ_w^½ Q_wᵀ (eigenvalues clipped at 0), likewise G^½; M = G^½ W^½ = U Σ Vᵀ.
    write directions  φ_i = W^½ v_i / √σ_i;   read covectors  ψ_i = G^½ u_i / √σ_i   (ψ_iᵀ φ_j = δ_ij on the ranges)
Per-position cost of keeping k modes: ½ Σ_{i>k} σ_i² (two approximations; page 16).

Outputs (OUT/analysis_L{L}_{c}.npz and a text report):
    sigma, phi (top K), psi (top K), the mean write, tr(W), tr(G), tr(GW) (= Σσ², the cost of dropping the whole write)
    E[g] test: ‖mean over rollouts of each rollout's score sum‖², against a null flipping each rollout's sign (rollouts are
        independent; a pass means any bias is below the test's resolution, ~7% of the natural score scale at 200 rollouts)
    E[Δ̃gᵀ] tests: ‖Σ Δ̃ gᵀ / n‖_F against
        (bias) a rollout-level sign-flip null: flip all score rows of a rollout together; valid under E[Δ̃gᵀ | rollout] = 0
        (coupling) a mismatched-rollout null pairing writes with another rollout's scores; this tests independence of
        write and score, so its excess over the sign-flip null measures write-listening coupling, not bias
    split halves (rollouts by parity): σ spectra of each half; mean cos² of principal angles between the halves' top-k
    write subspaces and top-k read subspaces, with references: the same overlap for the top-k eigenvectors of W and of G,
    and the random baseline k/d

    analyze.py CAPDIR [--layers 3,40] [--K 64] [--out CAPDIR]
"""
import argparse
import json
import os

import numpy as np

D = 6144


def load(capdir, L, kind, dtype, rows=None):
    x = np.fromfile(os.path.join(capdir, f'L{L:02d}_{kind}.{"f16" if dtype == np.float16 else "f32"}'), dtype=dtype)
    x = x.reshape(-1, D)
    return x if rows is None else x[rows]


def sqrtm_psd(A):
    lam, Q = np.linalg.eigh(A)
    lam = np.clip(lam, 0, None)
    return (Q * np.sqrt(lam)) @ Q.T, lam


def balanced(X, Y, K):
    """X: centred writes [n, d], Y: scores [n, d] (float64). Returns sigma (all), phi, psi (top K, columns)."""
    n = X.shape[0]
    W = X.T @ X / n
    G = Y.T @ Y / n
    Wh, lw = sqrtm_psd(W)
    Gh, lg = sqrtm_psd(G)
    U, S, Vt = np.linalg.svd(Gh @ Wh)
    k = min(K, int((S > S[0] * 1e-10).sum()))
    phi = Wh @ Vt[:k].T / np.sqrt(S[:k])
    psi = Gh @ U[:, :k] / np.sqrt(S[:k])
    return dict(sigma=S, phi=phi, psi=psi, trW=float(np.trace(W)), trG=float(np.trace(G)),
                trGW=float(np.sum(G * W)), eigW=lw[::-1], eigG=lg[::-1])


def subspace_angles(A, B):
    """Cosines of principal angles between column spans of A and B."""
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    return np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('capdir')
    ap.add_argument('--layers', default='3,40')
    ap.add_argument('--K', type=int, default=64)
    ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = a.out or a.capdir
    rng = np.random.default_rng(a.seed)
    idx = [json.loads(l) for l in open(os.path.join(a.capdir, 'index.jsonl'))]
    bounds = np.cumsum([0] + [d['rows'] for d in idx])
    nroll = len(idx)
    roll_of_row = np.repeat(np.arange(nroll), [d['rows'] for d in idx])
    report = [f'{nroll} rollouts, {bounds[-1]} rows']

    for L in [int(x) for x in a.layers.split(',')]:
        for comp, wk, gk in (('att', 'att', 'gmid'), ('mlp', 'mlp', 'gout')):
            X = load(a.capdir, L, wk, np.float16).astype(np.float64)
            Y = load(a.capdir, L, gk, np.float32).astype(np.float64)
            mu = X.mean(0)
            Xc = X - mu
            n = X.shape[0]
            res = balanced(Xc, Y, a.K)
            S = res['sigma']
            cum = np.cumsum(S ** 2) / np.sum(S ** 2)
            report.append(f'\n== L{L} {comp}: n {n}, tr(W) {res["trW"]:.4g}, tr(G) {res["trG"]:.4g}, '
                          f'Σσ² = tr(GW) {res["trGW"]:.4g} (per-position second-order cost of removing the centred write: '
                          f'½Σσ² = {0.5 * res["trGW"]:.4g} nats)')
            report.append('   σ_1..10: ' + ' '.join(f'{s:.3g}' for s in S[:10]))
            report.append('   share of Σσ² in top k: ' + ', '.join(f'k={k}: {cum[k - 1]:.3f}' for k in (1, 4, 16, 64, 256, 1024)))
            # participation ratios: how many directions carry write energy, listening, and their product
            pr = lambda e: float(e.sum() ** 2 / (e ** 2).sum())
            report.append(f'   participation ratio: write {pr(res["eigW"]):.1f}, Fisher {pr(res["eigG"]):.1f}, '
                          f'balanced σ² {pr(S ** 2):.1f}')

            # score-mean test: rollout-level means, sign-flip null
            gr = np.stack([Y[bounds[i]:bounds[i + 1]].sum(0) for i in range(nroll)])      # [nroll, d]
            stat = float(np.sum(gr.mean(0) ** 2))
            null = [float(np.sum((gr * rng.choice([-1, 1], size=(nroll, 1))).mean(0) ** 2)) for _ in range(200)]
            report.append(f'   E[g] test: ‖mean of rollout score sums‖² {stat:.4g}; sign-flip null median '
                          f'{np.median(null):.4g}, 95% {np.quantile(null, 0.95):.4g}')
            # cross-moment tests: bias (rollout sign flips) and coupling (mismatched rollouts)
            C = Xc.T @ Y / n
            cstat = float(np.linalg.norm(C))
            Cr = [Xc[bounds[i]:bounds[i + 1]].T @ Y[bounds[i]:bounds[i + 1]] for i in range(nroll)]   # per-rollout
            snull = []
            for _ in range(50):
                sg = rng.choice([-1.0, 1.0], size=nroll)
                snull.append(float(np.linalg.norm(sum(c * f for c, f in zip(Cr, sg)) / n)))
            del Cr
            cnull = []
            for _ in range(20):
                perm = rng.permutation(nroll)
                Yp = np.concatenate([Y[bounds[p]:bounds[p] + min(idx[p]['rows'], idx[i]['rows'])]
                                     for i, p in enumerate(perm)])
                Xp = np.concatenate([Xc[bounds[i]:bounds[i] + min(idx[p]['rows'], idx[i]['rows'])]
                                     for i, p in enumerate(perm)])
                cnull.append(float(np.linalg.norm(Xp.T @ Yp / Xp.shape[0])))
            report.append(f'   E[Δ̃gᵀ]: ‖·‖_F {cstat:.4g}; bias null (rollout sign flips) median {np.median(snull):.4g}, '
                          f'95% {np.quantile(snull, 0.95):.4g}; coupling reference (mismatched rollouts) median '
                          f'{np.median(cnull):.4g}   (scale √(tr W · tr G) {np.sqrt(res["trW"] * res["trG"]):.4g})')

            # split halves by rollout parity
            halves, eigs = [], []
            for par in (0, 1):
                rows = np.isin(roll_of_row, np.arange(par, nroll, 2))
                Xh = X[rows] - X[rows].mean(0)
                halves.append(balanced(Xh, Y[rows], a.K))
                ew = np.linalg.eigh(Xh.T @ Xh)[1][:, ::-1][:, :a.K]
                eg = np.linalg.eigh(Y[rows].T @ Y[rows])[1][:, ::-1][:, :a.K]
                eigs.append((ew, eg))
            for k in (4, 16, 64):
                if k > min(halves[0]['phi'].shape[1], halves[1]['phi'].shape[1]):
                    continue
                cw = subspace_angles(halves[0]['phi'][:, :k], halves[1]['phi'][:, :k])
                cr = subspace_angles(halves[0]['psi'][:, :k], halves[1]['psi'][:, :k])
                rw = subspace_angles(eigs[0][0][:, :k], eigs[1][0][:, :k])
                rg = subspace_angles(eigs[0][1][:, :k], eigs[1][1][:, :k])
                report.append(f'   split halves k={k}: mean cos² balanced write {np.mean(cw ** 2):.3f}, balanced read '
                              f'{np.mean(cr ** 2):.3f}; references: top-k eig of W {np.mean(rw ** 2):.3f}, of G '
                              f'{np.mean(rg ** 2):.3f}; random k/d {k / D:.4f}')
            report.append('   σ_1..5 per half: ' + ' | '.join(' '.join(f'{s:.3g}' for s in h['sigma'][:5]) for h in halves))
            np.savez(os.path.join(out, f'analysis_L{L:02d}_{comp}.npz'), sigma=S, phi=res['phi'].astype(np.float32),
                     psi=res['psi'].astype(np.float32), mean_write=mu.astype(np.float32), trW=res['trW'],
                     trG=res['trG'], trGW=res['trGW'], eigW=res['eigW'], eigG=res['eigG'])
            print('\n'.join(report[-9:]), flush=True)
    open(os.path.join(out, 'analysis_report.txt'), 'w').write('\n'.join(report) + '\n')


if __name__ == '__main__':
    main()
