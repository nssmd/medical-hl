# =============================================================================
#  Spectral-Riemannian Multi-View Kernel Ensemble with closed-form LOO selection
# =============================================================================
#  No neural networks, no gradients, no randomness.
#  Every fitted quantity comes from closed-form linear algebra on training data.
#
#  1) Multi-view per-trial representation. Every feature depends only on its
#     own trial.
#     a) Filter-bank Riemannian tangent space.
#        - Cross-spectral covariances come from the rFFT and are summed over
#          octave bands of RELATIVE frequency. The sampling rate is unknown, so
#          octaves of Nyquist adapt to 100 Hz-1 kHz recordings. By Parseval,
#          each matrix equals the covariance of the band-passed signal, with no
#          inverse FFT needed. A broadband covariance is also kept.
#        - Each covariance is shrunk toward a scaled identity. The shrinkage
#          strength follows the band's effective degrees of freedom: narrow
#          bands or short trials get more.
#        - Each covariance is whitened by a training reference mean
#          (geometric-trace-scaled arithmetic mean). Its matrix log is
#          vectorised, giving a tangent-space map (log-variance plus coupling).
#     b) Per-channel statistics: mean, log-std, slope, log diff-std,
#        Hjorth mobility/complexity, skew, log-kurtosis and quantiles.
#     c) Fine half-octave log band power, absolute and relative to the total.
#     d) Coarse (5) and fine (20) windowed means. These carry slow cortical
#        potential / readiness-potential shape and offsets.
#  2) Each view is standardised on training data and robustly clipped. It is
#     then scaled to unit mean squared norm, so linear Gram matrices are
#     comparable and can be averaged into multi-view kernels.
#  3) Candidate learners: centred kernel ridge regression on +-1 one-hot
#     targets, with linear and RBF kernels. The RBF width uses the median
#     heuristic. Kernels are built for every single view, for the
#     filter-bank group, the spectral group, the time group and all views.
#  4) An eigendecomposition of each centred kernel gives EXACT leave-one-out
#     predictions in closed form, for a whole grid of ridge penalties at once:
#     loo = y - (y - f) / (1 - h_ii - 1/N).
#     The penalty is chosen by a smoothed LOO criterion: accuracy - 0.3 * MSE.
#  5) Greedy ensemble selection with replacement (Caruana) runs on the LOO
#     outputs. The final score is a weighted average of the selected
#     kernel-ridge decision functions.
#  Prediction recomputes features per query and evaluates the stored kernel
#  expansions. Queries never interact, which gives batch-invariant output.
# =============================================================================
import math
import torch
import torch.fft
import torch.linalg
import torch.nn.functional as F

F64 = torch.float64
LAMS = [10.0 ** (-3.0 + 0.5 * i) for i in range(13)]
MSE_W = 0.3


def make_bands(T, fracs, minw):
    # Bands are (lo, hi] in rFFT bin indices, excluding DC, with width >= minw.
    top = T // 2
    if top < 1:
        return []
    e = sorted(set([int(round(f * top)) for f in fracs] + [0, top]))
    bands = []
    lo = 0
    for v in e[1:]:
        if v - lo >= minw:
            bands.append((lo, v))
            lo = v
    if lo < top:
        if bands:
            bands[-1] = (bands[-1][0], top)
        else:
            bands.append((0, top))
    return bands


def config(D, T):
    cb = make_bands(T, [1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0], 2)
    pb = make_bands(T, [2.0 ** (-8 + 0.5 * k) for k in range(17)], 1)
    neff = [max(1.0, T - 1.0)] + [2.0 * (hi - lo) for lo, hi in cb]
    rho = [min(0.7, max(0.02, D / (D + ne))) for ne in neff]
    return dict(cb=cb, pb=pb, rho=rho, wc=max(1, min(T, 5)), wf=max(1, min(T, 20)),
                chunk=max(1, int(2500000 // max(1, D * T))))


def cstd(v):
    m = v.mean(-1, keepdim=True)
    return torch.sqrt(((v - m) ** 2).mean(-1))


def raw_chunk(xc, cfg):
    # xc: float64 [n, D, T] -> covariances, stats, log-powers, windowed means
    n, D, T = xc.shape
    dev = xc.device
    mu = xc.mean(-1)
    xm = xc - mu[..., None]
    sd = torch.sqrt((xm * xm).mean(-1))
    covl = [torch.matmul(xm, xm.transpose(1, 2)) / T]
    X = torch.fft.rfft(xm, dim=-1)
    for lo, hi in cfg['cb']:
        Z = X[:, :, lo + 1:hi + 1]
        covl.append(torch.matmul(Z, Z.conj().transpose(1, 2)).real * (2.0 / (T * T)))
    covs = torch.stack(covl, 1)
    pw = X.real ** 2 + X.imag ** 2
    tot = pw[:, :, 1:].sum(-1) + 1e-30
    lpl = [pw[:, :, lo + 1:hi + 1].sum(-1) for lo, hi in cfg['pb']]
    if lpl:
        logp = torch.log(torch.stack(lpl, -1) + 1e-30)
        relp = logp - torch.log(tot)[..., None]
        lp = torch.cat([logp, relp], -1).reshape(n, -1)
    else:
        lp = torch.log(tot).reshape(n, -1)
    z = xm / (sd[..., None] + 1e-30)
    sk = (z ** 3).mean(-1)
    ku = torch.log((z ** 4).mean(-1) + 1e-6)
    tt = torch.arange(T, device=dev, dtype=F64) - 0.5 * (T - 1)
    den = max(T * (T * T - 1) / 12.0, 1e-12)
    slope = (xm * tt).sum(-1) / den
    if T >= 3:
        d1 = xc[..., 1:] - xc[..., :-1]
        s1 = cstd(d1)
        s2 = cstd(d1[..., 1:] - d1[..., :-1])
    else:
        s1 = sd
        s2 = sd
    lsd = torch.log(sd + 1e-30)
    ls1 = torch.log(s1 + 1e-30)
    ls2 = torch.log(s2 + 1e-30)
    lmob = ls1 - lsd
    lcomp = ls2 - ls1 - lmob
    srt = torch.sort(xc, -1).values
    qs = [srt[..., int(round(p * (T - 1)))] for p in (0.05, 0.25, 0.5, 0.75, 0.95)]
    stat = torch.stack([mu, lsd, slope, ls1, lmob, lcomp, sk, ku] + qs, -1).reshape(n, -1)
    wmc = F.adaptive_avg_pool1d(xc, cfg['wc']).reshape(n, -1)
    wmf = F.adaptive_avg_pool1d(xc, cfg['wf']).reshape(n, -1)
    return covs, stat, lp, wmc, wmf


def shrink(C, rho):
    D = C.shape[-1]
    tr = C.diagonal(dim1=-2, dim2=-1).mean(-1)
    eye = torch.eye(D, dtype=F64, device=C.device)
    r = rho[None, :, None, None]
    return (1 - r) * C + (r * tr[..., None, None] + 1e-30) * eye


def tangent(Cs, Pm, iu, wv):
    # Whiten by the reference, take the matrix log, and keep the upper
    # triangle (sqrt(2) off-diagonal).
    n, B, D, _ = Cs.shape
    A = torch.matmul(torch.matmul(Pm[None], Cs), Pm[None])
    A = 0.5 * (A + A.transpose(-1, -2))
    e, V = torch.linalg.eigh(A.reshape(n * B, D, D))
    e = e.clamp_min(1e-10)
    L = torch.matmul(V * torch.log(e)[:, None, :], V.transpose(-1, -2)).reshape(n, B, D, D)
    return L[:, :, iu[0], iu[1]] * wv


def tangent_chunked(Cs, Pm, iu, wv):
    B = Cs.shape[1]
    tc = max(1, 2048 // max(1, B))
    return torch.cat([tangent(Cs[i:i + tc], Pm, iu, wv) for i in range(0, Cs.shape[0], tc)], 0)


def block_list(tan, stat, lp, wmc, wmf):
    return [tan[:, b] for b in range(tan.shape[1])] + [stat, lp, wmc, wmf]


def normalize(f, p):
    kind, mu, sd, sc = p
    if kind == 0:
        z = torch.maximum(torch.minimum(f - mu, 6.0 * sd), -6.0 * sd)
    else:
        z = ((f - mu) / sd).clamp(-6.0, 6.0)
    return z * sc


def crit(P, yv, Y):
    acc = (P.argmax(-1) == yv).to(F64).mean(-1)
    mse = ((P - Y) ** 2).mean((-1, -2))
    return acc - MSE_W * mse


def fit_kernel(K, Y, yv):
    # Centred kernel ridge with exact closed-form LOO over the penalty grid.
    N = K.shape[0]
    C = Y.shape[1]
    cm = K.mean(0)
    Kc = K - cm[None, :] - cm[:, None] + cm.mean()
    Kc = 0.5 * (Kc + Kc.T)
    s, U = torch.linalg.eigh(Kc)
    s = s.clamp_min(0.0)
    ybar = Y.mean(0)
    Yc = Y - ybar
    A = U.T @ Yc
    base = s.mean().clamp_min(1e-12)
    lam = base * torch.tensor(LAMS, dtype=F64, device=K.device)
    L = lam.shape[0]
    R = s[:, None] / (s[:, None] + lam[None, :])
    h = ((U * U) @ R).T + 1.0 / N
    B2 = (R[:, :, None] * A[:, None, :]).reshape(N, L * C)
    Fv = (U @ B2).reshape(N, L, C).permute(1, 0, 2) + ybar
    den = (1.0 - h).clamp_min(1e-4)
    P = Y[None] - (Y[None] - Fv) / den[:, :, None]
    cv = crit(P, yv, Y)
    j = L - 1 - int(cv.flip(0).argmax().item())  # ties -> stronger penalty
    alpha = U @ (A / (s + lam[j])[:, None])
    off = ybar - cm @ alpha
    return cv[j].item(), P[j], alpha, off


def fit(x, y):
    dev = x.device
    N, D, T = x.shape
    yv = y.long()
    ncls = max(1, int(yv.max().item()) + 1)
    Y = -torch.ones(N, ncls, dtype=F64, device=dev)
    Y[torch.arange(N, device=dev), yv] = 1.0
    cfg = config(D, T)
    # raw features in chunks
    parts = [[] for _ in range(5)]
    for i in range(0, N, cfg['chunk']):
        r = raw_chunk(x[i:i + cfg['chunk']].to(F64), cfg)
        for j in range(5):
            parts[j].append(r[j])
    covs, stat, lp, wmc, wmf = [torch.cat(p, 0) for p in parts]
    del parts
    rho = torch.tensor(cfg['rho'], dtype=F64, device=dev)
    Cs = shrink(covs, rho)
    del covs
    # reference: geometric-mean trace times mean of trace-normalised covariances
    tr = Cs.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-300)
    Mref = torch.exp(torch.log(tr).mean(0))[:, None, None] * (Cs / tr[..., None, None]).mean(0)
    Mref = 0.5 * (Mref + Mref.transpose(-1, -2))
    e, V = torch.linalg.eigh(Mref)
    e = torch.maximum(e, 1e-12 * e.amax(-1, keepdim=True)).clamp_min(1e-300)
    Pm = torch.matmul(V * torch.rsqrt(e)[:, None, :], V.transpose(-1, -2))
    iu = torch.triu_indices(D, D, device=dev)
    wv = torch.where(iu[0] == iu[1], torch.ones((), dtype=F64, device=dev),
                     torch.full((), math.sqrt(2.0), dtype=F64, device=dev))
    tan = tangent_chunked(Cs, Pm, iu, wv)
    del Cs
    B = tan.shape[1]
    blocks = block_list(tan, stat, lp, wmc, wmf)
    norms = []
    Zs = []
    for bi, f in enumerate(blocks):
        kind = 0 if bi < B else 1
        mu = f.mean(0)
        sd = torch.sqrt(((f - mu) ** 2).mean(0))
        sd = sd.clamp_min(1e-9 * sd.max().item() + 1e-30)
        p = (kind, mu, sd, 1.0)
        z = normalize(f, p)
        sc = 1.0 / math.sqrt((z * z).sum(1).mean().item() + 1e-30)
        p = (kind, mu, sd, sc)
        norms.append(p)
        Zs.append(z * sc)
    del blocks, tan
    nbk = len(Zs)
    Gs = [z @ z.T for z in Zs]
    tan_idx = list(range(B))
    groups = [[i] for i in range(nbk)]
    if B > 1:
        groups.append(tan_idx)
    groups.append(tan_idx + [B + 1])
    groups.append([B, B + 2, B + 3])
    groups.append(list(range(nbk)))
    offmask = ~torch.eye(N, dtype=torch.bool, device=dev)
    cands = []
    for g in groups:
        G = sum(Gs[i] for i in g) / len(g)
        dg = G.diagonal().clone()
        for kind in (0, 1):
            if kind == 0:
                K = G
                gam = 0.0
            else:
                d2 = (dg[:, None] + dg[None, :] - 2.0 * G).clamp_min(0.0)
                med = d2[offmask].median().item() if N > 1 else 1.0
                gam = 1.0 / max(med, 1e-12)
                K = torch.exp(-gam * d2)
            c, P, alpha, off = fit_kernel(K, Y, yv)
            cands.append(dict(g=g, kind=kind, gam=gam, dg=dg, alpha=alpha, off=off, P=P, c=c))
    # greedy ensemble selection with replacement on LOO outputs
    Pst = torch.stack([c['P'] for c in cands])
    crs = torch.tensor([c['c'] for c in cands], dtype=F64)
    m0 = int(crs.argmax().item())
    counts = [0] * len(cands)
    counts[m0] = 1
    S = Pst[m0].clone()
    k = 1
    best_val = crit(S, yv, Y).item()
    best_counts = list(counts)
    for step in range(24):
        cv = crit((S[None] + Pst) / (k + 1), yv, Y)
        j = int(cv.argmax().item())
        S = S + Pst[j]
        k += 1
        counts[j] += 1
        v = cv[j].item()
        if v >= best_val:
            best_val = v
            best_counts = list(counts)
    tot = float(sum(best_counts))
    models = []
    used = set()
    for c, cnt in zip(cands, best_counts):
        if cnt > 0:
            models.append(dict(g=c['g'], kind=c['kind'], gam=c['gam'], dg=c['dg'],
                               alpha=c['alpha'], off=c['off'], w=cnt / tot))
            used.update(c['g'])
    Zkeep = [Zs[i] if i in used else None for i in range(nbk)]
    return dict(cfg=cfg, rho=rho, Pm=Pm, iu=iu, wv=wv, norms=norms, Z=Zkeep,
                models=models, ncls=ncls)


def predict(q, state):
    cfg = state['cfg']
    M = q.shape[0]
    ncls = state['ncls']
    if M == 0:
        return torch.zeros(0, ncls, dtype=torch.float32, device=q.device)
    outs = []
    for i in range(0, M, cfg['chunk']):
        xc = q[i:i + cfg['chunk']].to(F64)
        n = xc.shape[0]
        covs, stat, lp, wmc, wmf = raw_chunk(xc, cfg)
        Cs = shrink(covs, state['rho'])
        tan = tangent_chunked(Cs, state['Pm'], state['iu'], state['wv'])
        bl = block_list(tan, stat, lp, wmc, wmf)
        Gq = [None] * len(bl)
        gq = [None] * len(bl)
        sc = torch.zeros(n, ncls, dtype=F64, device=q.device)
        for m in state['models']:
            Gm = None
            gm = None
            for b in m['g']:
                if Gq[b] is None:
                    z = normalize(bl[b], state['norms'][b])
                    Gq[b] = z @ state['Z'][b].T
                    gq[b] = (z * z).sum(1)
                Gm = Gq[b] if Gm is None else Gm + Gq[b]
                gm = gq[b] if gm is None else gm + gq[b]
            Gm = Gm / len(m['g'])
            gm = gm / len(m['g'])
            if m['kind'] == 0:
                kq = Gm
            else:
                kq = torch.exp(-m['gam'] * (gm[:, None] + m['dg'][None, :] - 2.0 * Gm).clamp_min(0.0))
            kq = kq - kq.mean(1, keepdim=True)
            sc = sc + m['w'] * (kq @ m['alpha'] + m['off'])
        outs.append(sc)
    out = torch.cat(outs, 0).to(torch.float32)
    return torch.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)
