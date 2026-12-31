# Multiscale random-convolution, Riemannian-spectral and interval-statistics ensemble
# for supervised multivariate time series classification. Uses only torch and math.
#
# Overview
#   The model builds five feature blocks. Each block is computed for one sample at a
#   time, so no statistics are shared across queries.
#     B0  Random dilated convolutions on the raw series (MiniRocket/MultiRocket-like).
#         There are 84 fixed 9-tap kernels with weights -1/+2. Each kernel gets a random
#         subset of channels, which are summed before the convolution. Dilations are
#         spaced exponentially up to the series length. Even kernels use zero padding;
#         odd kernels use only the valid region. Bias thresholds are quantiles of the
#         convolution outputs on a few training series, taken at low-discrepancy
#         quantile levels. Three pooling operators are used:
#           PPV  proportion of positive values
#           MPV  mean positive excess
#           MIPV mean relative index of positive values
#     B1  The same transform applied to the first difference of the series.
#     B2  Riemannian tangent-space covariance features. The FFT spectrum is split into
#         octave bands relative to Nyquist, plus one broadband set, so no sampling rate
#         is needed. For each band, the cross-spectral channel covariance is computed by
#         Parseval. It is shrunk toward a scaled identity, with more shrinkage when the
#         band has few bins. It is then whitened by the training mean covariance and
#         mapped with the matrix logarithm. This captures EEG/ECG band power and
#         channel coupling.
#     B3  Interval statistics on the raw and differenced series: mean, std, slope, min
#         and max over dyadic segments (1, 2, 4, 8). Also per-channel log band powers.
#     B4  Low-pass waveform: adaptive average pooling of each channel to at most 40
#         points. This suits aligned slow potentials and ERPs.
#   Each block is standardized with training means and standard deviations, clipped to
#   [-8, 8] and re-centred.
#
# Learners
#   Eight kernel ridge classifiers are fitted with +/-1 one-vs-rest targets. Each uses
#   the average of the normalized linear Gram matrices of its blocks:
#     single blocks 0..4, rockets (0,1), spectral (2,3), and all five blocks.
#   The ridge strength is chosen by exact leave-one-out (LOO) mean squared error. This
#   uses the eigendecomposition of the Gram matrix and accounts for the intercept
#   leverage 1/N, so the cost is O(N^3) whatever the feature count.
#
# Combination (training data only)
#   1. Each model's LOO scores are temperature-scaled by minimizing LOO log-loss.
#      Uninformative models therefore shrink toward zero influence.
#   2. Greedy forward selection with replacement (Caruana) on the averaged tempered LOO
#      logits. The objective is LOO accuracy minus 0.05 * LOO log-loss.
#   3. The weights are mixed with a uniform prior. The prior is stronger when N is small.
#   Every model is linear in the block features, so the whole ensemble folds into one
#   weight matrix per block plus a bias. Prediction is therefore
#     score = sum_b Z_b(q) @ W_b + bias,
#   computed per sample in chunks. Prediction uses no randomness and no labels.

import math
import itertools
import torch
import torch.nn.functional as F

PHI = 0.6180339887498949


def diff_rep(x, r):
    # r = 0 returns the raw series; r = 1 returns the first difference along time.
    if r == 0:
        return x
    return x[..., 1:] - x[..., :-1]


def octave_bands(T, cap=8):
    # Frequency bins grouped in octaves, counting down from Nyquist.
    # Index-based, so no sampling rate is needed. DC (bin 0) is excluded.
    nbin = T // 2 + 1
    hi = nbin
    out = []
    while hi > 1:
        lo = hi // 2
        if lo <= 1 or len(out) >= cap:
            out.append((1, hi))
            break
        out.append((lo, hi))
        hi = lo
    if not out:
        out.append((0, nbin))
    return out


# ---------------------------------------------------------------- random convolutions
def mix_conv(xs, W, kw, d, pad):
    # Sum each kernel's channel subset, then apply one dilated 9-tap filter per kernel
    # as a grouped convolution.
    z = torch.matmul(W, xs)
    return F.conv1d(z, kw, None, 1, pad, d, kw.shape[0])


def rocket_setup(x, r, g, target):
    N, D, T = x.shape
    dev = x.device
    combos = list(itertools.combinations(range(9), 3))
    base = torch.full((84, 9), -1.0)
    for i, c in enumerate(combos):
        for j in c:
            base[i, j] = 2.0
    L = T - r
    maxexp = math.log2(max((L - 1) / 8.0, 1.0))
    dils = sorted(set(int(2.0 ** (maxexp * i / 11.0)) for i in range(12)))
    nb = max(1, int(math.ceil(target / (84.0 * len(dils) * 3.0))))
    nsub = min(N, 24)
    sub = torch.randperm(N, generator=g)[:nsub].to(dev)
    xs = diff_rep(x.index_select(0, sub), r)
    lim = math.log2(min(D, 9) + 1)
    groups = []
    off = 0
    for d in dils:
        for par in range(2):
            ks = base[par::2]
            K = ks.shape[0]
            # Random channel subset per kernel, with size 2^U(0, log2(min(D,9)+1)).
            nc = (2.0 ** (torch.rand(K, generator=g) * lim)).floor().clamp(1, D)
            rk = torch.rand(K, D, generator=g).argsort(1).argsort(1)
            W = (rk < nc[:, None]).float().to(dev)
            kw = ks.reshape(K, 1, 9).to(dev)
            pad = 0 if (par == 1 and L >= 8 * d + 1) else 4 * d
            c = mix_conv(xs, W, kw, d, pad)
            Lc = c.shape[-1]
            vals = c.permute(1, 0, 2).reshape(K, -1)
            srt = vals.sort(1).values
            # Bias thresholds: quantiles at golden-ratio (low-discrepancy) levels.
            lv = ((torch.arange(K * nb, dtype=torch.float64) + off + 1) * PHI) % 1.0
            off += K * nb
            lv = 0.02 + 0.96 * lv
            idx = (lv * (srt.shape[1] - 1)).round().long().reshape(K, nb).to(dev)
            B = srt.gather(1, idx)
            tg = torch.linspace(0.0, 1.0, Lc, device=dev)
            groups.append((d, pad, W, kw, B, tg))
    chunk = max(1, int(6e6 // (42 * nb * max(L, 1))))
    return {'r': r, 'groups': groups, 'chunk': chunk}


def rocket_feats(x, p):
    xs = diff_rep(x, p['r'])
    n = xs.shape[0]
    out = []
    for d, pad, W, kw, B, tg in p['groups']:
        c = mix_conv(xs, W, kw, d, pad)
        Lc = c.shape[-1]
        dlt = c.unsqueeze(2) - B[None, :, :, None]
        pos = (dlt > 0).float()
        cnt = pos.sum(-1)
        ppv = cnt / Lc
        mip = torch.where(cnt > 0, torch.matmul(pos, tg) / cnt.clamp(min=1.0),
                          torch.full_like(cnt, -1.0))
        mpv = dlt.clamp(min=0.0).mean(-1)
        out += [ppv.reshape(n, -1), mpv.reshape(n, -1), mip.reshape(n, -1)]
    return torch.cat(out, 1)


# ---------------------------------------------------------- spectral covariance (Riemannian)
def cov_raw(x, bands):
    # Band-limited channel covariance computed from the FFT spectrum (Parseval).
    n, D, T = x.shape
    xf = torch.fft.rfft(x - x.mean(-1, keepdim=True), dim=-1)
    xr = xf.real
    xi = xf.imag
    cs = []
    for lo, hi in bands:
        a = xr[..., lo:hi]
        b = xi[..., lo:hi]
        cm = torch.matmul(a, a.transpose(1, 2)) + torch.matmul(b, b.transpose(1, 2))
        cs.append(cm / float(T * max(hi - lo, 1)))
    return torch.stack(cs, 1).double()


def cov_reg(C, rho):
    # Shrink each covariance toward a scaled identity. rho is per band.
    D = C.shape[-1]
    tr = C.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(D, dtype=C.dtype, device=C.device)
    lam = rho[None, :] * tr / D + 1e-20
    return (1.0 - rho)[None, :, None, None] * C + lam[..., None, None] * eye


def cov_tangent(Cr, p):
    # Whiten by the training reference covariance, take the matrix log, then
    # vectorize the upper triangle (off-diagonal terms weighted by sqrt(2)).
    n, nB, D, _ = Cr.shape
    wh = p['wh'][None]
    S = torch.matmul(torch.matmul(wh, Cr), wh)
    S = 0.5 * (S + S.transpose(-1, -2))
    ev, V = torch.linalg.eigh(S.reshape(-1, D, D))
    lg = ev.clamp(min=1e-15).log()
    Lm = torch.matmul(V * lg[:, None, :], V.transpose(-1, -2)).reshape(n, nB, D, D)
    iu = p['iu']
    v = Lm[:, :, iu[0], iu[1]] * p['wt']
    return v.reshape(n, -1).float()


# --------------------------------------------------------------------- interval statistics
def stats_feats(x, p):
    n, D, T = x.shape
    feats = []
    for r in (x, x[..., 1:] - x[..., :-1]):
        L0 = r.shape[-1]
        for s in (1, 2, 4, 8):
            L = L0 // s
            if L < 4 and s > 1:
                break
            z = r[..., :s * L].reshape(n, D, s, L)
            m = z.mean(-1)
            zc = z - m.unsqueeze(-1)
            sd = (zc * zc).mean(-1).sqrt()
            tt = torch.arange(L, device=x.device, dtype=x.dtype) - (L - 1) / 2.0
            sl = (zc * tt).sum(-1) / (tt * tt).sum().clamp(min=1e-12) * L
            feats += [m, sd, sl, z.amin(-1), z.amax(-1)]
    xf = torch.fft.rfft(x - x.mean(-1, keepdim=True), dim=-1)
    pw = xf.real ** 2 + xf.imag ** 2
    tot = pw[..., 1:].mean(-1, keepdim=True)
    eps = 1e-6 * tot + 1e-30
    for lo, hi in p['bands']:
        feats.append((pw[..., lo:hi].mean(-1, keepdim=True) + eps).log())
    feats.append((tot + 1e-30).log())
    return torch.cat([f.reshape(n, -1) for f in feats], 1)


def wave_feats(x, p):
    return F.adaptive_avg_pool1d(x, p['L']).reshape(x.shape[0], -1)


def block_feats(kind, p, x):
    if kind == 'rocket':
        return rocket_feats(x, p)
    if kind == 'cov':
        return cov_tangent(cov_reg(cov_raw(x, p['bands']), p['rho']), p)
    if kind == 'stats':
        return stats_feats(x, p)
    return wave_feats(x, p)


def chunked(kind, p, x):
    ch = p['chunk']
    return torch.cat([block_feats(kind, p, x[i:i + ch]) for i in range(0, x.shape[0], ch)], 0)


# ------------------------------------------------------------------------------- learning
def standardize_fit(Fm):
    Fd = Fm.double()
    mu = Fd.mean(0)
    sd = ((Fd - mu) ** 2).mean(0).sqrt()
    ok = (sd > 1e-5 * mu.abs()) & (sd > 1e-30)
    inv = torch.where(ok, 1.0 / sd.clamp(min=1e-30), torch.zeros_like(sd))
    Z = ((Fd - mu) * inv).clamp(-8.0, 8.0)
    mu2 = Z.mean(0)
    Z = Z - mu2
    return Z, mu, inv, mu2


def ridge_loo(Kg, Y):
    # Exact LOO for kernel ridge with an unpenalized intercept (centred Gram matrix).
    N = Kg.shape[0]
    ybar = Y.mean(0, keepdim=True)
    Yc = Y - ybar
    s, U = torch.linalg.eigh(0.5 * (Kg + Kg.T))
    s = s.clamp(min=0.0)
    Yt = U.T @ Yc
    U2 = U * U
    sm = max(s.mean().item(), 1e-12)
    best = None
    for e in torch.linspace(-3.0, 3.0, 25).tolist():
        a = sm * (10.0 ** e)
        f = s / (s + a)
        Fh = U @ (f[:, None] * Yt) + ybar
        h = U2 @ f + 1.0 / N
        loo = Y - (Y - Fh) / (1.0 - h).clamp(min=1e-6)[:, None]
        mse = ((loo - Y) ** 2).mean().item()
        if best is None or mse < best[0]:
            best = (mse, a, loo)
    a = best[1]
    A = U @ ((1.0 / (s + a))[:, None] * Yt)
    return A, ybar, best[2]


def fit(x, y):
    x = x.float()
    dev = x.device
    N, D, T = x.shape
    C = max(int(y.max().item()) + 1, 2)
    yl = y.long()
    g = torch.Generator()
    g.manual_seed(8021)

    blocks = []
    raw = []
    # B0 and B1: random convolution blocks on raw and differenced series.
    for r in (0, 1):
        p = rocket_setup(x, r, g, 8000.0)
        blocks.append(('rocket', p))
        raw.append(chunked('rocket', p, x))

    # B2: tangent-space spectral covariances. The reference point is fit on training data.
    cb = octave_bands(T) + [(1, T // 2 + 1)]
    nB = len(cb)
    rho = torch.tensor([min(0.9, max(0.01, D / (D + 2.0 * (hi - lo)))) for lo, hi in cb],
                       dtype=torch.float64, device=dev)
    cch = max(1, min(128, int(1.5e7 // (D * T + nB * D * D * 6))))
    cp = {'bands': cb, 'rho': rho, 'chunk': cch}
    Cr = torch.cat([cov_reg(cov_raw(x[i:i + cch], cb), rho) for i in range(0, N, cch)], 0)
    Mref = Cr.mean(0)
    Mref = 0.5 * (Mref + Mref.transpose(-1, -2))
    ev, V = torch.linalg.eigh(Mref)
    ev = ev.clamp(min=1e-300) 
    ev = torch.maximum(ev, ev.amax(-1, keepdim=True) * 1e-10)
    cp['wh'] = torch.matmul(V * ev.rsqrt()[:, None, :], V.transpose(-1, -2))
    iu = torch.triu_indices(D, D, device=dev)
    cp['iu'] = iu
    cp['wt'] = torch.where(iu[0] == iu[1], torch.ones(iu.shape[1], dtype=torch.float64, device=dev),
                           torch.full((iu.shape[1],), math.sqrt(2.0), dtype=torch.float64, device=dev))
    raw.append(torch.cat([cov_tangent(Cr[i:i + cch], cp) for i in range(0, N, cch)], 0))
    del Cr
    blocks.append(('cov', cp))

    # B3: interval statistics and log band powers.
    sp = {'bands': octave_bands(T), 'chunk': max(1, int(4e6 // (D * T)))}
    blocks.append(('stats', sp))
    raw.append(chunked('stats', sp, x))

    # B4: low-pass pooled waveform.
    wp = {'L': min(T, 40), 'chunk': 512}
    blocks.append(('wave', wp))
    raw.append(chunked('wave', wp, x))

    # Standardize each block and build normalized Gram matrices.
    Zs, stdz, Gs, Ps = [], [], [], []
    for Fm in raw:
        Z, mu, inv, mu2 = standardize_fit(Fm)
        P = max(Z.shape[1], 1)
        Zs.append(Z)
        stdz.append((mu, inv, mu2))
        Gs.append((Z @ Z.T) / P)
        Ps.append(P)
    del raw

    Y = F.one_hot(yl, C).double() * 2.0 - 1.0
    models = [(0,), (1,), (2,), (3,), (4,), (0, 1), (2, 3), (0, 1, 2, 3, 4)]
    As, ybars, Ls, taus = [], [], [], []
    tgrid = torch.exp(torch.linspace(math.log(0.01), math.log(100.0), 41)).tolist()

    def nll(Lg):
        return -F.log_softmax(Lg, 1).gather(1, yl[:, None]).mean().item()

    for bl in models:
        Kg = sum(Gs[b] for b in bl) / len(bl)
        A, ybar, loo = ridge_loo(Kg, Y)
        bt, bv = 1.0, None
        for t in tgrid:
            v = nll(loo * t)
            if bv is None or v < bv:
                bv, bt = v, t
        As.append(A)
        ybars.append(ybar)
        taus.append(bt)
        Ls.append(loo * bt)

    def objective(Lg):
        acc = (Lg.argmax(1) == yl).double().mean().item()
        return acc - 0.05 * nll(Lg)

    # Caruana greedy ensemble selection on LOO logits.
    M = len(models)
    cnt = [0] * M
    cur = torch.zeros_like(Ls[0])
    tot = 0
    for it in range(30):
        bo, bm = None, 0
        for m in range(M):
            o = objective((cur + Ls[m]) / (tot + 1))
            if bo is None or o > bo + 1e-12:
                bo, bm = o, m
        cur = cur + Ls[bm]
        tot += 1
        cnt[bm] += 1
    u = min(0.5, 3.0 / math.sqrt(max(N, 1)))
    wts = [(1.0 - u) * cnt[m] / tot + u / M for m in range(M)]

    # Fold the ensemble into one linear map per block.
    Wf = [torch.zeros(Z.shape[1], C, dtype=torch.float64, device=dev) for Z in Zs]
    bf = torch.zeros(1, C, dtype=torch.float64, device=dev)
    for mi, bl in enumerate(models):
        cm = wts[mi] * taus[mi]
        for b in bl:
            Wf[b] = Wf[b] + cm * (Zs[b].T @ As[mi]) / (Ps[b] * len(bl))
        bf = bf + cm * ybars[mi]

    out_blocks = []
    for b, (kind, p) in enumerate(blocks):
        mu, inv, mu2 = stdz[b]
        out_blocks.append((kind, p, mu.float(), inv.float(), mu2.float(), Wf[b].float()))
    del Zs, Gs
    torch.cuda.empty_cache()
    return {'blocks': out_blocks, 'bf': bf.float(), 'C': C}


def predict(q, state):
    q = q.float()
    M = q.shape[0]
    out = state['bf'].expand(M, -1).clone()
    for kind, p, mu, inv, mu2, Wf in state['blocks']:
        ch = p['chunk']
        parts = []
        for i in range(0, M, ch):
            Fq = block_feats(kind, p, q[i:i + ch]).float()
            Z = ((Fq - mu) * inv).clamp(-8.0, 8.0) - mu2
            parts.append(torch.matmul(Z, Wf))
        out = out + torch.cat(parts, 0)
    return torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
