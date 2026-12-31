# =============================================================================
#  LOO-Calibrated Multi-View Spectral-Riemannian Kernel Committee  (LMSRK)
# -----------------------------------------------------------------------------
#  Pure torch/math, non-neural, no gradients, no randomness.  Every query is
#  processed independently (per-trial features only; all statistics come from
#  the training split stored in `state`).
#
#  Idea
#  ----
#  Physiological binary problems hide their class information in very
#  different places: slow-potential shape (SCP), lateralised early potentials
#  (finger movements), band-specific spatial covariance (motor imagery ERD),
#  or channel-wise spectral/statistical envelopes (heart-sound spectrograms).
#  Rather than guessing, the program builds several complementary *views* of
#  each trial, fits one closed-form kernel ridge model per view, calibrates
#  every model with exact leave-one-out (LOO) predictions, and combines the
#  views by a greedy, replacement-based committee chosen on those LOO scores.
#
#  Views (all computed per trial):
#   1. shape : channel-wise means over K adaptive time windows (ERP / SCP).
#   2. spec  : log band power in log-spaced fractional frequency bands
#              (Hann taper, DC removed) + per-channel relative spectrum
#              (gain invariant -> robust to changing electrode impedance).
#   3. stats : per-channel mean, log-std, Hjorth mobility/complexity, skew,
#              log-kurtosis, robust quantiles of the standardised signal,
#              trend correlation, zero-crossing rate, autocorrelation, peak.
#   4. covX  : Riemannian tangent-space vectors of band-limited spatial
#              covariances.  Band covariances are obtained directly from the
#              cross-spectrum Re(X X^H) summed over the band's FFT bins (exact
#              band filtering without leakage across trials).  Shrinkage is
#              set from degrees of freedom (D vs 2*bins), the reference point
#              is the log-Euclidean mean of training covariances, and
#              covariances are whitened by it before matrix log.  Bands with
#              too few degrees of freedom are skipped (spec covers them).
#
#  Per-view learner:
#   features -> training z-score -> soft clip 3*tanh(z/3) (outlier trials /
#   artefacts cannot dominate) -> kernel (linear, RBF g=0.3, RBF g=1.5, all
#   with +1 bias) -> ridge in the dual.  One eigendecomposition per kernel
#   gives exact LOO predictions for a 29-point ridge grid at once.  The
#   selection objective is LOO accuracy minus a small squared-hinge penalty
#   on RMS-normalised margins, smoothed over neighbouring ridge values (this
#   reduces the noise of hyper-parameter choice with ~130-200 trials; ties go
#   to stronger regularisation, which helps with weak / noisy labels).
#
#  Committee:
#   LOO scores of each view are scaled to unit RMS margin; a Caruana-style
#   greedy selection with replacement (25 steps, best-so-far snapshot,
#   later/larger committees preferred on ties) yields integer weights.  The
#   final score is the weighted sum of view scores.
# =============================================================================
import math
import torch

LAMS = [10.0 ** (-3.0 + 0.25 * i) for i in range(29)]
GAMMAS = (0.0, 0.3, 1.5)
F64 = torch.float64


def _logbands(F, nb):
    # log-spaced FFT-bin bands over non-DC bins [1, F)
    edges = [1]
    for i in range(1, nb + 1):
        e = int(round(math.exp(math.log(max(F, 2)) * i / nb)))
        e = min(F, max(e, edges[-1] + 1))
        if e > edges[-1]:
            edges.append(e)
        if edges[-1] >= F:
            break
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def _meta(D, T):
    F = T // 2 + 1
    K = min(T, max(8, min(20, int(round(1.5 * math.sqrt(T))))))
    bounds = [int(round(i * T / K)) for i in range(K + 1)]
    nb = max(3, min(12, int(round(2.0 * math.log2(max(F, 2))))))
    fb = _logbands(F, nb)
    if len(fb) == 0:
        fb = [(0, F)]
    full = (1, F) if F > 1 else (0, F)
    cb = [full]
    for lo, hi in _logbands(F, 5):
        if 2 * (hi - lo) >= max(2.0, D / 2.0) and (lo, hi) != full:
            cb.append((lo, hi))
    shr = [min(0.9, max(0.01, D / (D + 2.0 * (hi - lo)))) for lo, hi in cb]
    lag = max(1, T // 16)
    return {'bounds': bounds, 'fb': fb, 'cb': cb, 'shr': shr, 'lag': lag,
            'D': D, 'T': T}


def _sd(v):
    mu = v.mean(-1, keepdim=True)
    return ((v - mu) ** 2).mean(-1).sqrt()


def _raw(x, meta):
    N, D, T = x.shape
    dev = x.device
    bnd = torch.tensor(meta['bounds'], device=dev)
    seglen = (bnd[1:] - bnd[:-1]).to(F64)
    flo = torch.tensor([a for a, b in meta['fb']], device=dev)
    fhi = torch.tensor([b for a, b in meta['fb']], device=dev)
    fw = (fhi - flo).to(F64).clamp_min(1.0)
    t = torch.arange(T, device=dev, dtype=F64)
    hann = 0.5 - 0.5 * torch.cos(2.0 * math.pi * (t + 0.5) / T)
    tc = t - t.mean()
    tc = tc / (tc.norm() + 1e-30)
    lag = meta['lag']
    qi = torch.tensor([int(round(f * (T - 1))) for f in (0.05, 0.25, 0.5, 0.75, 0.95)],
                      device=dev)
    eye = torch.eye(D, device=dev, dtype=F64)
    outs = {'shape': [], 'spec': [], 'stats': []}
    covs = [[] for _ in meta['cb']]
    step = max(1, int(5e6 // max(1, D * T)))
    for a in range(0, N, step):
        xc = x[a:a + step].to(F64)
        n = xc.shape[0]
        z0 = torch.zeros(n, D, 1, device=dev, dtype=F64)
        # ---- shape view: window means
        cs = torch.cat([z0, xc.cumsum(-1)], -1)
        seg = (cs[..., bnd[1:]] - cs[..., bnd[:-1]]) / seglen
        outs['shape'].append(seg.reshape(n, -1))
        del cs
        # ---- spectral view
        m = xc.mean(-1, keepdim=True)
        xd = xc - m
        Xw = torch.fft.rfft(xd * hann, dim=-1)
        P = Xw.real ** 2 + Xw.imag ** 2
        del Xw
        cP = torch.cat([z0, P.cumsum(-1)], -1)
        bp = (cP[..., fhi] - cP[..., flo]) / fw
        del P, cP
        e = 1e-8 * bp.mean((1, 2), keepdim=True) + 1e-30
        lb = torch.log(bp + e)
        rel = lb - torch.log(bp.sum(-1, keepdim=True) + e)
        outs['spec'].append(torch.cat([lb.reshape(n, -1), rel.reshape(n, -1)], 1))
        # ---- band covariances from the cross-spectrum
        X = torch.fft.rfft(xd, dim=-1)
        for j, (lo, hi) in enumerate(meta['cb']):
            Xr = X.real[..., lo:hi]
            Xi = X.imag[..., lo:hi]
            Cm = (Xr @ Xr.transpose(1, 2) + Xi @ Xi.transpose(1, 2)) / max(1, hi - lo)
            tr = Cm.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None]
            s = meta['shr'][j]
            Cm = (1.0 - s) * Cm + (s * tr + 1e-10 * tr + 1e-30) * eye
            covs[j].append(0.5 * (Cm + Cm.transpose(1, 2)))
        del X
        # ---- statistics view
        sd = _sd(xd)
        es = 1e-8 * sd.mean(1, keepdim=True) + 1e-30
        z = xd / (sd + es)[..., None]
        dx = xc[..., 1:] - xc[..., :-1]
        sdx = _sd(dx)
        ddx = dx[..., 1:] - dx[..., :-1]
        sdd = _sd(ddx)
        mob = torch.log((sdx + es) / (sd + es))
        comp = torch.log((sdd + es) / (sdx + es))
        skew = (z ** 3).mean(-1)
        kurt = torch.log((z ** 4).mean(-1) + 1e-6)
        qs = z.sort(-1).values[..., qi]
        slope = (z * tc).sum(-1) / math.sqrt(T)
        zcr = ((xd[..., 1:] * xd[..., :-1]) < 0).to(F64).mean(-1)
        if T > lag:
            acf = (z[..., lag:] * z[..., :-lag]).mean(-1)
        else:
            acf = torch.zeros_like(sd)
        amax = z.abs().amax(-1)
        st = torch.cat([m, torch.log(sd + es)[..., None], mob[..., None], comp[..., None],
                        skew[..., None], kurt[..., None], qs, slope[..., None],
                        zcr[..., None], acf[..., None], amax[..., None]], -1)
        outs['stats'].append(st.reshape(n, -1))
        del xc, xd, z, dx, ddx
    raw = {k: torch.nan_to_num(torch.cat(v, 0), nan=0.0, posinf=0.0, neginf=0.0)
           for k, v in outs.items()}
    covs = [torch.cat(c, 0) for c in covs]
    return raw, covs


def _logm(Cm):
    w, V = torch.linalg.eigh(Cm)
    w = w.clamp_min(w.amax(-1, keepdim=True).clamp_min(1e-300) * 1e-12)
    return (V * torch.log(w)[..., None, :]) @ V.transpose(-1, -2)


def _ref(Cm):
    # log-Euclidean mean of training covariances -> inverse square root
    Lm = _logm(Cm).mean(0)
    Lm = 0.5 * (Lm + Lm.T)
    w, V = torch.linalg.eigh(Lm)
    return (V * torch.exp(-0.5 * w)[None, :]) @ V.T


def _views(raw, covs, refs, D, dev):
    v = dict(raw)
    iu = torch.triu_indices(D, D, device=dev)
    wt = torch.full((iu.shape[1],), math.sqrt(2.0), dtype=F64, device=dev)
    wt[iu[0] == iu[1]] = 1.0
    for j in range(len(covs)):
        Pm = refs[j]
        M = Pm @ covs[j] @ Pm
        M = 0.5 * (M + M.transpose(-1, -2))
        L = _logm(M)
        v['cov%d' % j] = torch.nan_to_num(L[:, iu[0], iu[1]] * wt,
                                          nan=0.0, posinf=0.0, neginf=0.0)
    return v


def _std_fit(F):
    mu = F.mean(0)
    sd = ((F - mu) ** 2).mean(0).sqrt()
    ok = sd > (1e-9 * mu.abs() + 1e-30)
    sd = torch.where(ok, sd, torch.ones_like(sd))
    return mu, sd, ok.to(F64)


def _zs(F, mu, sd, ok):
    z = (F - mu) / sd * ok
    z = 3.0 * torch.tanh(z / 3.0)
    return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def _kern(A, B, g, p):
    G = (A @ B.T) / p
    if g > 0:
        na = (A * A).sum(1) / p
        nb = (B * B).sum(1) / p
        d2 = (na[:, None] + nb[None, :] - 2.0 * G).clamp_min(0.0)
        G = torch.exp(-g * d2)
    return G + 1.0


def _obj(P, mask):
    # LOO accuracy minus small squared hinge on RMS-normalised margins
    tr = (P * mask).sum(-1)
    oth = P.masked_fill(mask, -1e300).amax(-1)
    m = tr - oth
    acc = (m > 0).to(F64).mean(-1)
    r = m / torch.sqrt((m * m).mean(-1, keepdim=True) + 1e-300)
    h = (1.0 - r).clamp_min(0.0).pow(2).mean(-1)
    return acc - 0.05 * h


def _margins(P, mask):
    tr = (P * mask).sum(-1)
    oth = P.masked_fill(mask, -1e300).amax(-1)
    return tr - oth


def _select(Z, Y, mask, p):
    dev = Z.device
    lam = torch.tensor(LAMS, dtype=F64, device=dev)
    L = lam.shape[0]
    best = None
    for g in GAMMAS:
        K = _kern(Z, Z, g, p)
        K = 0.5 * (K + K.T)
        S, U = torch.linalg.eigh(K)
        S = S.clamp_min(0.0)
        UtY = U.T @ Y
        G = S[None, :] / (S[None, :] + lam[:, None])           # L x N
        Yh = U[None] @ (G[:, :, None] * UtY[None])             # L x N x C
        H = G @ (U * U).T                                      # L x N
        loo = (Yh - H[..., None] * Y[None]) / (1.0 - H).clamp_min(1e-9)[..., None]
        o = _obj(loo, mask)
        op = torch.cat([o[:1], o, o[-1:]])
        osm = 0.25 * op[:-2] + 0.5 * op[1:-1] + 0.25 * op[2:]
        i = L - 1 - int(torch.argmax(torch.flip(osm, [0])).item())
        sc = float(osm[i].item())
        if best is None or sc > best[0] + 1e-12:
            alpha = U @ (UtY / (S + lam[i])[:, None])
            best = (sc, g, alpha, loo[i])
        del K, U, Yh, H, loo
    return best


def fit(x, y):
    N, D, T = x.shape
    dev = x.device
    yi = y.long()
    C = int(yi.max().item()) + 1
    if C < 2:
        return {'const': True, 'C': max(C, 1)}
    meta = _meta(D, T)
    raw, covs = _raw(x, meta)
    refs = [_ref(c) for c in covs]
    views = _views(raw, covs, refs, D, dev)
    del raw, covs
    Y = -torch.ones(N, C, dtype=F64, device=dev)
    Y.scatter_(1, yi[:, None], 1.0)
    mask = Y > 0
    cands = []
    for name in views:
        F = views[name]
        mu, sd, ok = _std_fit(F)
        Z = _zs(F, mu, sd, ok)
        p = float(ok.sum().clamp_min(1.0).item())
        sc, g, alpha, loo = _select(Z, Y, mask, p)
        mg = _margins(loo, mask)
        scale = float(torch.sqrt((mg * mg).mean() + 1e-300).item())
        cands.append({'name': name, 'mu': mu, 'sd': sd, 'ok': ok, 'Z': Z, 'p': p,
                      'g': g, 'alpha': alpha, 'scale': scale, 'loo': loo / scale})
    del views
    # ---- greedy committee with replacement on LOO scores
    Ps = torch.stack([c['loo'] for c in cands], 0)              # M x N x C
    M = Ps.shape[0]
    o = _obj(Ps, mask)
    i0 = int(torch.argmax(o).item())
    cnt = [0] * M
    cnt[i0] = 1
    cur = Ps[i0].clone()
    best_o = float(o[i0].item())
    best_cnt = list(cnt)
    for _ in range(25):
        trial = cur[None] + Ps
        ot = _obj(trial, mask)
        k = int(torch.argmax(ot).item())
        cur = trial[k]
        cnt[k] += 1
        v = float(ot[k].item())
        if v >= best_o - 1e-12:
            best_o = v
            best_cnt = list(cnt)
    tot = float(sum(best_cnt))
    fams = []
    for c, w in zip(cands, best_cnt):
        if w > 0:
            fams.append({'name': c['name'], 'mu': c['mu'], 'sd': c['sd'], 'ok': c['ok'],
                         'Z': c['Z'], 'p': c['p'], 'g': c['g'], 'alpha': c['alpha'],
                         'w': w / (tot * c['scale'])})
    return {'const': False, 'C': C, 'meta': meta, 'refs': refs, 'fams': fams,
            'D': D, 'T': T}


def predict(q, state):
    Mq = q.shape[0]
    dev = q.device
    if state['const']:
        return torch.zeros(Mq, state['C'], dtype=torch.float32, device=dev)
    raw, covs = _raw(q, state['meta'])
    views = _views(raw, covs, state['refs'], state['D'], dev)
    out = torch.zeros(Mq, state['C'], dtype=F64, device=dev)
    for f in state['fams']:
        Zq = _zs(views[f['name']], f['mu'], f['sd'], f['ok'])
        Kq = _kern(Zq, f['Z'], f['g'], f['p'])
        out = out + f['w'] * (Kq @ f['alpha'])
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).float()
