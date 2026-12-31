# =============================================================================
#  Multi-View Kernel-Ridge Ensemble with Leave-One-Out Stacking (MVKR-LOO)
# -----------------------------------------------------------------------------
#  A non-neural, closed-form learner for multivariate time series classification.
#
#  1) Sample-local views (no statistics shared across queries):
#     stats : per-channel moments, Hjorth mobility and complexity, zero-crossing
#             rate, quantiles of the z-scored signal, segment means and log-stds,
#             relative log power in octave bands, spectral centroid.
#     spec  : per-channel relative log spectral density in about 32 log-spaced
#             bins. Bands are defined relative to Nyquist, so no sampling rate
#             is needed.
#     shr   : time-pooled raw waveform (ERP / slow-potential shape).
#     shz   : time-pooled z-scored waveform (gain-invariant shape).
#     rkx   : random dilated convolution features on the z-scored signal
#             (sum-zero 9-tap kernels over random channel subsets). Pooling
#             gives the proportion and the mean of positive values above
#             thresholds taken from training quantiles.
#     rkd   : the same on the first-difference signal.
#     cv*   : Riemannian tangent-space features of band-limited cross-spectral
#             covariance matrices, one per octave band plus the full band.
#             These are trace-normalized, shrunk, whitened by a frozen
#             log-Euclidean training mean and passed through matrix-log.
#             Trace normalization removes global gain changes between
#             recordings or sessions.
#     cvall : all covariance bands concatenated.
#
#  2) Each view is standardized with frozen training mean/std and clipped to
#     [-5,5] for robustness to artefacts. Two kernels per view: linear and RBF
#     (median heuristic). Two multi-view kernels average across views.
#
#  3) Every kernel gets a centered kernel ridge classifier on one-hot targets.
#     The regularization is chosen by exact closed-form leave-one-out from the
#     eigendecomposition. The criterion is LOO accuracy plus a small smooth
#     margin term. This works for tiny training sets and single-member classes.
#
#  4) Greedy ensemble selection with replacement on the LOO decision scores,
#     each normalized by its RMS, gives the frozen combination weights.
#
#  Prediction applies the frozen pipeline to each query independently.
#  It uses no randomness, labels, or ordering.
# =============================================================================
import math
import itertools
import torch
import torch.nn.functional as F

COMBOS = list(itertools.combinations(range(9), 3))
QLEV = (0.05, 0.25, 0.5, 0.75, 0.95)
SHRINK = 0.02
LMAX = 512


def chunk_rows(D, T):
    return int(max(1, min(64, 6000000 // max(1, D * T))))


def make_bands(T):
    # octave bands on rfft bins, top band at Nyquist, residual lowest band
    nf = T // 2 + 1
    bands = []
    hi = nf
    while hi > 2 and len(bands) < 10:
        lo = max(1, hi // 2)
        bands.append((lo, hi))
        hi = lo
    if hi > 1:
        bands.append((1, hi))
    return bands


def fine_edges(nf):
    nb = max(1, min(32, nf - 1))
    e = sorted(set(int(round(math.exp(math.log(nf) * i / nb))) for i in range(nb + 1)))
    e = [v for v in e if 1 <= v <= nf]
    if e[0] != 1:
        e = [1] + e
    if e[-1] != nf:
        e.append(nf)
    return list(zip(e[:-1], e[1:]))


def make_params(D, T, dev):
    P = {}
    tt = torch.linspace(-1.0, 1.0, T, device=dev)
    P['tt'] = tt
    P['tt2'] = float(tt.pow(2).mean())
    P['qidx'] = [int(round(qv * (T - 1))) for qv in QLEV]
    P['S'] = min(8, T)
    P['L'] = min(32, T)
    m = max(1, int(0.1 * T))
    w = torch.ones(T, device=dev)
    ramp = 0.5 * (1 - torch.cos(math.pi * (torch.arange(m, device=dev).float() + 0.5) / m))
    w[:m] = ramp
    w[T - m:] = ramp.flip(0)
    P['taper'] = w
    nf = T // 2 + 1
    P['nf'] = nf
    bands = make_bands(T)
    P['blo'] = torch.tensor([b[0] for b in bands], device=dev, dtype=torch.long)
    P['bhi'] = torch.tensor([b[1] for b in bands], device=dev, dtype=torch.long)
    P['bw'] = (P['bhi'] - P['blo']).double()
    fe = fine_edges(nf)
    P['flo'] = torch.tensor([b[0] for b in fe], device=dev, dtype=torch.long)
    P['fhi'] = torch.tensor([b[1] for b in fe], device=dev, dtype=torch.long)
    P['fw'] = (P['fhi'] - P['flo']).double()
    P['cb'] = bands + [(1, nf)]
    P['pool'] = max(1, int(math.ceil(T / LMAX)))
    P['cs'] = chunk_rows(D, T)
    iu = torch.triu_indices(D, D, device=dev)
    P['iu0'] = iu[0]
    P['iu1'] = iu[1]
    wt = torch.full((iu.shape[1],), math.sqrt(2.0), dtype=torch.float64, device=dev)
    wt[iu[0] == iu[1]] = 1.0
    P['wt'] = wt
    P['freq'] = torch.arange(1, nf, device=dev).double() / max(1, nf - 1)
    return P


def renorm(a):
    a = a - a.mean(-1, keepdim=True)
    return a / a.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-8)


def prep(x, P):
    # sample-local base representations for a chunk [B,D,T]
    x = x.float()
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    sd = xc.pow(2).mean(-1, keepdim=True).sqrt()
    sdc = sd.clamp_min(1e-8)
    z = xc / sdc
    lsd = torch.log(sd + 1e-8)
    skew = z.pow(3).mean(-1, keepdim=True)
    kurt = torch.log(z.pow(4).mean(-1, keepdim=True) + 1e-6)
    slope = (z * P['tt']).mean(-1, keepdim=True) / P['tt2']
    d1 = xc.diff(dim=-1)
    d2 = d1.diff(dim=-1)
    s1 = d1.pow(2).mean(-1, keepdim=True).sqrt()
    s2 = d2.pow(2).mean(-1, keepdim=True).sqrt()
    mob = torch.log(s1 + 1e-8) - lsd
    comp = torch.log(s2 + 1e-8) - torch.log(s1 + 1e-8)
    zcr = ((z[..., 1:] * z[..., :-1]) < 0).float().mean(-1, keepdim=True)
    zq = z.sort(-1).values[..., P['qidx']]
    S = P['S']
    segc = F.adaptive_avg_pool1d(xc, S)
    segz = segc / sdc
    segv = F.adaptive_avg_pool1d(xc * xc, S) - segc * segc
    lss = 0.5 * torch.log(segv.clamp_min(0) + 1e-12) - lsd
    # spectrum (tapered periodogram, band sums via double cumulative sums)
    Xf = torch.fft.rfft(xc * P['taper'], dim=-1)
    pw = Xf.real.pow(2) + Xf.imag.pow(2)
    pwd = pw.double()
    cs = F.pad(pwd.cumsum(-1), (1, 0))
    nf = P['nf']
    tot = (cs[..., nf] - cs[..., 1]).clamp_min(1e-30)
    dens = (tot / max(1, nf - 1)).unsqueeze(-1)
    ob = (cs.index_select(-1, P['bhi']) - cs.index_select(-1, P['blo'])) / P['bw']
    orel = torch.log(ob.clamp_min(0) / dens + 1e-7).float()
    fb = (cs.index_select(-1, P['fhi']) - cs.index_select(-1, P['flo'])) / P['fw']
    frel = torch.log(fb.clamp_min(0) / dens + 1e-7).float()
    cent = ((pwd[..., 1:] * P['freq']).sum(-1, keepdim=True) / tot.unsqueeze(-1)).float()
    st = torch.cat([mu, lsd, skew, kurt, slope, mob, comp, zcr, zq, segc, segz, lss, orel, cent], -1).flatten(1)
    L = P['L']
    shr = F.adaptive_avg_pool1d(x, L).flatten(1)
    shz = F.adaptive_avg_pool1d(z, L).flatten(1)
    # band-limited cross-spectral covariance matrices
    cl = []
    for lo, hi in P['cb']:
        Xb = Xf[..., lo:hi].to(torch.complex128)
        cl.append((Xb @ Xb.conj().transpose(-1, -2)).real)
    covs = torch.stack(cl, 1)
    s = z
    if P['pool'] > 1:
        s = F.avg_pool1d(s, P['pool'], P['pool'])
    s = renorm(s)
    sdf = renorm(s.diff(dim=-1))
    return dict(stats=st, spec=frel.flatten(1), shr=shr, shz=shz, covs=covs, s=s, sd=sdf)


def make_rocket(s, gen, nb=3):
    # frozen random dilated kernels; thresholds from training-output quantiles
    N, D, L = s.shape
    dev = s.device
    rows = [[2.0 if j in c else -1.0 for j in range(9)] for c in COMBOS]
    base = torch.tensor(rows, device=dev)
    K = base.shape[0]
    maxe = math.log2((L - 1) / 8.0) if L > 9 else 0.0
    dil = sorted(set(int(2.0 ** (maxe * i / 7.0)) for i in range(8)))
    cmax = min(D, 9)
    ar = torch.arange(K, device=dev)
    R = []
    for j, d in enumerate(dil):
        u = torch.rand(K, generator=gen, device=dev)
        nch = torch.floor(torch.exp(u * math.log2(cmax + 1) * math.log(2.0))).clamp(1, cmax)
        rk = torch.rand(K, D, generator=gen, device=dev).argsort(1).argsort(1)
        M = (rk < nch[:, None]).float()
        W = base[:, None, :] * M[:, :, None]
        ex = torch.randint(0, N, (K,), generator=gen, device=dev)
        o = F.conv1d(s[ex], W, padding=4 * d, dilation=d)[ar, ar]
        a = min(4 * d, (L - 1) // 2)
        oc = o[:, a:L - a].sort(1).values
        Lv = oc.shape[1]
        ql = 0.05 + 0.9 * (torch.arange(nb, device=dev).float()[None, :]
                           + torch.rand(K, nb, generator=gen, device=dev)) / nb
        bias = oc.gather(1, (ql * (Lv - 1)).round().long())
        nopad = ((ar + j) % 2) == 1
        m = torch.ones(K, L, device=dev)
        if 8 * d < L:
            edge = torch.zeros(L, dtype=torch.bool, device=dev)
            edge[:4 * d] = True
            edge[L - 4 * d:] = True
            m[nopad[:, None] & edge[None, :]] = 0.0
        R.append((d, W, bias, m, m.sum(1).clamp_min(1.0)))
    return R


def rocket_feats(s, R):
    outs = []
    for d, W, bias, m, cnt in R:
        o = F.conv1d(s, W, padding=4 * d, dilation=d)
        v = o.unsqueeze(2) - bias[None, :, :, None]
        mm = m[None, :, None, :]
        pos = (v > 0).float() * mm
        npos = pos.sum(-1)
        ppv = npos / cnt[None, :, None]
        mpv = (v.clamp_min(0) * mm).sum(-1) / (npos + 1.0)
        outs.append(ppv.flatten(1))
        outs.append(mpv.flatten(1))
    return torch.cat(outs, 1)


def sym_fun(C, fn):
    e, V = torch.linalg.eigh(C)
    return (V * fn(e).unsqueeze(-2)) @ V.transpose(-1, -2)


def cov_norm(C):
    D = C.shape[-1]
    C = 0.5 * (C + C.transpose(-1, -2))
    tr = C.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
    Cn = C * (D / tr)[..., None, None]
    I = torch.eye(D, dtype=C.dtype, device=C.device)
    Cn = (1 - SHRINK) * Cn + SHRINK * I
    return Cn, torch.log(tr / D)


def tangent(covs, refs, P):
    Cn, ltr = cov_norm(covs)
    S = refs @ Cn @ refs
    S = 0.5 * (S + S.transpose(-1, -2))
    Lg = sym_fun(S, lambda e: torch.log(e.clamp_min(1e-12)))
    v = Lg[..., P['iu0'], P['iu1']] * P['wt']
    return torch.cat([v, ltr.unsqueeze(-1)], -1).float()


def make_blocks(pp, P, need=None):
    bl = {}
    for k in ('stats', 'spec', 'shr', 'shz'):
        if need is None or k in need:
            bl[k] = pp[k]
    if need is None or 'rkx' in need:
        bl['rkx'] = rocket_feats(pp['s'], P['rkx'])
    if need is None or 'rkd' in need:
        bl['rkd'] = rocket_feats(pp['sd'], P['rkd'])
    if need is None or any(k.startswith('cv') for k in need):
        tg = tangent(pp['covs'], P['refs'], P)
        for j in range(tg.shape[1]):
            bl['cv%d' % j] = tg[:, j]
        bl['cvall'] = tg.flatten(1)
    return bl


def crit(Pm, y):
    # LOO accuracy plus a small scale-free smooth margin (tie-breaker)
    N = Pm.shape[0]
    ar = torch.arange(N, device=Pm.device)
    pt = Pm[ar, y]
    Q = Pm.clone()
    Q[ar, y] = -float('inf')
    mg = pt - Q.max(1).values
    acc = (mg > 0).double().mean()
    sc = (Pm - Pm.mean(1, keepdim=True)).pow(2).mean().sqrt() + 1e-12
    soft = (mg / sc).clamp(-1, 1).mean()
    return float(acc + 0.1 * soft)


def ridge_fit(K, Y, y):
    # centered kernel ridge, lambda chosen by exact closed-form LOO
    N = K.shape[0]
    rm = K.mean(0)
    mm = rm.mean()
    Kc = K - rm[None, :] - rm[:, None] + mm
    Kc = 0.5 * (Kc + Kc.T)
    ym = Y.mean(0)
    Yc = Y - ym
    s, U = torch.linalg.eigh(Kc)
    s = s.clamp_min(0)
    UY = U.T @ Yc
    U2 = U * U
    sc = float(s.sum()) / max(1, N - 1)
    if not sc > 0:
        sc = 1.0
    best = None
    for k in range(4, -9, -1):
        lam = sc * 10 ** (k / 2.0)
        g = s / (s + lam)
        Yh = U @ (g[:, None] * UY) + ym
        h = U2 @ g + 1.0 / N
        r = (Y - Yh) / (1 - h).clamp_min(1e-6)[:, None]
        Lo = Y - r
        c = crit(Lo, y)
        if best is None or c > best[0] + 1e-12:
            best = (c, lam, Lo)
    c, lam, Lo = best
    alpha = U @ ((1.0 / (s + lam))[:, None] * UY)
    return dict(c=c, alpha=alpha, rm=rm, mm=mm, ym=ym, loo=Lo)


def ensemble(models, y):
    # greedy forward selection with replacement on RMS-normalized LOO scores
    Zs = []
    for m in models:
        Lo = m['loo']
        Lc = Lo - Lo.mean(1, keepdim=True)
        r = float(Lc.pow(2).mean().sqrt().clamp_min(1e-12))
        m['rms'] = r
        Zs.append(Lc / r)
    n = len(models)
    order = sorted(range(n), key=lambda i: -models[i]['c'])
    cnt = [0] * n
    cnt[order[0]] = 1
    E = Zs[order[0]].clone()
    cur = crit(E, y)
    if n >= 3:
        E3 = Zs[order[0]] + Zs[order[1]] + Zs[order[2]]
        c3 = crit(E3, y)
        if c3 >= cur:
            cnt = [0] * n
            for i in order[:3]:
                cnt[i] = 1
            E = E3
            cur = c3
    for step in range(20):
        bi, bc = -1, cur
        for i in range(n):
            c = crit(E + Zs[i], y)
            if c > bc + 1e-9:
                bi, bc = i, c
        if bi < 0:
            break
        E = E + Zs[bi]
        cnt[bi] += 1
        cur = bc
    tot = float(sum(cnt))
    return [c / tot for c in cnt]


def fit(x, y):
    with torch.no_grad():
        dev = x.device
        N, D, T = x.shape
        y = y.long()
        C = int(y.max().item()) + 1
        P = make_params(D, T, dev)
        cs = P['cs']
        gen = torch.Generator(device=dev)
        gen.manual_seed(8021)
        parts = [prep(x[i:i + cs], P) for i in range(0, N, cs)]
        pp = {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}
        del parts
        P['rkx'] = make_rocket(pp['s'], gen)
        P['rkd'] = make_rocket(pp['sd'], gen)
        acc = None
        for i in range(0, N, cs):
            Cn, _ = cov_norm(pp['covs'][i:i + cs])
            Lg = sym_fun(Cn, lambda e: torch.log(e.clamp_min(1e-12))).sum(0)
            acc = Lg if acc is None else acc + Lg
        Lm = acc / N
        Lm = 0.5 * (Lm + Lm.transpose(-1, -2))
        P['refs'] = sym_fun(Lm, lambda e: torch.exp(-0.5 * e))
        blist = [make_blocks({k: v[i:i + cs] for k, v in pp.items()}, P) for i in range(0, N, cs)]
        raw = {k: torch.cat([b[k] for b in blist], 0) for k in blist[0]}
        del blist, pp
        Y = F.one_hot(y, C).double()
        iu = torch.triu_indices(N, N, 1, device=dev)
        binfo = {}
        kern = {}
        for name, X in raw.items():
            X = torch.nan_to_num(X.float(), nan=0.0, posinf=0.0, neginf=0.0)
            mu = X.mean(0)
            sd = X.std(0)
            sd = torch.where(sd > 1e-8, sd, torch.full_like(sd, 1e30))
            Z = ((X - mu) / sd).clamp(-5, 5)
            Fd = Z.shape[1]
            Kl = (Z @ Z.T).double() / Fd
            dg = Kl.diagonal().clone()
            D2 = (dg[:, None] + dg[None, :] - 2 * Kl).clamp_min(0)
            med = float(D2[iu[0], iu[1]].median()) if N > 1 else 1.0
            gam = 1.0 / med if med > 1e-12 else 1.0
            kern[(name, 'lin')] = Kl
            kern[(name, 'rbf')] = torch.exp(-gam * D2)
            binfo[name] = dict(mu=mu, sd=sd, Z=Z, dtr=dg, gam=gam, Fd=Fd)
        cands = []
        for name in raw:
            cands.append([(name, 'lin')])
            cands.append([(name, 'rbf')])
        mk = [k for k in ('stats', 'spec', 'shr', 'shz', 'rkx', 'rkd', 'cvall') if k in raw]
        cands.append([(k, 'lin') for k in mk])
        cands.append([(k, 'rbf') for k in mk])
        models = []
        for pr in cands:
            Kx = sum(kern[p] for p in pr) / len(pr)
            r = ridge_fit(Kx, Y, y)
            r['parts'] = pr
            models.append(r)
        w = ensemble(models, y)
        keep = []
        used = set()
        for m, wi in zip(models, w):
            if wi > 0:
                keep.append(dict(parts=m['parts'], alpha=m['alpha'], rm=m['rm'], mm=m['mm'],
                                 ym=m['ym'], rms=m['rms'], w=wi))
                for p in m['parts']:
                    used.add(p[0])
        if 'rkx' not in used:
            P['rkx'] = []
        if 'rkd' not in used:
            P['rkd'] = []
        return dict(P=P, C=C, blocks={k: binfo[k] for k in used}, models=keep, need=used)


def _query(q, state):
    with torch.no_grad():
        P = state['P']
        C = state['C']
        M = q.shape[0]
        cs = P['cs']
        need = state['need']
        out = []
        for i in range(0, M, cs):
            pp = prep(q[i:i + cs], P)
            bl = make_blocks(pp, P, need)
            B = q[i:i + cs].shape[0]
            kq = {}
            for name, bs in state['blocks'].items():
                X = torch.nan_to_num(bl[name].float(), nan=0.0, posinf=0.0, neginf=0.0)
                Z = ((X - bs['mu']) / bs['sd']).clamp(-5, 5)
                kl = (Z @ bs['Z'].T).double() / bs['Fd']
                kq[(name, 'lin')] = kl
                dq = (Z * Z).sum(1).double() / bs['Fd']
                d2 = (dq[:, None] + bs['dtr'][None, :] - 2 * kl).clamp_min(0)
                kq[(name, 'rbf')] = torch.exp(-bs['gam'] * d2)
            score = torch.zeros(B, C, dtype=torch.float64, device=q.device)
            for m in state['models']:
                k = sum(kq[p] for p in m['parts']) / len(m['parts'])
                kc = k - k.mean(1, keepdim=True) - m['rm'][None, :] + m['mm']
                sc = kc @ m['alpha'] + m['ym']
                sc = (sc - sc.mean(1, keepdim=True)) / m['rms']
                score = score + m['w'] * sc
            out.append(score)
        res = torch.cat(out, 0).float()
        return torch.nan_to_num(res, nan=0.0, posinf=1e6, neginf=-1e6)

# A constant tensor shape prevents size-dependent floating point kernels
# from changing the thresholded features for very short trials.
def predict(q,state):
    m=state['P']['cs']
    blocks=[]
    for v in q.split(m):
        u=F.pad(v,(0,0,0,0,0,m-len(v)))
        blocks.append(_query(u,state)[:len(v)])
    return torch.cat(blocks)
