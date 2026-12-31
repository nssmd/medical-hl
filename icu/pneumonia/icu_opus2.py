import math
import torch

LO = [20, 3, 50, 30, 40, 15, 25, 40, 15, 25, 0.1, 1, 2, 8, 100, 1.5, 15, 1, 0.1, 3, -10, 6.6, 8, 20, 21, 0.2, 0.8]
HI = [250, 70, 100, 43, 260, 180, 200, 260, 180, 200, 200, 2000, 25, 40, 180, 9, 1500, 250, 25, 60, 60, 7.9, 150, 700, 100, 30, 6.5]

VN = ['hr', 'rr', 'sp', 'tp', 'sbp', 'dbp', 'map']
VS = ['med', 'q1', 'q9', 'sd', 'sl', 'last']
LN = ['wbc', 'plt', 'hgb', 'rdw', 'na', 'k', 'glu', 'bun', 'cr', 'hco3', 'ag', 'ph', 'pco2', 'po2', 'fio2', 'lac', 'alb']
LS = ['med', 'mn', 'mx']
DN = ['sf_min', 'sf_med', 'sfa_med', 'sfa_min', 'pf_min', 'si_med', 'si_max', 'rox_med', 'tdev', 'wdev', 'bcr',
      'hypox', 'tachy', 'tachyc', 'art', 'abg', 'fiop', 'lacp', 'nlab', 'ndraw', 'ntemp']
NAMES = [a + '_' + b for b in VS for a in VN] + [a + '_' + b for b in LS for a in LN] + DN

PRI = [('tp_q9', 1), ('tdev', 1), ('rr_med', 1), ('rr_q9', 1), ('tachy', 1), ('sp_q1', -1), ('hypox', 1),
       ('sfa_med', -1), ('sfa_min', -1), ('sf_min', -1), ('fio2_mx', 1), ('pf_min', -1), ('wdev', 1),
       ('wbc_mx', 1), ('hr_med', 1), ('tachyc', 1), ('rox_med', -1), ('abg', 1), ('alb_mn', -1)]

EDGES = [-1.1503, -0.6745, -0.3186, 0.0, 0.3186, 0.6745, 1.1503]


def prep(x):
    v = x.to(torch.float64)
    nan = float('nan')
    v = torch.where(torch.isfinite(v), v, torch.full_like(v, nan))
    t = v[:, 3]
    t = torch.where((t > 80) & (t < 115), (t - 32) * 5.0 / 9.0, t)
    s = v[:, 2]
    s = torch.where((s > 0) & (s <= 1), s * 100, s)
    f = v[:, 24]
    f = torch.where((f > 0) & (f <= 1), f * 100, f)
    v = torch.cat([v[:, :2], s[:, None], t[:, None], v[:, 4:24], f[:, None], v[:, 25:]], 1)
    lo = torch.tensor(LO, dtype=v.dtype, device=v.device)[None, :, None]
    hi = torch.tensor(HI, dtype=v.dtype, device=v.device)[None, :, None]
    v = torch.where((v >= lo) & (v <= hi), v, torch.full_like(v, nan))
    return v


def ffill(V):
    m = ~torch.isnan(V)
    T = V.shape[-1]
    ar = torch.arange(T, device=V.device).expand(V.shape)
    idx = torch.where(m, ar, torch.full_like(ar, -1)).cummax(-1).values
    g = torch.gather(torch.nan_to_num(V, nan=0.0), -1, idx.clamp(min=0))
    return torch.where(idx >= 0, g, torch.full_like(g, float('nan')))


def basic(V):
    m = ~torch.isnan(V)
    T = V.shape[-1]
    nan = float('nan')
    inf = float('inf')
    c = m.sum(-1).to(V.dtype)
    cc = c.clamp(min=1)
    z = torch.where(m, V, torch.zeros_like(V))
    mean = z.sum(-1) / cc
    mn = torch.where(m, V, torch.full_like(V, inf)).amin(-1)
    mx = torch.where(m, V, torch.full_like(V, -inf)).amax(-1)
    dv = torch.where(m, V - mean[..., None], torch.zeros_like(V))
    sd = (dv.pow(2).sum(-1) / cc).sqrt()
    tt = torch.arange(T, device=V.device, dtype=V.dtype) / 12.0
    mf = m.to(V.dtype)
    tm = (mf * tt).sum(-1) / cc
    dt = (tt - tm[..., None]) * mf
    vt = dt.pow(2).sum(-1)
    sl = (dt * dv).sum(-1) / vt.clamp(min=1e-9)
    ar = torch.arange(T, device=V.device).expand(V.shape)
    li = torch.where(m, ar, torch.full_like(ar, -1)).amax(-1)
    last = torch.gather(z, -1, li.clamp(min=0)[..., None]).squeeze(-1)
    med = torch.nanmedian(V, dim=-1).values
    has = c > 0

    def nf(a, g):
        return torch.where(g, a, torch.full_like(a, nan))
    return dict(c=c, mean=nf(mean, has), mn=nf(mn, has), mx=nf(mx, has), sd=nf(sd, c >= 2),
                sl=nf(sl, (c >= 3) & (vt > 0.05)), last=nf(last, has), med=nf(med, has))


def feats(v):
    nan = float('nan')

    def comb(a, b):
        return torch.where(torch.isnan(a), b, a)
    hr, rr, sp, tp = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    sbp = comb(v[:, 4], v[:, 7])
    dbp = comb(v[:, 5], v[:, 8])
    mp = comb(comb(v[:, 6], v[:, 9]), (sbp + 2 * dbp) / 3)
    vit = torch.stack([hr, rr, sp, tp, sbp, dbp, mp], 1)
    B = basic(vit)
    q1 = torch.nanquantile(vit, 0.1, dim=-1)
    q9 = torch.nanquantile(vit, 0.9, dim=-1)
    labs = v[:, 10:27]
    L = basic(labs)
    fi = ffill(v[:, 24])
    fia = torch.where(torch.isnan(fi), torch.full_like(fi, 21.0), fi)
    sf = sp / fi * 100
    sfa = sp / fia * 100
    pf = v[:, 23] / fia * 100
    si = hr / sbp
    rox = sfa / rr
    Bd = basic(torch.stack([sf, sfa, pf, si, rox], 1))

    def burden(a, g):
        m = ~torch.isnan(a)
        n = m.sum(-1)
        r = (g & m).sum(-1).to(a.dtype) / n.clamp(min=1)
        return torch.where(n > 0, r, torch.full_like(r, nan))
    tdev = basic((tp - 37.0).abs()[:, None])['mx'][:, 0]
    wdev = (L['med'][:, 0] / 8.0).log().abs()
    bcr = L['med'][:, 7] / L['med'][:, 8]
    ob = ~torch.isnan(v)
    dd = v.dtype
    art = ob[:, 4:7].any(2).any(1).to(dd)
    abg = ob[:, 21:24].any(2).any(1).to(dd)
    fiop = ob[:, 24].any(1).to(dd)
    lacp = ob[:, 25].any(1).to(dd)
    nlab = (L['c'] > 0).sum(1).to(dd) / 17.0
    ndraw = torch.log1p(L['c'].sum(1))
    ntemp = torch.log1p(B['c'][:, 3])
    der = torch.stack([Bd['mn'][:, 0], Bd['med'][:, 0], Bd['med'][:, 1], Bd['mn'][:, 1], Bd['mn'][:, 2],
                       Bd['med'][:, 3], Bd['mx'][:, 3], Bd['med'][:, 4], tdev, wdev, bcr,
                       burden(sp, sp < 92), burden(rr, rr > 22), burden(hr, hr > 100),
                       art, abg, fiop, lacp, nlab, ndraw, ntemp], 1)
    F = torch.cat([B['med'], q1, q9, B['sd'], B['sl'], B['last'], L['med'], L['mn'], L['mx'], der], 1)
    F = torch.where(torch.isfinite(F), F, torch.full_like(F, nan))
    P = torch.log1p(ob.sum(-1).to(dd))
    return F, P


def qtrans(F, S, cnt, keep):
    miss = torch.isnan(F) | (~keep)[None, :]
    vv = torch.nan_to_num(F, nan=0.0).T.contiguous()
    l = torch.searchsorted(S, vv, right=False)
    r = torch.searchsorted(S, vv, right=True)
    n = cnt.to(F.dtype)[:, None].clamp(min=1)
    u = ((l + r).to(F.dtype) * 0.5 + 0.5) / (n + 1)
    z = (math.sqrt(2.0) * torch.erfinv((2 * u - 1).clamp(-0.999, 0.999))).T
    z = torch.where(miss, torch.zeros_like(z), z).clamp(-3, 3)
    return z, miss


def design(Z, M):
    q2 = torch.where(M, torch.zeros_like(Z), 0.5 * (Z * Z - 1))
    return torch.cat([Z, q2], 1)


def kmeans(P, K):
    N = P.shape[0]
    X = (P - P.mean(0)) / P.std(0).clamp(min=1e-3)
    C0 = X.T @ X / max(N, 1) + 1e-9 * torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
    ev, evec = torch.linalg.eigh(C0)
    pc = X @ evec[:, -1]
    o = torch.argsort(pc)
    grp = torch.zeros(N, dtype=torch.long, device=X.device)
    grp[o] = (torch.arange(N, device=X.device) * K) // max(N, 1)
    ak = torch.arange(K, device=X.device)
    oh = (grp[:, None] == ak[None]).to(X.dtype)
    for it in range(30):
        C = (oh.T @ X) / oh.sum(0).clamp(min=1)[:, None]
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        grp = d.argmin(1)
        oh = (grp[:, None] == ak[None]).to(X.dtype)
    return oh


def stability(X, y, oh):
    yp = oh * y[:, None]
    yn = oh * (1 - y)[:, None]
    n1 = yp.sum(0)
    n0 = yn.sum(0)
    m1 = yp.T @ X / n1.clamp(min=1)[:, None]
    m0 = yn.T @ X / n0.clamp(min=1)[:, None]
    s1 = yp.T @ (X * X) / n1.clamp(min=1)[:, None] - m1 ** 2
    s0 = yn.T @ (X * X) / n0.clamp(min=1)[:, None] - m0 ** 2
    d = (m1 - m0) / ((s1 + s0).clamp(min=0) / 2 + 0.05).sqrt()
    w = (torch.minimum(n1, n0) * ((n1 >= 5) & (n0 >= 5)).to(X.dtype))[:, None]
    ws = w.sum()
    c = (w * d).sum(0) ** 2 / (ws * (w * d * d).sum(0) + 1e-9)
    c = torch.where(ws > 0, c, torch.ones_like(c)).clamp(0, 1)
    nk = oh.sum(0)
    pi = (nk / nk.sum().clamp(min=1))[:, None]
    mk = oh.T @ X / nk.clamp(min=1)[:, None]
    g = (pi * mk).sum(0)
    sh = (pi * (mk - g) ** 2).sum(0)
    vx = X.var(0).clamp(min=1e-6)
    eta = (sh / vx).clamp(0, 1)
    return (0.45 + 0.55 * c) / (1 + 2 * eta)


def folds(y, k):
    cp = torch.cumsum(y, 0) - 1
    cn = torch.cumsum(1 - y, 0) - 1
    return torch.where(y > 0.5, cp, cn).round().long() % k


def auc(s, y):
    r = torch.argsort(torch.argsort(s)).to(s.dtype) + 1
    n1 = y.sum()
    n0 = y.numel() - n1
    return ((r * y).sum() - n1 * (n1 + 1) / 2) / (n1 * n0).clamp(min=1)


def avgp(s, y):
    o = torch.argsort(s, descending=True)
    ys = y[o]
    tp = torch.cumsum(ys, 0)
    pr = tp / torch.arange(1, ys.numel() + 1, device=s.device, dtype=s.dtype)
    return (pr * ys).sum() / ys.sum().clamp(min=1)


def metric(s, y):
    return float(auc(s, y) + 0.5 * avgp(s, y))


def lda(X, y, a, lam):
    N, D = X.shape
    n1 = y.sum().clamp(min=1)
    n0 = (1 - y).sum().clamp(min=1)
    mu1 = (X * y[:, None]).sum(0) / n1
    mu0 = (X * (1 - y)[:, None]).sum(0) / n0
    R = X - torch.where(y[:, None] > 0.5, mu1[None], mu0[None])
    S = R.T @ R / max(N - 2, 1)
    dg = torch.diag(torch.diag(S))
    tr = torch.trace(S) / D
    I = torch.eye(D, dtype=X.dtype, device=X.device)
    A = (1 - a) * S + a * dg + (lam * tr + 1e-6) * I
    w = torch.linalg.solve(A, (mu1 - mu0)[:, None])[:, 0]
    b = -0.5 * ((mu1 + mu0) * w).sum()
    return w, b


def woe_table(Z, M, y, edges, alpha=12.0):
    D = Z.shape[1]
    bi = torch.bucketize(Z, edges)
    bi = torch.where(M, torch.full_like(bi, 8), bi)
    oh = (bi[..., None] == torch.arange(9, device=Z.device)).to(Z.dtype)
    pos = (oh * y[:, None, None]).sum(0)
    tot = oh.sum(0)

    def sm(a):
        core = a[:, :8]
        pad = torch.cat([core[:, :1], core, core[:, -1:]], 1)
        s = 0.25 * pad[:, :-2] + 0.5 * pad[:, 1:-1] + 0.25 * pad[:, 2:]
        return torch.cat([s, a[:, 8:]], 1)
    pos = sm(pos)
    tot = sm(tot)
    p = y.mean().clamp(1e-3, 1 - 1e-3)
    w = torch.log((pos + alpha * p) / (tot - pos + alpha * (1 - p))) - torch.log(p / (1 - p))
    return w


def woe_apply(Z, M, W, edges):
    D = Z.shape[1]
    bi = torch.bucketize(Z, edges)
    bi = torch.where(M, torch.full_like(bi, 8), bi)
    idx = torch.arange(D, device=Z.device)[None, :] * 9 + bi
    return W.reshape(-1)[idx]


def ridge(W, y, lam):
    D = W.shape[1]
    mw = W.mean(0)
    my = y.mean()
    Wc = W - mw
    G = Wc.T @ Wc
    tr = torch.trace(G) / D
    I = torch.eye(D, dtype=W.dtype, device=W.device)
    beta = torch.linalg.solve(G + (lam * tr + 1e-6) * I, (Wc.T @ (y - my))[:, None])[:, 0]
    b0 = my - (mw * beta).sum()
    return beta, b0


def smd(Z, y):
    n1 = y.sum().clamp(min=1)
    n0 = (1 - y).sum().clamp(min=1)
    m1 = (Z * y[:, None]).sum(0) / n1
    m0 = (Z * (1 - y)[:, None]).sum(0) / n0
    v1 = (((Z - m1) ** 2) * y[:, None]).sum(0) / n1
    v0 = (((Z - m0) ** 2) * (1 - y)[:, None]).sum(0) / n0
    return (m1 - m0) / ((v1 + v0) / 2 + 1e-3).sqrt()


def fit(x, y):
    torch.manual_seed(8021)
    with torch.no_grad():
        dv = x.device
        v = prep(x)
        F, P = feats(v)
        yy = y.to(device=dv, dtype=torch.float64)
        N, D = F.shape
        inf = float('inf')
        S = torch.sort(torch.where(torch.isnan(F), torch.full_like(F, inf), F).T.contiguous(), dim=1).values
        cnt = (~torch.isnan(F)).sum(0)
        keep = cnt >= 15
        Z, M = qtrans(F, S, cnt, keep)
        X = design(Z, M)
        oh = kmeans(P, 4)
        fac = stability(X, yy, oh)
        facz = fac[:D]
        Xf = X * fac
        edges = torch.tensor(EDGES, dtype=torch.float64, device=dv)
        K = 5
        fo = folds(yy, K)
        best = None
        for a in (0.2, 0.5, 0.8):
            for lam in (0.02, 0.1, 0.5):
                oof = torch.zeros(N, dtype=torch.float64, device=dv)
                for k in range(K):
                    tr = fo != k
                    te = fo == k
                    w, b = lda(Xf[tr], yy[tr], a, lam)
                    oof[te] = Xf[te] @ w + b
                sc = metric(oof, yy)
                if best is None or sc > best[0]:
                    best = (sc, a, lam)
        w_l, b_l = lda(Xf, yy, best[1], best[2])
        Wm = torch.zeros(N, D, dtype=torch.float64, device=dv)
        for k in range(K):
            tr = fo != k
            te = fo == k
            tab = woe_table(Z[tr], M[tr], yy[tr], edges)
            Wm[te] = woe_apply(Z[te], M[te], tab, edges)
        Wm = Wm * facz
        bestr = None
        for lam in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
            oof = torch.zeros(N, dtype=torch.float64, device=dv)
            for k in range(K):
                tr = fo != k
                te = fo == k
                be, b0 = ridge(Wm[tr], yy[tr], lam)
                oof[te] = Wm[te] @ be + b0
            sc = metric(oof, yy)
            if bestr is None or sc > bestr[0]:
                bestr = (sc, lam)
        beta, b0 = ridge(Wm, yy, bestr[1])
        tab = woe_table(Z, M, yy, edges)
        pidx = torch.tensor([NAMES.index(n) for n, s in PRI], device=dv, dtype=torch.long)
        psg = torch.tensor([float(s) for n, s in PRI], device=dv, dtype=torch.float64)
        d = smd(Z[:, pidx], yy)
        pw = (psg * d).clamp(min=0) * facz[pidx]
        pw = torch.where(pw.sum() > 0, pw, torch.ones_like(pw))
        pw = pw / pw.sum()
        coef = pw * psg
        s1 = Xf @ w_l + b_l
        s2 = (woe_apply(Z, M, tab, edges) * facz) @ beta + b0
        s3 = Z[:, pidx] @ coef
        sd1 = s1.std().clamp(min=1e-9)
        sd2 = s2.std().clamp(min=1e-9)
        sd3 = s3.std().clamp(min=1e-9)
        state = dict(S=S, cnt=cnt, keep=keep, fac=fac, facz=facz, w_l=w_l, b_l=b_l, tab=tab, beta=beta,
                     b0=b0, pidx=pidx, coef=coef, edges=edges,
                     wt=torch.stack([0.4 / sd1, 0.4 / sd2, 0.2 / sd3]))
        return state


def predict(q, state):
    with torch.no_grad():
        v = prep(q)
        F, P = feats(v)
        Z, M = qtrans(F, state['S'], state['cnt'], state['keep'])
        X = design(Z, M) * state['fac']
        s1 = X @ state['w_l'] + state['b_l']
        s2 = (woe_apply(Z, M, state['tab'], state['edges']) * state['facz']) @ state['beta'] + state['b0']
        s3 = Z[:, state['pidx']] @ state['coef']
        wt = state['wt']
        out = wt[0] * s1 + wt[1] * s2 + wt[2] * s3
        out = torch.nan_to_num(out, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50, 50)
        return out.to(torch.float32)
