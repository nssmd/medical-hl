import math
import torch

T = 72
NB = 8
KF = 5
LAMS = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
WMIX = [0.3, 0.4, 0.5, 0.6, 0.7]
PRIOR = 20.0
DT = torch.float64

RNG = [(20, 250), (2, 80), (40, 100), (30, 44), (30, 300), (10, 200), (20, 250),
       (30, 300), (10, 200), (20, 250), (0.05, 250), (1, 2500), (2, 25), (5, 40),
       (95, 200), (1, 12), (10, 2000), (0.5, 300), (0.05, 30), (2, 70), (-15, 70),
       (6.5, 8.0), (5, 200), (15, 800), (20, 100), (0.1, 35), (0.5, 8)]


def nanlike(a):
    return torch.full_like(a, float('nan'))


def clean(x):
    v = x.to(DT).clone()
    v = torch.where(torch.isfinite(v), v, nanlike(v))
    a = v[:, 3]
    v[:, 3] = torch.where((a > 50) & (a < 115), (a - 32.0) * (5.0 / 9.0), a)
    a = v[:, 2]
    v[:, 2] = torch.where((a > 0) & (a <= 1), a * 100.0, a)
    a = v[:, 24]
    v[:, 24] = torch.where((a > 0) & (a <= 1), a * 100.0, a)
    a = v[:, 10]
    v[:, 10] = torch.where(a >= 300, a / 1000.0, a)
    a = v[:, 11]
    v[:, 11] = torch.where(a >= 5000, a / 1000.0, a)
    a = v[:, 12]
    v[:, 12] = torch.where((a > 30) & (a <= 300), a / 10.0, a)
    a = v[:, 16]
    v[:, 16] = torch.where((a > 0) & (a <= 22), a * 18.016, a)
    a = v[:, 18]
    v[:, 18] = torch.where(a > 25, a / 88.4, a)
    a = v[:, 22]
    v[:, 22] = torch.where((a > 0) & (a <= 15), a * 7.50062, a)
    a = v[:, 23]
    v[:, 23] = torch.where((a > 0) & (a <= 20), a * 7.50062, a)
    a = v[:, 26]
    v[:, 26] = torch.where(a > 10, a / 10.0, a)
    lo = torch.tensor([r[0] for r in RNG], dtype=DT, device=v.device).view(1, -1, 1)
    hi = torch.tensor([r[1] for r in RNG], dtype=DT, device=v.device).view(1, -1, 1)
    v = torch.where((v >= lo) & (v <= hi), v, nanlike(v))
    v[:, 24] = v[:, 24].clamp_min(21.0)
    return v


def ffill(a):
    m = ~torch.isnan(a)
    L = a.shape[-1]
    t = torch.arange(L, device=a.device).view(1, L).repeat(a.shape[0], 1)
    neg = torch.full_like(t, -1)
    idx = torch.where(m, t, neg)
    idx = torch.cummax(idx, dim=-1).values
    out = a.gather(-1, idx.clamp_min(0))
    return torch.where(idx >= 0, out, nanlike(a))


def stats(S):
    B, C, L = S.shape
    m = ~torch.isnan(S)
    cnt = m.sum(-1)
    cf = cnt.to(DT)
    cz = cf.clamp_min(1.0)
    qv = torch.tensor([0.1, 0.5, 0.9], dtype=DT, device=S.device)
    q = torch.nanquantile(S, qv, dim=-1)
    t = torch.arange(L, device=S.device, dtype=DT)
    zs = torch.zeros_like(S)
    s0 = torch.where(m, S, zs)
    mean = s0.sum(-1) / cz
    tm = (m.to(DT) * t).sum(-1) / cz
    dv = torch.where(m, S - mean.unsqueeze(-1), zs)
    dtt = torch.where(m, t - tm.unsqueeze(-1), zs)
    sd = torch.sqrt((dv * dv).sum(-1) / cz)
    sd = torch.where(cnt >= 2, sd, nanlike(sd))
    sxx = (dtt * dtt).sum(-1)
    slope = (dv * dtt).sum(-1) / sxx.clamp_min(1e-9) * 12.0
    slope = torch.where(sxx > 1e-9, slope, nanlike(slope))
    ti = torch.arange(L, device=S.device).view(1, 1, L).repeat(B, C, 1)
    li = torch.where(m, ti, torch.full_like(ti, -1)).max(-1).values
    fi = torch.where(m, ti, torch.full_like(ti, L)).min(-1).values
    last = S.gather(-1, li.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    first = S.gather(-1, fi.clamp_max(L - 1).unsqueeze(-1)).squeeze(-1)
    empty = cnt == 0
    last = torch.where(empty, nanlike(last), last)
    first = torch.where(empty, nanlike(first), first)
    lc = torch.log1p(cf)
    out = torch.stack([q[0], q[1], q[2], last, first, sd, slope, lc], -1)
    return out.reshape(B, C * 8)


def frac(c, a):
    ok = ~torch.isnan(a)
    den = ok.sum(-1).to(DT)
    num = (c & ok).sum(-1).to(DT)
    r = num / den.clamp_min(1.0)
    return torch.where(den > 0, r, nanlike(r))


def anyv(c, a):
    ok = ~torch.isnan(a)
    den = ok.sum(-1).to(DT)
    num = (c & ok).sum(-1).to(DT)
    r = (num > 0).to(DT)
    return torch.where(den > 0, r, nanlike(r))


def feats(x):
    v = clean(x)
    cs = torch.where(torch.isnan(v[:, 4]), v[:, 7], v[:, 4])
    cd = torch.where(torch.isnan(v[:, 5]), v[:, 8], v[:, 5])
    cm = torch.where(torch.isnan(v[:, 6]), v[:, 9], v[:, 6])
    cm = torch.where(torch.isnan(cm), (cs + 2.0 * cd) / 3.0, cm)
    si = v[:, 0] / cs
    fio = ffill(v[:, 24])
    fio = torch.where(torch.isnan(fio), torch.full_like(fio, 21.0), fio)
    sf = v[:, 2] / (fio / 100.0)
    pf = v[:, 23] / (fio / 100.0)
    rox = sf / v[:, 1]
    S = torch.cat([v, torch.stack([cs, cd, cm, si, sf, pf, rox], 1)], 1)
    st = stats(S)
    hr, rr, sp, tp = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    fi, wbc, lac, ph, pco = v[:, 24], v[:, 10], v[:, 25], v[:, 21], v[:, 22]
    nl = (~torch.isnan(v[:, 10:])).any(-1).sum(-1).to(DT)
    cl = torch.stack([
        frac(hr > 100, hr), frac(rr >= 22, rr), frac(sp < 92, sp),
        anyv(tp >= 38, tp), anyv(tp < 36, tp), frac(cs <= 100, cs),
        frac(cm < 65, cm), anyv(fi > 21.5, fi), anyv(fi >= 40, fi),
        frac(sf < 315, sf), anyv((wbc > 12) | (wbc < 4), wbc),
        anyv(lac > 2, lac), anyv(ph < 7.35, ph), anyv(pco > 45, pco), nl], 1)
    Fe = torch.cat([st, cl], 1)
    ind = (~torch.isnan(v)).sum(-1).eq(0).to(DT)
    return Fe, ind


def linprep(Fe):
    qv = torch.tensor([0.01, 0.25, 0.5, 0.75, 0.99], dtype=DT, device=Fe.device)
    qs = torch.nan_to_num(torch.nanquantile(Fe, qv, dim=0), nan=0.0)
    lo, q1, md, q3, hi = qs[0], qs[1], qs[2], qs[3], qs[4]
    C = torch.minimum(torch.maximum(Fe, lo), hi)
    ok = ~torch.isnan(C)
    cnt = ok.sum(0).to(DT).clamp_min(1.0)
    zc = torch.zeros_like(C)
    mu = torch.where(ok, C, zc).sum(0) / cnt
    sd = torch.sqrt(torch.where(ok, (C - mu) ** 2, zc).sum(0) / cnt)
    sc = (q3 - q1) / 1.349
    sc = torch.where(sc > 1e-9, sc, sd)
    sc = torch.where(sc > 1e-9, sc, torch.ones_like(sc))
    return lo, hi, md, sc


def linx(Fe, ind, lo, hi, md, sc):
    C = torch.minimum(torch.maximum(Fe, lo), hi)
    z = ((C - md) / sc).clamp(-5.0, 5.0)
    z = torch.nan_to_num(z, nan=0.0, posinf=5.0, neginf=-5.0)
    return torch.cat([z, 0.5 * ind], 1)


def edges(Fe):
    lv = torch.arange(1, NB, dtype=DT, device=Fe.device) / NB
    E = torch.nan_to_num(torch.nanquantile(Fe, lv, dim=0), nan=0.0)
    return E.t().contiguous()


def binize(Fe, E):
    b = (Fe.unsqueeze(-1) > E.unsqueeze(0)).sum(-1)
    return torch.where(torch.isnan(Fe), torch.full_like(b, NB), b)


def smooth(c):
    o = c[:, :NB]
    z = torch.zeros(c.shape[0], 1, dtype=DT, device=c.device)
    lft = torch.cat([z, o[:, :-1]], 1)
    rgt = torch.cat([o[:, 1:], z], 1)
    return torch.cat([o + 0.5 * (lft + rgt), c[:, NB:]], 1)


def wtab(b, y):
    n = b.shape[0]
    pi = (float(y.sum().item()) + 1.0) / (n + 2.0)
    oh = (b.unsqueeze(-1) == torch.arange(NB + 1, device=b.device)).to(DT)
    pos = torch.einsum('n,npk->pk', y, oh)
    tot = oh.sum(0)
    ps = smooth(pos)
    ts = smooth(tot)
    ns = (ts - ps).clamp_min(0.0)
    lg = math.log(pi / (1.0 - pi))
    return torch.log((ps + PRIOR * pi) / (ns + PRIOR * (1.0 - pi))) - lg


def wapply(tab, b):
    P = tab.shape[0]
    return tab[torch.arange(P, device=b.device).unsqueeze(0), b]


def irls(X, y, lam, it=25):
    n, p = X.shape
    Xa = torch.cat([X, torch.ones(n, 1, dtype=DT, device=X.device)], 1)
    pen = torch.full((p + 1,), float(lam), dtype=DT, device=X.device)
    pen[-1] = 1e-6
    D = torch.diag(pen)
    b = torch.zeros(p + 1, dtype=DT, device=X.device)
    mm = y.mean().clamp(1e-3, 1 - 1e-3)
    b[-1] = torch.log(mm / (1 - mm))
    for i in range(it):
        eta = (Xa @ b).clamp(-30.0, 30.0)
        pr = torch.sigmoid(eta)
        w = (pr * (1 - pr)).clamp_min(1e-10)
        gr = Xa.t() @ (y - pr) - pen * b
        H = (Xa.t() * w) @ Xa + D
        b = b + torch.linalg.solve(H, gr)
    return b


def lscore(X, b):
    return X @ b[:-1] + b[-1]


def metric(s, y):
    n = s.shape[0]
    npos = float(y.sum().item())
    nneg = n - npos
    if npos < 1 or nneg < 1:
        return float('nan')
    o = torch.argsort(s, stable=True)
    r = torch.empty(n, dtype=DT, device=s.device)
    r[o] = torch.arange(1, n + 1, dtype=DT, device=s.device)
    auc = (r[y > 0].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)
    o2 = torch.argsort(-s, stable=True)
    yy = y[o2]
    tp = torch.cumsum(yy, 0)
    prec = tp / torch.arange(1, n + 1, dtype=DT, device=s.device)
    ap = (prec * yy).sum() / npos
    return float((auc + ap).item())


def foldmean(s, y, fold, kf):
    vals = []
    for k in range(kf):
        te = fold == k
        m = metric(s[te], y[te])
        if m == m:
            vals.append(m)
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def cvsel(X, y, fold, kf):
    n = X.shape[0]
    res = []
    oofs = []
    for lam in LAMS:
        oof = torch.zeros(n, dtype=DT, device=X.device)
        for k in range(kf):
            tr = fold != k
            te = ~tr
            b = irls(X[tr], y[tr], lam)
            oof[te] = lscore(X[te], b)
        res.append(foldmean(oof, y, fold, kf))
        oofs.append(oof)
    best = max(res)
    pick = 0
    for i in range(len(LAMS)):
        if res[i] >= best - 0.005:
            pick = i
    return LAMS[pick], oofs[pick]


def fit(x, y):
    torch.manual_seed(8021)
    dev = x.device
    yd = y.to(dev).to(DT).reshape(-1)
    Fe, ind = feats(x)
    n = Fe.shape[0]
    npos = int(yd.sum().item())
    nneg = n - npos
    lo, hi, md, sc = linprep(Fe)
    Xl = linx(Fe, ind, lo, hi, md, sc)
    E = edges(Fe)
    bb = binize(Fe, E)
    tab = wtab(bb, yd)
    if npos >= 2 and nneg >= 2:
        kf = max(2, min(KF, npos, nneg))
        g = torch.Generator()
        g.manual_seed(8021)
        perm = torch.randperm(n, generator=g).to(dev)
        yp = yd[perm]
        rp = torch.cumsum(yp, 0) - yp
        rn = torch.cumsum(1 - yp, 0) - (1 - yp)
        r = torch.where(yp > 0, rp, rn).round().long()
        fold = torch.empty(n, dtype=torch.long, device=dev)
        fold[perm] = r % kf
        Wo = torch.zeros_like(Fe)
        for k in range(kf):
            tr = fold != k
            te = ~tr
            t2 = wtab(bb[tr], yd[tr])
            Wo[te] = wapply(t2, bb[te])
        laml, ol = cvsel(Xl, yd, fold, kf)
        lamw, ow = cvsel(Wo, yd, fold, kf)
        m1 = float(ol.mean().item())
        s1 = max(float(ol.std().item()), 1e-9)
        m2 = float(ow.mean().item())
        s2 = max(float(ow.std().item()), 1e-9)
        z1 = (ol - m1) / s1
        z2 = (ow - m2) / s2
        wbest = 0.5
        sbest = -1e9
        for w in WMIX:
            s = foldmean(w * z1 + (1 - w) * z2, yd, fold, kf) - 0.02 * abs(w - 0.5)
            if s > sbest + 1e-12:
                sbest = s
                wbest = w
    else:
        Wo = wapply(tab, bb)
        laml = 30.0
        lamw = 30.0
        m1, s1, m2, s2, wbest = 0.0, 1.0, 0.0, 1.0, 0.5
    bl = irls(Xl, yd, laml)
    bw = irls(Wo, yd, lamw)
    return {'lo': lo, 'hi': hi, 'md': md, 'sc': sc, 'E': E, 'tab': tab,
            'bl': bl, 'bw': bw, 'm1': m1, 's1': s1, 'm2': m2, 's2': s2, 'w': wbest}


def predict(q, state):
    Fe, ind = feats(q)
    Xl = linx(Fe, ind, state['lo'], state['hi'], state['md'], state['sc'])
    sl = lscore(Xl, state['bl'])
    bb = binize(Fe, state['E'])
    Wq = wapply(state['tab'], bb)
    sw = lscore(Wq, state['bw'])
    w = state['w']
    out = w * (sl - state['m1']) / state['s1'] + (1 - w) * (sw - state['m2']) / state['s2']
    out = torch.nan_to_num(out, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50.0, 50.0)
    return out.to(torch.float32)
