import math
import torch

LOGV = [0, 1, 2, 5, 6, 8, 13, 20, 35, 36, 38]
STATIC = [3, 12, 17, 18]
DYN = [i for i in range(41) if i not in STATIC]
CDM = 'donot_use_mm_for_euclid_dist'


def _feats(x):
    dev = x.device
    x = x.float()
    M = x.shape[0]
    cnt = torch.nan_to_num(x[..., 0], nan=0.0)
    obs = cnt > 0
    v = x[..., 1:5].clone()
    ur = v[:, 37, :, 0]
    ut = torch.where(obs[:, 37], ur * cnt[:, 37], torch.zeros_like(ur)).clamp(min=0)
    urine_tot = torch.log1p(ut.sum(-1))
    urine_late = torch.log1p(ut[:, 24:].sum(-1))
    lv = torch.tensor(LOGV, device=dev)
    v[:, lv] = torch.log1p(v[:, lv].clamp(min=0))
    mean = v[..., 0]
    mn = v[..., 1]
    mx = v[..., 2]
    last = v[..., 3]
    nan = float('nan')
    nobs = obs.sum(-1).float()
    has = nobs > 0
    z = torch.zeros_like(mean)
    w = torch.where(obs, cnt, z)
    mz = torch.where(obs, mean, z)
    wmean = (w * mz).sum(-1) / w.sum(-1).clamp(min=1e-6)
    wmean = torch.where(has, wmean, torch.full_like(wmean, nan))
    vmin = torch.where(obs, mn, torch.full_like(mn, float('inf'))).amin(-1)
    vmin = torch.where(has, vmin, torch.full_like(vmin, nan))
    vmax = torch.where(obs, mx, torch.full_like(mx, -float('inf'))).amax(-1)
    vmax = torch.where(has, vmax, torch.full_like(vmax, nan))
    ar = torch.arange(48, device=dev).view(1, 1, 48).expand_as(mean)
    lastidx = torch.where(obs, ar, torch.full_like(ar, -1)).amax(-1).clamp(min=0)
    firstidx = torch.where(obs, ar, torch.full_like(ar, 99)).amin(-1).clamp(max=47)
    lastv = last.gather(-1, lastidx.unsqueeze(-1)).squeeze(-1)
    lastv = torch.where(has, lastv, torch.full_like(lastv, nan))
    firstv = mean.gather(-1, firstidx.unsqueeze(-1)).squeeze(-1)
    firstv = torch.where(has, firstv, torch.full_like(firstv, nan))
    ob2 = obs[..., 24:]
    n2 = ob2.sum(-1)
    m2 = torch.where(ob2, mean[..., 24:], z[..., 24:]).sum(-1) / n2.clamp(min=1)
    m2 = torch.where(n2 > 0, m2, torch.full_like(m2, nan))
    ob1 = obs[..., :24]
    n1 = ob1.sum(-1)
    m1 = torch.where(ob1, mean[..., :24], z[..., :24]).sum(-1) / n1.clamp(min=1)
    m1 = torch.where(n1 > 0, m1, torch.full_like(m1, nan))
    diff = m2 - m1
    mu = mz.sum(-1) / nobs.clamp(min=1)
    sd = torch.sqrt(torch.where(obs, (mean - mu.unsqueeze(-1)) ** 2, z).sum(-1) / nobs.clamp(min=1))
    sd = torch.where(nobs >= 2, sd, torch.full_like(sd, nan))
    cntf = torch.log1p(cnt.sum(-1))
    F = torch.stack([wmean, vmin, vmax, lastv, firstv, m2, diff, sd], -1)
    dyn = torch.tensor(DYN, device=dev)
    ic = torch.nan_to_num(lastv[:, 18], nan=0.0).round()
    icu = torch.stack([(ic == k).float() for k in (1, 2, 3, 4)], -1)
    extras = torch.stack([urine_tot, urine_late, torch.log1p(cnt.sum((1, 2))), has.float().sum(-1)], -1)
    parts = [F[:, dyn].reshape(M, -1), lastv[:, [3, 12, 17]], cntf[:, dyn],
             has.float(), icu, extras]
    return torch.cat(parts, -1)


def _prep(R, st):
    R = torch.where(torch.isnan(R), st['med'].expand_as(R), R)
    R = torch.maximum(torch.minimum(R, st['hi']), st['lo'])
    Z = (R - st['mu']) / st['sd'] * st['good']
    return Z.clamp(-5, 5)


QL = None


def _qz(r):
    n = r.shape[0]
    lv = (torch.arange(128, device=r.device).float() + 0.5) / 128.0
    rq = torch.quantile(r, lv)
    sd = r.std()
    iqr = (torch.quantile(r, 0.75) - torch.quantile(r, 0.25)) / 1.34
    h = 0.9 * torch.minimum(sd, iqr).clamp(min=1e-3) * (n ** -0.2)
    return torch.stack([rq, torch.full_like(rq, h.item())], 0)


def _sf(rqh, v):
    rq = rqh[0]
    h = rqh[1, 0]
    outs = []
    for i in range(0, v.shape[0], 1024):
        vv = v[i:i + 1024]
        outs.append((0.5 * torch.erfc((vv.unsqueeze(-1) - rq) / (h * 1.4142135))).mean(-1))
    return torch.cat(outs, 0)


def _post(P):
    P = P.clamp(0.0, 1.0)
    return torch.cummin(P, dim=1).values


def _kern(A, B, kind, s):
    if kind == 'n':
        return A @ B.T / A.shape[1] + 1.0
    D2 = torch.cdist(A, B, compute_mode=CDM).pow(2)
    if kind == 'r':
        return torch.exp(-D2 / s)
    return torch.exp(-torch.sqrt(D2.clamp(min=0)) / math.sqrt(s))


def fit(x, y):
    torch.manual_seed(0)
    dev = x.device
    y = y.float()
    R = _feats(x)
    med = torch.nan_to_num(torch.nanmedian(R, 0).values, nan=0.0)
    R = torch.where(torch.isnan(R), med.expand_as(R), R)
    lo = torch.quantile(R, 0.01, dim=0)
    hi = torch.quantile(R, 0.99, dim=0)
    R = torch.maximum(torch.minimum(R, hi), lo)
    mu = R.mean(0)
    sd = R.std(0)
    good = (sd > 1e-6).float()
    sd = torch.where(sd > 1e-6, sd, torch.ones_like(sd))
    st = {'med': med, 'lo': lo, 'hi': hi, 'mu': mu, 'sd': sd, 'good': good}
    Z = _prep(R, st)
    N, P = Z.shape
    ks = torch.arange(1, 181, device=dev).float()
    Y = (y.unsqueeze(1) >= ks.unsqueeze(0)).float()
    ym = Y.mean(0)
    Yc = (Y - ym).double()
    t = torch.log1p(y)
    tc = (t - t.mean()) / t.std().clamp(min=1e-6)
    corr = (Z * tc.unsqueeze(1)).mean(0).abs()
    Zs = (Z - Z.mean(0)) / Z.std(0).clamp(min=1e-6)
    for thr in (3.0, 6.0, 10.0, 16.0, 25.0):
        b = (y >= thr).float()
        bc = (b - b.mean()) / b.std().clamp(min=1e-6)
        corr = corr + (Zs * bc.unsqueeze(1)).mean(0).abs()
    corr = corr / 6.0
    W0 = torch.ones(P, device=dev)
    W1 = corr / corr.max().clamp(min=1e-6)
    Ws = [W0, W1 ** 0.5, W1, W1 ** 2, W1 ** 3]
    cands = []
    thr = torch.log1p(ks - 0.5)
    tm = t.mean()
    Tc = (t - tm).double()

    def crps(S):
        return ((S - Y) ** 2).sum(1).mean().item()

    def evalK(K, wi, kind, s):
        l, U = torch.linalg.eigh(K.double())
        l = l.clamp(min=0)
        UtY = U.T @ Yc
        UtT = U.T @ Tc
        U2 = U * U
        base = l.mean()
        best = None
        bestT = None
        for e10 in torch.linspace(-3.5, 1.5, 16).tolist():
            a = base * (10 ** e10)
            sv = l / (l + a)
            h = U2 @ sv
            om = (1 - h).clamp(min=1e-6)
            HY = U @ (sv.unsqueeze(1) * UtY)
            loo = Yc - (Yc - HY) / om.unsqueeze(1)
            raw = loo.float() + ym
            err = crps(_post(raw))
            if best is None or err < best[0]:
                best = (err, a, raw)
            HT = U @ (sv * UtT)
            r = ((Tc - HT) / om).float()
            mu = t - r
            rs = _qz(r)
            S = _sf(rs, thr.unsqueeze(0) - mu.unsqueeze(1))
            eT = crps(S)
            if bestT is None or eT < bestT[0]:
                bestT = (eT, a, S, r, mu, h)
        coef = (U @ (UtY / (l + best[1]).unsqueeze(1))).float()
        cands.append({'typ': 'krr', 'raw': best[2], 'coef': coef, 'wi': wi, 'kind': kind, 's': s})
        aT = bestT[1]
        r, mu = bestT[3], bestT[4]
        coefT = (U @ (UtT / (l + aT))).float()
        cands.append({'typ': 'loc', 'raw': bestT[2], 'coef': coefT, 'rs': _qz(r),
                      'wi': wi, 'kind': kind, 's': s})
        # heteroscedastic scale
        L = torch.log(r * r + 1e-3)
        Lm = L.mean()
        Lc = (L - Lm).double()
        UtL = U.T @ Lc
        bestH = None
        for e10 in (-1.0, 0.0, 1.0, 2.0):
            a = aT * (10 ** e10)
            sv = l / (l + a)
            h = U2 @ sv
            om = (1 - h).clamp(min=1e-6)
            HL = U @ (sv * UtL)
            gl = (Lc - (Lc - HL) / om).float() + Lm
            sc = torch.exp(0.5 * gl.clamp(-12, 6))
            zz = r / sc
            zs = _qz(zz)
            S = _sf(zs, (thr.unsqueeze(0) - mu.unsqueeze(1)) / sc.unsqueeze(1))
            eH = crps(S)
            if bestH is None or eH < bestH[0]:
                bestH = (eH, a, S, zs)
        coefL = (U @ (UtL / (l + bestH[1]))).float()
        cands.append({'typ': 'het', 'raw': bestH[2], 'coef': coefT, 'coefL': coefL, 'Lm': Lm,
                      'zs': bestH[3], 'wi': wi, 'kind': kind, 's': s})
        del U, U2, UtY

    def evalNW(D2, wi, s):
        Dc = D2.clone()
        Dc.fill_diagonal_(float('inf'))
        K = torch.exp(-(Dc - Dc.amin(1, keepdim=True)) / s)
        del Dc
        S = (K @ Y) / K.sum(1, keepdim=True).clamp(min=1e-12)
        cands.append({'typ': 'nw', 'raw': S, 'wi': wi, 'kind': 'r', 's': s})

    for wi, W in enumerate(Ws):
        Zw = Z * W
        D2 = torch.cdist(Zw, Zw, compute_mode=CDM).pow(2)
        m2 = D2.median().item()
        for kind, f in [('r', 0.5), ('r', 1.0), ('r', 2.0), ('l', 0.5), ('l', 1.0), ('l', 2.0)]:
            s = f * m2
            if kind == 'r':
                K = torch.exp(-D2 / s)
            else:
                K = torch.exp(-torch.sqrt(D2.clamp(min=0)) / math.sqrt(s))
            evalK(K, wi, kind, s)
            del K
        for f in (0.03, 0.06, 0.12, 0.25):
            evalNW(D2, wi, f * m2)
        if wi == 0:
            evalK(Zw @ Zw.T / P + 1.0, wi, 'n', 1.0)
        del D2
        torch.cuda.empty_cache()

    # greedy ensemble selection on LOO predictions
    C = len(cands)
    counts = [0] * C
    cur = torch.zeros_like(Y)
    n = 0
    for r in range(40):
        be, bc = None, None
        for c in range(C):
            bl = (cur + cands[c]['raw']) / (n + 1)
            if cands[c]['typ'] != 'krr' and n == 0:
                bl = cands[c]['raw']
            e = ((_post(bl) - Y) ** 2).sum(1).mean().item()
            if be is None or e < be:
                be, bc = e, c
        counts[bc] += 1
        cur = cur + cands[bc]['raw']
        n += 1
    blend = _post(cur / n)
    pl = torch.logit(blend.clamp(1e-4, 1 - 1e-4))
    kz = (torch.log(ks) - 2.0).unsqueeze(0)
    bestc = (((blend - Y) ** 2).sum(1).mean().item(), 1.0, 0.0, 0.0)
    for dd in (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3):
        for cc in (-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3):
            for gg in (-0.1, -0.05, 0.0, 0.05, 0.1):
                Pc = torch.sigmoid(dd * pl + cc + gg * kz)
                Pc = torch.where(blend >= 1 - 1e-4, blend, Pc)
                e = ((Pc - Y) ** 2).sum(1).mean().item()
                if e < bestc[0] - 1e-5:
                    bestc = (e, dd, cc, gg)
    comps = []
    for c in range(C):
        if counts[c] > 0:
            d = dict(cands[c])
            d.pop('raw')
            d['wt'] = counts[c] / n
            comps.append(d)
    state_thr = thr
    state = dict(st)
    state['Z'] = Z
    state['Ws'] = Ws
    state['ym'] = ym
    state['comps'] = comps
    state['thr'] = state_thr
    state['tm'] = tm
    state['Y'] = Y
    state['cal'] = (bestc[1], bestc[2], bestc[3])
    return state


def predict(q, state):
    with torch.no_grad():
        R = _feats(q)
        Zq = _prep(R, state)
        X = state['Z']
        out = torch.zeros(Zq.shape[0], 180, device=Zq.device)
        thr = state['thr'].unsqueeze(0)
        N = X.shape[0]
        for d in state['comps']:
            W = state['Ws'][d['wi']]
            typ = d['typ']
            if typ == 'nw':
                D2 = torch.cdist(Zq * W, X * W, compute_mode=CDM).pow(2)
                K = torch.exp(-(D2 - D2.amin(1, keepdim=True)) / d['s'])
                del D2
            else:
                K = _kern(Zq * W, X * W, d['kind'], d['s'])
            if typ == 'krr':
                S = K @ d['coef'] + state['ym']
            elif typ == 'nw':
                S = (K @ state['Y']) / K.sum(1, keepdim=True).clamp(min=1e-12)
            elif typ == 'loc':
                mu = K @ d['coef'] + state['tm']
                S = _sf(d['rs'], thr - mu.unsqueeze(1))
            else:
                mu = K @ d['coef'] + state['tm']
                g = K @ d['coefL'] + d['Lm']
                sc = torch.exp(0.5 * g.clamp(-12, 6))
                S = _sf(d['zs'], (thr - mu.unsqueeze(1)) / sc.unsqueeze(1))
            out = out + d['wt'] * S
        out = torch.nan_to_num(out, nan=0.5, posinf=1.0, neginf=0.0)
        out = _post(out)
        dd, cc, gg = state['cal']
        kz = (torch.log(torch.arange(1, 181, device=out.device).float()) - 2.0).unsqueeze(0)
        Pc = torch.sigmoid(dd * torch.logit(out.clamp(1e-4, 1 - 1e-4)) + cc + gg * kz)
        out = torch.where(out >= 1 - 1e-4, out, Pc)
        out = torch.nan_to_num(out, nan=0.5, posinf=1.0, neginf=0.0)
        return _post(out).contiguous()






