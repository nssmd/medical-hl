import torch, math

def _feats(x):
    # x [N,D,T] float32 cuda -> dict of feature groups [N,p]
    N, D, T = x.shape
    x = x.double()
    x = torch.nan_to_num(x)
    G = {}
    mu = x.mean(-1)
    sd = x.std(-1) + 1e-12
    xc = x - mu[..., None]
    q = torch.quantile(x, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=x.device, dtype=x.dtype), dim=-1).permute(1, 2, 0)
    dx = x[..., 1:] - x[..., :-1]
    tt = torch.linspace(-1, 1, T, device=x.device, dtype=x.dtype)
    slope = (xc * tt).sum(-1) / (tt * tt).sum()
    z = xc / sd[..., None]
    skew = (z ** 3).mean(-1)
    kurt = (z ** 4).mean(-1)
    G['stat'] = torch.cat([mu, torch.log(sd), q.reshape(N, -1), torch.log(dx.std(-1) + 1e-12), slope, skew, kurt.log()], 1)
    # segment means/stds
    S = 8 if T >= 16 else max(1, T // 2)
    seg = torch.nn.functional.adaptive_avg_pool1d(x, S)
    segsd = torch.nn.functional.adaptive_avg_pool1d(xc * xc, S).clamp_min(1e-24).log()
    G['seg'] = torch.cat([seg.reshape(N, -1), segsd.reshape(N, -1)], 1)
    # downsampled raw shape
    L = min(32, T)
    G['raw'] = torch.nn.functional.adaptive_avg_pool1d(x, L).reshape(N, -1)
    # spectra
    nb = 12
    F = T // 2 + 1
    edges = torch.unique(torch.round(torch.logspace(0, math.log10(F), nb + 1)).long().clamp(1, F))
    out = []
    for i in range(0, N, 32):
        P = torch.fft.rfft(xc[i:i + 32], dim=-1).abs() ** 2
        cs = torch.cat([torch.zeros_like(P[..., :1]), P.cumsum(-1)], -1)
        bands = []
        lo = 1
        for e in edges.tolist():
            if e <= lo:
                continue
            bands.append((cs[..., e] - cs[..., lo]) / (e - lo))
            lo = e
        B = torch.stack(bands, -1)
        tot = B.sum(-1, keepdim=True) + 1e-30
        out.append(torch.cat([torch.log(B + 1e-30 * 0 + tot * 1e-8), torch.log(B / tot + 1e-8)], -1).reshape(B.shape[0], -1))
    G['spec'] = torch.cat(out, 0)
    # finer linear-band log spectrum of channel-normalised signal (rhythm content)
    nf = 48
    fo = []
    for i in range(0, N, 32):
        P = torch.fft.rfft(z[i:i + 32], dim=-1).abs() ** 2
        P = torch.nn.functional.adaptive_avg_pool1d(P[..., 1:].reshape(-1, 1, F - 1), min(nf, F - 1)).reshape(P.shape[0], D, -1)
        fo.append(torch.log(P + 1e-6).reshape(P.shape[0], -1))
    G['fspec'] = torch.cat(fo, 0)
    # autocorrelation at a few lags
    lags = sorted(set([1, 2, 4, 8, 16, 32, max(1, T // 8), max(1, T // 4)]))
    lags = [l for l in lags if l < T - 1]
    ac = torch.stack([(z[..., l:] * z[..., :-l]).mean(-1) for l in lags], -1)
    G['ac'] = ac.reshape(N, -1)
    # covariance (correlation + log var handled in stat)
    if D > 1:
        C = torch.einsum('ndt,net->nde', z, z) / T
        iu = torch.triu_indices(D, D, 1, device=x.device)
        G['cov'] = C[:, iu[0], iu[1]]
    return G


def _cov_tangent(xtr, xq):
    def covs(x):
        x = x.double()
        xc = x - x.mean(-1, keepdim=True)
        C = torch.einsum('ndt,net->nde', xc, xc) / x.shape[-1]
        tr = torch.diagonal(C, dim1=1, dim2=2).mean(-1)
        D = x.shape[1]
        return C + (1e-4 * tr + 1e-20)[:, None, None] * torch.eye(D, device=x.device, dtype=C.dtype)
    Ct, Cq = covs(xtr), covs(xq)
    # per-channel scale normalisation from train
    R = Ct.mean(0)
    e, V = torch.linalg.eigh(R)
    e = e.clamp_min(e.max() * 1e-8)
    W = V @ torch.diag(e ** -0.5) @ V.T
    def tang(C):
        M = W @ C @ W
        M = (M + M.transpose(1, 2)) / 2
        ee, VV = torch.linalg.eigh(M)
        Lm = VV @ torch.diag_embed(torch.log(ee.clamp_min(1e-10))) @ VV.transpose(1, 2)
        D = C.shape[1]
        iu = torch.triu_indices(D, D, 0, device=C.device)
        w = torch.where(iu[0] == iu[1], 1.0, math.sqrt(2.0)).to(C.dtype)
        return Lm[:, iu[0], iu[1]] * w
    return tang(Ct), tang(Cq)


def _band_tangent(xtr, xq):
    # covariance tangent features in a few relative frequency bands
    T = xtr.shape[-1]
    F = T // 2 + 1
    fr = [0.0, 1.0 / 64, 1.0 / 16, 1.0 / 4, 1.0]
    outs_t, outs_q = {}, {}
    for bi in range(len(fr) - 1):
        lo = max(1, int(round(fr[bi] * (F - 1))))
        hi = max(lo + 1, int(round(fr[bi + 1] * (F - 1))) + 1)
        if hi - lo < 2 and bi > 0:
            continue
        def filt(z):
            res = []
            for i in range(0, z.shape[0], 32):
                P = torch.fft.rfft(z[i:i + 32].float(), dim=-1)
                m = torch.zeros(F, device=z.device)
                m[lo:min(hi, F)] = 1
                res.append(torch.fft.irfft(P * m, n=T, dim=-1))
            return torch.cat(res, 0)
        a, b = _cov_tangent(filt(xtr), filt(xq))
        outs_t['bt%d' % bi] = a
        outs_q['bt%d' % bi] = b
    return outs_t, outs_q


def _ridge_select(Ftr, Fq, y, C):
    n = Ftr.shape[0]
    Y = torch.nn.functional.one_hot(y, C).double()
    Ym = Y.mean(0)
    Yc = Y - Ym
    K = Ftr @ Ftr.T
    Kq = Fq @ Ftr.T
    s, U = torch.linalg.eigh(K)
    s = s.clamp_min(0)
    UtY = U.T @ Yc
    sc = s.mean().clamp_min(1e-12)
    best = None
    for lf in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100]:
        lam = lf * sc
        h = s / (s + lam)
        HY = U @ (h[:, None] * UtY)
        dH = (U * U * h).sum(1)
        # centering adds 1/n to hat diag
        dH = dH + 1.0 / n
        R = (Yc - HY) / (1 - dH).clamp_min(1e-6)[:, None]
        P = Yc - R
        acc = (P.argmax(1) == y).double().mean().item()
        mse = (R ** 2).mean().item()
        key = (acc, -mse)
        if best is None or key > best[0]:
            best = (key, lam, P)
    lam = best[1]
    Ploo = best[2]
    alpha = U @ ((1.0 / (s + lam))[:, None] * UtY)
    cnt = Y.sum(0)
    prior = (cnt + 5.0) / (n + 5.0 * C)
    return best[0], Kq @ alpha + prior, Ploo + prior


def _rocket(xtr, xq, nk=240, seed=1234):
    g = torch.Generator(device='cpu').manual_seed(seed)
    N, D, T = xtr.shape
    m = xtr.mean((0, 2), keepdim=True)
    s = xtr.std((0, 2), keepdim=True) + 1e-8
    a = (xtr - m) / s
    b = (xq - m) / s
    maxexp = math.log2(max(1.0, (T - 1) / 8.0))
    per = 24
    ft, fq = [], []
    for gi in range(nk // per):
        dil = int(2 ** (torch.rand(1, generator=g).item() * maxexp))
        W = torch.zeros(per, D, 9)
        for k in range(per):
            nc = min(D, int(torch.randint(1, 4, (1,), generator=g).item()))
            ch = torch.randperm(D, generator=g)[:nc]
            w = torch.randn(nc, 9, generator=g)
            w = w - w.mean(1, keepdim=True)
            W[k, ch] = w
        W = W.to(xtr.device)
        qs = torch.rand(per, generator=g).to(xtr.device) * 0.8 + 0.1
        pad = 4 * dil
        def conv(z):
            outs = []
            for i in range(0, z.shape[0], 64):
                outs.append(torch.nn.functional.conv1d(z[i:i + 64], W, padding=pad, dilation=dil))
            return torch.cat(outs, 0)
        ot = conv(a)
        sub = ot[:, :, ::max(1, T // 200)].permute(1, 0, 2).reshape(per, -1)
        bias = torch.stack([torch.quantile(sub[k], qs[k]) for k in range(per)])
        def pf(o):
            return torch.cat([(o > bias[None, :, None]).float().mean(-1), (o.amax(-1) - bias[None]) ], 1)
        ft.append(pf(ot))
        del ot
        fq.append(pf(conv(b)))
    return torch.cat(ft, 1).double(), torch.cat(fq, 1).double()


def _legacy(x, y, q, task):
    C = int(y.max().item()) + 1
    n = x.shape[0]
    Gt = _feats(x)
    Gq = _feats(q)
    rt, rq = _rocket(x, q)
    Gt['rocket'] = rt
    Gq['rocket'] = rq
    if x.shape[1] > 1:
        tt, tq = _cov_tangent(x, q)
        Gt['tan'] = tt
        Gq['tan'] = tq
        bt, bq = _band_tangent(x, q)
        Gt.update(bt)
        Gq.update(bq)
    groups = {}
    for k in Gt:
        a, b = torch.nan_to_num(Gt[k]), torch.nan_to_num(Gq[k])
        m = a.mean(0)
        s = a.std(0) + 1e-8
        a = ((a - m) / s).clamp(-6, 6)
        b = ((b - m) / s).clamp(-6, 6)
        w = 1.0 / math.sqrt(a.shape[1])
        groups[k] = (a * w, b * w)
    names = list(groups)
    cnt = torch.bincount(y, minlength=C)
    if int(cnt.min().item()) < 2:
        Ft = torch.cat([groups[k][0] for k in names], 1)
        Fq = torch.cat([groups[k][1] for k in names], 1)
        Dm = torch.cdist(Fq, Ft)
        out = torch.full((Fq.shape[0], C), -1e9, dtype=Dm.dtype, device=Dm.device)
        for c in range(C):
            mc = y == c
            if mc.any():
                out[:, c] = -Dm[:, mc].min(1).values
        return torch.nan_to_num(out, neginf=-1e9).float()
    cands = [names] + [[k] for k in names]
    if 'seg' in names and 'raw' in names:
        cands.append(['seg', 'raw', 'stat'])
    if 'spec' in names:
        cands.append(['spec', 'tan'] if 'tan' in names else ['spec', 'ac'])
    results = []
    for cd in cands:
        Ft = torch.cat([groups[k][0] for k in cd], 1)
        Fq = torch.cat([groups[k][1] for k in cd], 1)
        Ft_m = Ft.mean(0)
        key, sc, pl = _ridge_select(Ft - Ft_m, Fq - Ft_m, y, C)
        results.append((key, sc, pl))
    results.sort(key=lambda r: r[0], reverse=True)
    # small data: selection is noise -> average everything
    small = int(cnt.min().item()) < 6
    if small:
        # count-unbiased score: negative mean squared distance to class members
        snames = [k for k in names if not k.startswith('bt')]
        At = torch.cat([groups[k][0] for k in snames], 1)
        Bq = torch.cat([groups[k][1] for k in snames], 1)
        Dq = torch.cdist(Bq, At) ** 2
        Dt = torch.cdist(At, At) ** 2
        Dt.fill_diagonal_(float('nan'))
        def scorers(Dm):
            mean_s = torch.zeros(Dm.shape[0], C, dtype=Dm.dtype, device=Dm.device)
            nn_s = torch.zeros_like(mean_s)
            for c in range(C):
                sub = Dm[:, y == c]
                mean_s[:, c] = -torch.nanmean(sub, 1)
                nn_s[:, c] = -torch.nan_to_num(sub, nan=float('inf')).min(1).values
            return [mean_s, -mean_s, nn_s, -nn_s]
        St = scorers(Dt)
        Sq = scorers(Dq)
        accs = [((torch.nan_to_num(s, nan=-1e18, posinf=1e18, neginf=-1e18)).argmax(1) == y).double().mean().item() for s in St]
        # prefer non-flipped unless the flip is clearly supported by LOO on training
        pref = [0.0, -0.15, -0.02, -0.15]
        bi = max(range(4), key=lambda i: accs[i] + pref[i])
        out = Sq[bi]
        return torch.nan_to_num(out, nan=0.0, posinf=1e9, neginf=-1e9).float()
    # greedy ensemble selection (with replacement) on LOO predictions
    def ens_key(P):
        acc = (P.argmax(1) == y).double().mean().item()
        Y1 = torch.nn.functional.one_hot(y, C).double()
        mse = ((P - Y1) ** 2).mean().item()
        return (acc, -mse)
    chosen = [0]
    Ssum = results[0][2].clone()
    cur = ens_key(Ssum)
    for _ in range(12):
        bestk, bestj = None, None
        for j in range(len(results)):
            k2 = ens_key((Ssum + results[j][2]) / (len(chosen) + 1))
            if bestk is None or k2 > bestk:
                bestk, bestj = k2, j
        if len(chosen) < 3 or bestk >= cur:
            chosen.append(bestj)
            Ssum = Ssum + results[bestj][2]
            cur = bestk
        else:
            break
    out = sum(results[j][1] for j in chosen) / len(chosen)
    ploo = Ssum / len(chosen)
    if not small:
        # tune per-class offsets on LOO predictions to maximise accuracy
        bias = torch.zeros(C, dtype=out.dtype, device=out.device)
        def lacc(bb):
            return int(((ploo + bb).argmax(1) == y).sum().item())
        base_acc = lacc(bias)
        cur = base_acc
        spread = (ploo.max() - ploo.min()).item() + 1e-9
        grid = [spread * g / 40.0 for g in range(-12, 13)]
        for _ in range(2):
            for c in range(C):
                bestv, bestb = cur, bias[c].item()
                for gv in grid:
                    bb = bias.clone(); bb[c] = gv
                    a = lacc(bb)
                    if a > bestv or (a == bestv and abs(gv) < abs(bestb)):
                        bestv, bestb = a, gv
                bias[c] = bestb
                cur = bestv
        if False:
            out = out + 0.5 * bias
    return torch.nan_to_num(out).float()








def fit(x,y):
    return x,y

def predict(q,state):
    return _legacy(*state,q,'')
