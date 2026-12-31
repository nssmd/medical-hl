"""
Hourly early-sepsis warning: a non-neural, closed-form + histogram-forest learner.

Mechanism overview
------------------
1. Per-window feature extraction. The same function runs in fit and in predict,
   and each window is processed independently.
   * Values are harmonised to the PhysioNet units with safe rules: Fahrenheit
     temperature, FiO2 given in percent, saturation given as a fraction,
     haemoglobin in g/L, creatinine in umol/L, glucose in mmol/L and bilirubin
     in umol/L. Non-positive physiological readings are treated as missing.
   * Every channel is forward-filled within the 48 h window. A missing channel is
     imputed with a typical ICU value. Missing therefore reads as clinically
     neutral, and the model never learns to rely on raw missingness patterns,
     which change across sites.
   * Vitals are summarised by last value, 6 h mean, 24 h max and min, and a
     6 h vs 7-24 h trend. Persistence fractions are ratios of abnormal readings
     to observed readings, so they stay stable when charting gets sparser.
   * Labs are summarised by last value, change across the window, and worst
     values. Clinical composites are added: SIRS, qSOFA, a graded SOFA-like
     organ count, shock index, SpO2/FiO2, BUN/creatinine and pulse pressure.
   * ICU length of stay is reconstructed from the last observed ICULOS plus the
     hours elapsed since it, so it survives when that column is dropped.
   * All time reductions use a fixed pairwise addition tree built from
     element-wise ops. A score therefore does not depend on batch size or
     batch composition.
2. Robustness to changes in measurement practice. Each training window is used
   twice: once as recorded, and once with a random simulated change in
   measurement practice. The simulation thins observations at random per
   channel, removes whole lab channels, and charts vitals every 2-3 hours.
3. Model A is an additive model fitted in closed form. Every feature is
   expanded into piecewise-linear "hat" splines on knots that blend quantiles
   with an even grid. The fit is ridge least squares with a first-difference
   (P-spline) smoothness penalty, solved with a single linear solve and no
   iterative optimisation. The target is the official utility gain plus a
   little of the label, so the fitted value estimates the expected gain of
   alerting.
4. Model B is a bagged random forest of histogram regression trees. Splits are
   chosen by exact variance reduction on quantile bins, with random feature
   subsets per node and row subsampling per tree. The forest fits the
   remaining structure (interactions) left by model A.
5. The score is model A plus the forest average. A higher score means a higher
   expected utility of alerting. There is no hard threshold; the cutoff is
   chosen externally.
"""
import math
import torch

NB = 32          # quantile bins used by the forest
KN = 8           # spline knots per feature for the additive model
TREES = 40
DEPTH = 7
VIT = 7          # HR, O2Sat, Temp, SBP, MAP, DBP, Resp
# Typical (neutral) ICU values used to impute channels never seen in a window.
NORM = [80.0, 97.0, 36.9, 120.0, 80.0, 62.0, 18.0, 33.0, 0.0, 24.0, 0.21, 7.40,
        40.0, 97.0, 30.0, 15.0, 80.0, 8.8, 104.0, 0.9, 0.2, 115.0, 1.2, 2.0,
        3.5, 4.0, 0.6, 0.02, 31.0, 10.5, 32.0, 9.5, 300.0, 200.0, 62.0, 0.5,
        0.5, 0.5, -50.0, 20.0]
XMAX = [22, 19, 26, 31, 15, 10]   # worst-high labs: lactate, creat, bili, WBC, BUN, FiO2
XMIN = [33, 11, 9, 29]            # worst-low labs: platelets, pH, HCO3, Hgb


def tsum(v):
    # Sum over the 48-hour axis (dim 1) with a fixed addition tree.
    # The ops are element-wise, so results are identical for any batch size.
    s = v[:, 0:16] + v[:, 16:32] + v[:, 32:48]
    s = s[:, 0:8] + s[:, 8:16]
    s = s[:, 0:4] + s[:, 4:8]
    s = s[:, 0:2] + s[:, 2:4]
    return s[:, 0] + s[:, 1]


def keepnan(new, old):
    # Leave missing cells missing after a unit transformation.
    return torch.where(torch.isnan(old), old, new)


def clean(q):
    # Unit harmonisation and removal of impossible values. Works on a copy and
    # never mutates the input.
    v = q.clone()
    nan = float('nan')
    pos = [i for i in range(34) if i != 8]          # all but BaseExcess must be > 0
    s = v[:, :, pos]
    v[:, :, pos] = s.masked_fill(s <= 0, nan)
    t = v[:, :, 2]
    v[:, :, 2] = torch.where(t > 50.0, (t - 32.0) * (5.0 / 9.0), t)     # Fahrenheit
    for c in (1, 13):
        t = v[:, :, c]
        v[:, :, c] = torch.where(t <= 1.0, t * 100.0, t)               # fraction -> %
    t = v[:, :, 10]
    v[:, :, 10] = keepnan(torch.where(t > 1.5, t / 100.0, t).clamp(0.21, 1.0), t)
    t = v[:, :, 29]
    v[:, :, 29] = torch.where(t > 30.0, t / 10.0, t)                   # Hgb g/L
    t = v[:, :, 28]
    v[:, :, 28] = torch.where(t <= 1.0, t * 100.0, t)                  # Hct fraction
    t = v[:, :, 19]
    v[:, :, 19] = torch.where(t > 30.0, t / 88.4, t)                   # creat umol/L
    t = v[:, :, 21]
    v[:, :, 21] = torch.where(t < 25.0, t * 18.0, t)                   # glucose mmol/L
    for c in (20, 26):
        t = v[:, :, c]
        v[:, :, c] = torch.where(t > 40.0, t / 17.1, t)                # bili umol/L
    return v


def wstat(val, ok, tp, lo, hi):
    # Masked count, mean, max and min over window positions [lo, hi).
    # Position 47 is the current hour.
    m = ok & (tp >= lo) & (tp < hi)
    mf = m.float()
    c = tsum(mf)
    mean = tsum(val * mf) / c.clamp(min=1.0)
    mx = torch.where(m, val, -1e9).amax(1)
    mn = torch.where(m, val, 1e9).amin(1)
    return c, mean, mx, mn


def feats(q):
    # q: [B,48,40] with NaN for padding or missing. Returns [B,F] finite float32.
    dev = q.device
    v = clean(q)
    obs = torch.isfinite(v)
    v0 = torch.where(obs, v, 0.0)
    tp = torch.arange(48, device=dev, dtype=torch.float32).view(1, 48, 1)
    lidx = torch.where(obs, tp, -1.0).amax(1)              # index of last observation
    fidx = torch.where(obs, tp, 99.0).amin(1)              # index of first observation
    has = lidx >= 0
    last = v0.gather(1, lidx.clamp(min=0).long().unsqueeze(1)).squeeze(1)
    first = v0.gather(1, fidx.clamp(max=47).long().unsqueeze(1)).squeeze(1)
    nobs = tsum(obs.float())
    norm = torch.tensor(NORM, device=dev, dtype=torch.float32)
    L = torch.where(has, last, norm)                       # forward-filled + imputed
    mx48 = torch.where(has, torch.where(obs, v0, -1e9).amax(1), L)
    mn48 = torch.where(has, torch.where(obs, v0, 1e9).amin(1), L)

    # Vital-sign dynamics.
    vv = v0[:, :, :VIT]
    ov = obs[:, :, :VIT]
    Lv = L[:, :VIT]
    c6, m6, _, _ = wstat(vv, ov, tp, 42, 48)
    cp, mp, _, _ = wstat(vv, ov, tp, 24, 42)
    c24, m24, x24, n24 = wstat(vv, ov, tp, 24, 48)
    a6 = torch.where(c6 > 0, m6, Lv)
    hi24 = torch.where(c24 > 0, x24, Lv)
    lo24 = torch.where(c24 > 0, n24, Lv)
    trend = torch.where((c6 > 0) & (cp > 0), m6 - mp, 0.0)

    # Persistence of abnormal vitals as a ratio of observed readings over 24 h.
    # Ratios are insensitive to how often vitals are charted.
    m24m = ov & (tp >= 24)
    sel = [0, 4, 6, 2, 1]
    conds = torch.stack([vv[:, :, 0] > 100.0, vv[:, :, 4] < 65.0, vv[:, :, 6] > 24.0,
                         vv[:, :, 2] > 38.3, vv[:, :, 1] < 92.0], 2) & m24m[:, :, sel]
    cnt = tsum(m24m.float()).clamp(min=1.0)
    frac = tsum(conds.float()) / cnt[:, sel]

    # Labs: forward-filled level and change across the window.
    Ll = L[:, 7:34]
    dl = torch.where(nobs[:, 7:34] >= 2, (last - first)[:, 7:34], 0.0)

    # Clinical composites computed on imputed values, so missing reads as normal.
    HR, O2, Tm, SBP, MAP, DBP, RR = [L[:, i] for i in range(7)]
    Fi = L[:, 10].clamp(0.21, 1.0)
    Pc = L[:, 12]
    BUN = L[:, 15]
    Cr = L[:, 19]
    Lac = L[:, 22]
    Bil = L[:, 26]
    WBC = L[:, 31]
    Plt = L[:, 33]
    si = HR / SBP.clamp(min=40.0)
    pp = SBP - DBP
    bcr = BUN / Cr.clamp(min=0.2)
    sf = O2 / Fi
    sirs = ((HR > 90).float() + ((Tm > 38) | (Tm < 36)).float()
            + ((RR > 20) | (Pc < 32)).float() + ((WBC > 12) | (WBC < 4)).float())
    sirs24 = ((hi24[:, 0] > 90).float() + ((hi24[:, 2] > 38) | (lo24[:, 2] < 36)).float()
              + (hi24[:, 6] > 20).float() + ((mx48[:, 31] > 12) | (mn48[:, 31] < 4)).float())
    qs = (RR >= 22).float() + (SBP <= 100).float()
    qs24 = (hi24[:, 6] >= 22).float() + (lo24[:, 3] <= 100).float()
    sofa = ((lo24[:, 4] < 70).float() + (lo24[:, 4] < 60).float()
            + (Plt < 150).float() + (Plt < 100).float()
            + (Bil > 1.2).float() + (Bil > 2.0).float()
            + (Cr > 1.2).float() + (Cr > 2.0).float()
            + (sf < 315).float() + (sf < 235).float()
            + (Lac > 2).float() + (Lac > 4).float())
    td = (Tm - 37.0).abs()
    derived = torch.stack([si, pp, bcr, sf, sirs, sirs24, qs, qs24, sofa, td], 1)

    # ICU length of stay, reconstructed from the last ICULOS seen plus elapsed hours.
    icl = lidx[:, 39]
    anyrow = obs.any(2)
    frow = torch.where(anyrow, tp.view(1, 48), 99.0).amin(1)
    icu_fb = torch.where(frow < 48, 48.0 - frow, 1.0)
    icu = torch.where(icl >= 0, last[:, 39] + (47.0 - icl), icu_fb).clamp(0.0, 2000.0)
    age = L[:, 34].clamp(14.0, 100.0)
    gen = L[:, 35].clamp(0.0, 1.0)
    static = torch.stack([icu, age, gen], 1)

    f = torch.cat([Lv, a6, hi24, lo24, trend, Ll, dl, mx48[:, XMAX], mn48[:, XMIN],
                   derived, frac, static], 1)
    return torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e7, 1e7)


def phi(f, kn):
    # Piecewise-linear hat basis. Each feature is clamped to its knot range, so
    # out-of-range values from a new site saturate instead of extrapolating.
    # The hats of one feature sum to 1.
    B = f.shape[0]
    v = torch.minimum(torch.maximum(f, kn[:, 0]), kn[:, -1]).unsqueeze(-1)
    kp = torch.cat([kn[:, :1] - 1.0, kn[:, :-1]], 1)
    kx = torch.cat([kn[:, 1:], kn[:, -1:] + 1.0], 1)
    up = (v - kp) / (kn - kp)
    dn = (kx - v) / (kx - kn)
    h = torch.minimum(up, dn).clamp(0.0, 1.0).reshape(B, -1)
    return torch.cat([torch.ones(B, 1, device=f.device, dtype=f.dtype), h], 1)


def sparsify(w, g):
    # Simulated change in measurement practice, used only for training
    # augmentation. Each window gets a random overall keep rate with jitter per
    # channel. Whole lab channels are sometimes removed, and vitals are sometimes
    # charted only every 2-3 hours. Static columns are almost always kept.
    C = w.shape[0]
    dev = w.device
    chan = torch.arange(40, device=dev).view(1, 1, 40)
    base = 0.25 + 0.65 * torch.rand(C, 1, 1, generator=g, device=dev)
    jitter_factor = 0.6 + 0.8 * torch.rand(C, 1, 40, generator=g, device=dev)
    keep = (base * jitter_factor).clamp(0.05, 1.0)
    keep = torch.where(chan >= 34, 0.95, keep)
    dropc = (torch.rand(C, 1, 40, generator=g, device=dev) < 0.15) & (chan >= 7) & (chan < 34)
    keep = torch.where(dropc, 0.0, keep)
    stride = torch.randint(1, 4, (C, 1), generator=g, device=dev)
    stride = torch.where(torch.rand(C, 1, generator=g, device=dev) < 0.5, 1, stride)
    phase = (torch.rand(C, 1, generator=g, device=dev) * stride).floor().long()
    hrs = torch.arange(48, device=dev).view(1, 48)
    rowk = ((hrs + phase) % stride) == 0
    vit = chan < 8
    u = torch.rand(C, 48, 40, generator=g, device=dev) < keep
    u = u & (rowk.unsqueeze(-1) | ~vit)
    return torch.where(u, w, float('nan'))


def fit(x, y):
    with torch.no_grad():
        dev = x.device
        N = x.shape[0]
        g = torch.Generator(device=dev)
        g.manual_seed(8021)
        age = y[:, 2].round().long()
        # Target: the expected utility gain of alerting, plus a little of the
        # sepsis label to sharpen the separation of septic states.
        tgt = (y[:, 1] + 0.15 * y[:, 0]).float()
        k47 = torch.arange(48, device=dev) - 47
        nan = float('nan')

        # Stage 1: compute features for natural and sparsified windows, in chunks.
        # The row age guarantees a window never crosses into another stay.
        CH = 4096
        Fm = None
        for s in range(0, N, CH):
            e = min(s + CH, N)
            idx = torch.arange(s, e, device=dev)
            ind = idx.view(-1, 1) + k47.view(1, -1)
            ok = age[idx].view(-1, 1) >= (-k47).view(1, -1)
            w = x[ind.clamp(min=0)]
            w = torch.where(ok.unsqueeze(-1), w, nan)
            f1 = feats(w)
            f2 = feats(sparsify(w, g))
            if Fm is None:
                Fm = torch.empty(2 * N, f1.shape[1], device=dev)
            Fm[s:e] = f1
            Fm[N + s:N + e] = f2
        F = Fm.shape[1]
        M2 = 2 * N
        t2 = torch.cat([tgt, tgt])

        # Stage 2: knots and bin edges, blending quantiles with an even grid.
        S = min(M2, 262144)
        selr = torch.randperm(M2, generator=g, device=dev)[:S]
        srt = Fm[selr].sort(0).values

        def qrow(p):
            return srt[int(round(p * (S - 1)))]

        lo = qrow(0.002)
        hi = qrow(0.998)
        pk = [0.002, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.998]
        kn = torch.stack([0.5 * qrow(p) + 0.5 * (lo + (hi - lo) * (j / (KN - 1)))
                          for j, p in enumerate(pk)], 1)
        scale = (hi - lo) + 0.01 * (lo.abs() + 1.0)
        for j in range(1, KN):
            kn[:, j] = torch.maximum(kn[:, j], kn[:, j - 1] + 1e-3 * scale)
        edges = torch.stack([0.6 * qrow(j / NB) + 0.4 * (lo + (hi - lo) * (j / NB))
                             for j in range(1, NB)], 1)

        # Stage 3: closed-form penalised least squares for the additive spline model.
        D = 1 + F * KN
        G = torch.zeros(D, D, dtype=torch.float64, device=dev)
        bvec = torch.zeros(D, dtype=torch.float64, device=dev)
        RCH = 16384
        for s in range(0, M2, RCH):
            e = min(s + RCH, M2)
            P = phi(Fm[s:e], kn)
            G += (P.t() @ P).double()
            bvec += (P.t() @ t2[s:e]).double()
        dm = torch.zeros(KN - 1, KN, dtype=torch.float64, device=dev)
        ar = torch.arange(KN - 1, device=dev)
        dm[ar, ar] = -1.0
        dm[ar, ar + 1] = 1.0
        lam_r = 5e-5 * M2
        lam_d = 1e-3 * M2
        blk = lam_d * (dm.t() @ dm) + lam_r * torch.eye(KN, dtype=torch.float64, device=dev)
        pen = torch.zeros(D, D, dtype=torch.float64, device=dev)
        pen[1:, 1:] = torch.kron(torch.eye(F, dtype=torch.float64, device=dev), blk)
        pen[0, 0] = 1e-6 * M2
        wridge = torch.linalg.solve(G + pen, bvec)
        del G

        # Stage 4: residuals of the additive model and binned features for the forest.
        Bm = torch.empty(M2, F, dtype=torch.uint8, device=dev)
        r = torch.empty(M2, dtype=torch.float64, device=dev)
        for s in range(0, M2, RCH):
            e = min(s + RCH, M2)
            fc = Fm[s:e]
            Bm[s:e] = (fc.unsqueeze(-1) > edges.unsqueeze(0)).sum(-1).to(torch.uint8)
            r[s:e] = t2[s:e].double() - phi(fc, kn).double() @ wridge
        del Fm, srt

        # Stage 5: bagged histogram regression trees, grown level by level on the GPU.
        # At each node and feature, per-bin sums and counts give the exact
        # shrunken variance-reduction gain for every threshold.
        nint = 2 ** DEPTH - 1
        featT = torch.zeros(TREES, nint, dtype=torch.long, device=dev)
        thrT = torch.full((TREES, nint), NB, dtype=torch.long, device=dev)
        leafT = torch.zeros(TREES, nint + 1, dtype=torch.float64, device=dev)
        far = torch.arange(F, device=dev)
        mtry = max(1, int(0.35 * F))
        lam = 30.0
        minleaf = 250.0
        RC = 65536
        for t in range(TREES):
            rows = (torch.rand(M2, generator=g, device=dev) < 0.3).nonzero().squeeze(1)
            Bs = Bm[rows]
            rs = r[rows]
            M = rows.shape[0]
            node = torch.zeros(M, dtype=torch.long, device=dev)
            for d in range(DEPTH):
                nodes = 2 ** d
                off = nodes - 1
                H = torch.zeros(nodes * F * NB, 2, dtype=torch.float64, device=dev)
                for s in range(0, M, RC):
                    e = min(s + RC, M)
                    ix = ((node[s:e] - off).view(-1, 1) * F + far.view(1, -1)) * NB + Bs[s:e].long()
                    rv = rs[s:e]
                    vals = torch.stack([rv, torch.ones_like(rv)], 1).unsqueeze(1).expand(-1, F, -1).reshape(-1, 2)
                    H.index_add_(0, ix.reshape(-1), vals)
                H = H.view(nodes, F, NB, 2)
                cs = H[..., 0].cumsum(2)
                cw = H[..., 1].cumsum(2)
                sl = cs[:, :, :NB - 1]
                wl = cw[:, :, :NB - 1]
                st = cs[:, :, NB - 1:]
                wt = cw[:, :, NB - 1:]
                sr = st - sl
                wrr = wt - wl
                gain = sl * sl / (wl + lam) + sr * sr / (wrr + lam) - st * st / (wt + lam)
                valid = (wl >= minleaf) & (wrr >= minleaf)
                rk = torch.rand(nodes, F, generator=g, device=dev, dtype=torch.float64)
                kth = rk.kthvalue(mtry, 1, keepdim=True).values
                valid = valid & (rk <= kth).unsqueeze(-1)
                gain = torch.where(valid, gain, -math.inf)
                bvv, bi = gain.reshape(nodes, -1).max(1)
                okn = bvv > 1e-12
                bf = torch.where(okn, bi // (NB - 1), 0)
                bb = torch.where(okn, bi % (NB - 1), NB)     # NB means every row goes left
                featT[t, off:off + nodes] = bf
                thrT[t, off:off + nodes] = bb
                fr = bf[node - off]
                th = bb[node - off]
                bvals = Bs.gather(1, fr.view(-1, 1)).squeeze(1).long()
                node = 2 * node + 1 + (bvals > th).long()
            lf = node - nint
            ls = torch.zeros(nint + 1, dtype=torch.float64, device=dev).index_add_(0, lf, rs)
            lw = torch.zeros(nint + 1, dtype=torch.float64, device=dev).index_add_(0, lf, torch.ones_like(rs))
            leafT[t] = ls / (lw + lam)                       # shrunken leaf means
        return {'kn': kn, 'w': wridge, 'edges': edges, 'feat': featT,
                'thr': thrT, 'leaf': leafT, 'depth': DEPTH}


def predict(q, state):
    # Deterministic and independent per window. The score is the additive
    # spline estimate of expected alert utility plus the forest average.
    with torch.no_grad():
        f = feats(q)
        lin = phi(f, state['kn']).double() @ state['w']
        b = (f.unsqueeze(-1) > state['edges'].unsqueeze(0)).sum(-1)
        featT = state['feat']
        thrT = state['thr']
        leafT = state['leaf']
        T = featT.shape[0]
        B = f.shape[0]
        ar = torch.arange(T, device=f.device).view(1, T)
        node = torch.zeros(B, T, dtype=torch.long, device=f.device)
        for d in range(state['depth']):
            fi = featT[ar, node]
            th = thrT[ar, node]
            bv = b.gather(1, fi)
            node = 2 * node + 1 + (bv > th).long()
        nint = featT.shape[1]
        rf = leafT[ar, node - nint].sum(1) / T
        out = (lin + rf).float()
        return torch.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)
