"""Fused-geometry probit GP: excursion accounts + cross-fitted evidence atlas.

Main idea.
Two earlier representations of an ICU stay rank deaths differently. Among the
top 554 stays, 58 true positives were found only by the first, 227 by both
and 44 only by the second. This program does not average two separately
trained models. It places one Gaussian-process prior on the latent risk:

    f = prior + sqrt(lam) * f_A + sqrt(1 - lam) * f_B,
    K = lam * K_A + (1 - lam) * c * K_B.

A single probit likelihood couples the two parts. Expectation propagation
fits both jointly, so each geometry explains what the other cannot (this is
backfitting in function space), and evidence the two geometries share is
not double counted.

Geometry A: excursion accounting. Each charted channel is mapped to a
bounded severity track. The track is split into four nonnegative accounts:
floor, cleared, acquired and transient. The split comes from where each
excursion touches the observation window. Voronoi time weights mean that
dense charting does not inflate an excursion. Organ-system projections,
sedation and unit context, care-process clocks and urine flow are added.
An EP pre-fit on K_A alone rescales each feature group by the ratio of its
posterior to prior second moment (automatic relevance).

Geometry B: cross-fitted evidence atlas. About 550 scalar summaries are each
converted into a shrunken log-likelihood-ratio curve on quantile bins. A
dedicated bin holds "never measured". The curves are cross-fitted on
content-hashed folds, so training rows only see out-of-fold evidence. Each
column is then weighted by its out-of-fold replication slope. The kernel is
hierarchical: a naive-Bayes total, per-signal and per-feature parts, and an
RBF interaction term.

Kernel weighting by leave-one-out AP. K_B is rescaled to K_A's mean prior
variance. For each lam in a small grid, EP is warm-started from the K_A
sites. At its sites, the exact EP cavity of every training stay gives a
leave-one-out predictive probability. The lam with the best leave-one-out
average precision is kept, with a tiny pull toward 0.65. Selecting on AP
matches the model-selection criterion, and only labels inside fit are used.

Score. Predictions are Phi(mu / sqrt(1 + var)), a calibrated probability
whose scale is comparable across fits. Each query is scored on its own
against the frozen state.
"""

import math
import torch


# ---------------------------------------------------------------- geometry A

def _first_and_last(x, mask):
    t = torch.arange(x.shape[1], device=x.device)
    i = torch.where(mask, t, x.shape[1]).amin(1, keepdim=True).clamp_max(x.shape[1]-1)
    j = torch.where(mask, t, 0).amax(1, keepdim=True)
    return x.gather(1, i)[:, 0], x.gather(1, j)[:, 0]


def _nearest(x, mask, default):
    t = torch.arange(x.shape[1], device=x.device)
    i = torch.where(mask, t, -100).cummax(1).values
    j = torch.where(mask, t, 200).flip(1).cummin(1).values.flip(1)
    k = torch.where(t-i <= j-t, i, j)
    return torch.where((k-t).abs() <= 8, x.gather(1, k.clamp(0, x.shape[1]-1)), default)


def _normalize(x, d=1):
    return x / x.sum(d, keepdim=True).clamp_min(1.e-7)


def _clocks(mask):
    # Softened Voronoi quadrature on recorded hours.
    t = torch.arange(mask.shape[1], device=mask.device)
    prev = torch.where(mask, t, -1).cummax(1).values
    nxt = torch.where(mask, t, len(t)).flip(1).cummin(1).values.flip(1)
    gaps = torch.cat((nxt[:, :1]+1, nxt[:, 1:] - prev[:, :-1], len(t)-prev[:, -1:]), 1)
    g = gaps.float().clamp(1, 12).sqrt()
    w = mask * (g[:, :-1]+g[:, 1:])
    u = torch.exp(-t.float()/8.0)
    return _normalize(w), _normalize(w*u), _normalize(w*u.flip(0))


def _account(a, mask, w, recent):
    # Floor / cleared / acquired / transient decomposition of a severity track.
    track = a.masked_fill(~mask, 1.)
    left = track.cummin(1).values*mask
    right = track.flip(1).cummin(1).values.flip(1)*mask
    floor = torch.minimum(left, right)
    clearing = left - floor
    acquired = right - floor
    transient = a - torch.maximum(left, right)

    def area(z):
        return (z*w).sum(1)
    start, end = _first_and_last(a, mask)
    return torch.stack((area(floor), area(clearing), area(acquired), area(transient),
                        start, end, area(a), (recent*a).sum(1), a.amax(1),
                        (recent*acquired).sum(1), end-start), 1)


_CHANNELS = (
    (0,  2, 4000,  90,  80, 0, 1, .010),
    (1,  0, 40000, 40,  90, 0, 1, .008),
    (2,  0, 40000, 42, 100, 0, 1, .016),
    (4, .3, 7,    3.4, .7,  1, 0, .042),
    (5, .1, 400,  15,  16,  0, 1, .122),
    (6,  0, 100,  .8, 1.8,  0, 1, .038),
    (7,  5, 800, 150,  55,  1, 0, .004),
    (8, .05, 40,    1,   1,  0, 1, .042),
    (9, 10, 180,  62,  13,  1, 0, .020),
    (10, .19, 1.1, .35, .20,  0, 1, .042),
    (11, 3, 15,   15,   4,  1, 0, .375),
    (13, 5, 1600, 130,  70, 1.5, 1, .015),
    (14, 3, 70,   24,   5, 1, .55, .045),
    (15, 5, 75,   34,   7, 1, .6, .015),
    (16, 5, 275,  81,  22, .9, 1, .059),
    (19, 1, 12,  4.1, .75, .8, 1, .018),
    (20, .1, 48,  1.5, 1.8,  0, 1, .070),
    (21, 10, 240,  80,  15, 1, .25, .038),
    (23, .1, 14,  2.0, .55, .6, 1, .009),
    (27, 95, 190, 139,   6, .8, 1, .027),
    (28, 5, 200,  40,  12, 1, .8, .022),
    (29, 10, 800, 100,  35, 1, .15, .020),
    (30, 1, 2500, 180,  85, 1, .2, .040),
    (31, 1, 90,   18, 6.5, .7, 1, .046),
    (32, 30, 100,  97,   5,  1, 0, .012),
    (33, 20, 300, 120,  22, 1, .2, .042),
    (34, 24, 45, 36.9, 1.1, 1, .72, .054),
    (35, 0, 700, .15, 1.2,  0, 1, .005),
    (36, 0, 100, .05, .35,  0, 1, .009),
    (38, .1, 220,  10,   8, 1.8, 1, .034),
    (40, 6.4, 8, 7.40, .095, 1, .6, .043),
    (41, 10, 800, 320, 115,  1, 0, .037),
    (42, .1, 4,   .68, .25,  0, 1, .018),
    (43, 0, 2000, 85,  48,  1, 0, .080),
    (44, 1, 230,  16,   9,  0, 1, .024),
)


def _basis(x, reference=None):
    blocks, params = [], []

    def add(role, z, budget, floor=.15, shares=None):
        if isinstance(z, (tuple, list)):
            z = torch.stack(z, 1)
        z = z.float()
        if z.ndim == 1:
            z = z[:, None]
        if reference is None:
            v, center = torch.var_mean(z, 0, unbiased=False)
            widths = torch.as_tensor(floor, device=x.device)
            sd = (v+widths.square()).sqrt().clamp_min(1.e-4)
            if shares is None:
                amp = math.sqrt(budget/z.shape[1])
            else:
                amp = (budget*_normalize(z.new_tensor(shares), 0)).sqrt()
            scale = amp/sd
            limit = 4.5*amp
            record = (center, scale, limit, role, z.shape[1])
        else:
            record = reference[len(blocks)]
            center, scale, limit, _, _ = record
        params.append(record)
        blocks.append(((z-center)*scale).clamp(-limit, limit))

    t = torch.arange(48, device=x.device)
    count = x[:, :, :, 0].nan_to_num(0.)
    obs = count > 0
    value = x[:, :, :, 1].nan_to_num(0.)

    def valid_read(i, lo, hi):
        return obs[:, i] & (value[:, i] >= lo) & (value[:, i] <= hi)

    def static(i, lo, hi, default):
        m = valid_read(i, lo, hi)
        z = _first_and_last(value[:, i], m)[0]
        return torch.where(m.any(1), z, default)

    age = static(3, 14, 110, 65.)
    sex = static(12, 0, 1, .5)
    height = static(17, 100, 228, 0.)
    height = torch.where(height > 0, height, 161.+13*sex)
    wt = static(39, 20, 350, 0.)
    wt = torch.where(wt > 0, wt, 26*(height/100).square())
    bmi = wt/(height/100).square()
    kind = static(18, 1, 4, 0.)
    units = (kind[:, None] == torch.arange(1, 5, device=x.device)).float()
    add(0, (age, (age-55).clamp(0, 32), (age-65).clamp(0, 20), (age-75).clamp(0, 15)),
        .175, 4., (7, 1, 1, 1))
    add(0, sex, .011, .15)
    add(0, units, .107, .17)
    add(0, (wt, height, bmi, (26-bmi).clamp(0, 15), (bmi-35).clamp(0, 20)),
        .040, [9., 6., 3., 2., 3.], [3, 1, 2, 4, 1])
    add(0, valid_read(39, 20, 350).any(1), .012, .15)

    vent = obs[:, 22] & (value[:, 22] > .1)
    v_any = vent.any(1).float()
    v_early = vent[:, :24].any(1).float()
    v_late = vent[:, 24:].any(1).float()
    v_tail = vent[:, 36:].any(1).float()
    add(0, (v_any, v_early, v_late, v_tail, v_late-v_early, vent.float().sum(1).log1p()),
        .057, .17, [2, 1, 3, 2, 2, 1])
    fi = torch.where(value[:, 10] > 1.1, value[:, 10]*.01, value[:, 10])
    fi_obs = obs[:, 10] & (fi >= .19) & (fi <= 1.1)
    fio = _nearest(fi, fi_obs, .21+.18*vent.float())

    def read(i, lo, hi):
        if i == 10:
            return fi, fi_obs, fi, fi
        if i == 34:
            def deg(a):
                return torch.where(a > 76, (a-32)/1.8, a)
            q = deg(value[:, i])
            m = obs[:, i] & (q >= lo) & (q <= hi)
            return q, m, deg(x[:, i, :, 2]), deg(x[:, i, :, 3])
        if i in (9, 21, 33):
            j = {9: 24, 21: 25, 33: 26}[i]
            m = valid_read(i, lo, hi)
            b = valid_read(j, lo, hi)
            z = torch.where(m[:, :, None], x[:, i, :, 1:4], x[:, j, :, 1:4]).nan_to_num(0.)
            return z[:, :, 0], m | b, z[:, :, 1], z[:, :, 2]
        return value[:, i], valid_read(i, lo, hi), x[:, i, :, 2], x[:, i, :, 3]

    systolic, sm, _, _ = read(33, 20, 300)
    creat_m = valid_read(8, .1, 35)
    creat = _nearest(value[:, 8], creat_m, 1.)
    ur_m = valid_read(37, 0, 3500)
    urine = (value[:, 37]*count[:, 37]*ur_m).clamp(0, 2500)
    u6 = urine.reshape(len(x), 8, 6).sum(2)/6.
    u6_m = ur_m.reshape(len(x), 8, 6).any(2)
    u6_m = u6_m | (ur_m.sum(1, keepdim=True) >= 12)
    derived = {
        41: (value[:, 29]/fio.clamp_min(.19), valid_read(29, 10, 800)),
        42: (value[:, 16]/systolic.clamp_min(20.), valid_read(16, 5, 275) & sm),
        43: (u6, u6_m),
        44: (value[:, 5]/creat.clamp(.45, 12), valid_read(5, 1, 350) & creat_m)
    }

    atlas = {}
    for i, lo, hi, center, unit, below, above, budget in _CHANNELS:
        if i in derived:
            z, m = derived[i]
            low, high = z, z
        else:
            z, m, low, high = read(i, lo, hi)
        w, early, late = _clocks(m)
        has = m.any(1)

        def signed(a):
            return ((a-center)/unit).asinh().clamp(-2.8, 2.8).masked_fill(~m, 0.)
        raw = signed(z)
        low = signed(torch.where((low >= lo) & (low <= hi), low, z)).masked_fill(~m, 3.).amin(1)*has
        high = signed(torch.where((high >= lo) & (high <= hi), high, z)).masked_fill(~m, -3.).amax(1)*has
        first, last = _first_and_last(raw, m)
        mid = (raw*w).sum(1)
        old = (raw*early).sum(1)
        new = (raw*late).sum(1)
        dispersion = (((raw-mid[:, None]).square()*w).sum(1)+.001).sqrt()
        if i == 11:
            shares = [1, 9, 6, 2, 6, 1, 7, 2, 1, 1]
        else:
            shares = [2, 4, 6, 3, 3, 1, 5, 3, 1, 1]
        add(1, (first, last, mid, low, high, old, new, new-old, dispersion, high-low),
            budget*.42, .31, shares)
        r = (z-center)/unit
        if below == 0:
            h = above*r
        elif above == 0:
            h = -below*r
        else:
            h = torch.maximum(-below*r, above*r)
        a = ((h+.3)/1.95).clamp(0, 1)*m
        b = ((h-1.1)/2.35).clamp(0, 1)*m
        soft = .56*a+.44*b
        track = _account(soft, m, w, late)
        tail = _account(b, m, w, late)
        weights = [4, 1, 5, 1, 1, 5, 5, 7, 3, 4, 1]
        if i == 11:
            weights = [6, 1, 6, 1, 1, 10, 5, 8, 1, 3, 2]
        add(1, track, budget*.45, .11, weights)
        add(1, tail, budget*.13, .15, weights)
        atlas[i] = track

    sets = (
        ((5, 1.), (8, .33), (43, 1.), (44, .32)),
        ((6, .85), (4, 1.), (2, .5), (0, .3), (1, .18)),
        ((10, .7), (41, .8), (31, .9), (32, .4), (28, .38)),
        ((14, .85), (40, .78), (20, 1.25)),
        ((21, .6), (33, .6), (16, .8), (42, .5), (9, .25)),
        ((34, 1.), (38, .7), (30, .8)),
        ((13, .55), (19, .52), (27, .88), (15, .4)),
        ((11, 1.),)
    )
    organ = []
    for members in sets:
        pattern = sum(atlas[i]*w for i, w in members) / sum(w for _, w in members)
        organ.append(pattern)
        add(3, pattern, .020, .10, [2, 1, 3, 1, 1, 2, 3, 4, 2, 2, 1])
    body = sum(organ[:7])/7.
    add(3, body, .220, .045, [2, 1, 4, 1, 1, 2, 5, 7, 4, 3, 1])
    spread = torch.stack(organ, 2)
    add(3, spread.amax(2), .027, .12)
    add(3, (spread.square().mean(2)+.001).sqrt(), .032, .07)

    neuro = atlas[11]
    awake = 1-neuro[:, 7]
    surgery = units[:, 1]
    add(3, (neuro[:, 7]*(1-surgery), neuro[:, 0]*(1-surgery),
            neuro[:, 5]*(1-v_late), neuro[:, 7]*v_late, awake*v_late,
            neuro[:, 5]*surgery, neuro[:, 2]*(1-surgery)), .060, .14, [4, 3, 2, 1, 1, 2, 2])

    core = [i for i in range(41) if i not in (3, 12, 17, 18)]
    m = obs[:, core]
    n = count[:, core].clamp(0, 30)
    day1 = n[:, :, :24].sum(2).log1p()
    day2 = n[:, :, 24:].sum(2).log1p()
    total = n.sum(2).log1p()
    recency = (torch.where(m, t, -1).amax(2)+1).float()/48.
    add(2, total, .073, .48)
    add(2, day2, .043, .40)
    add(2, day2-day1, .038, .43)
    add(2, recency, .029, .24)
    add(2, (total > 0), .024, .22)
    add(2, n[:, :, 36:].sum(2).log1p(), .018, .49)
    add(2, (n[:, :, 36:].sum(2) > 0).float()-(n[:, :, :12].sum(2) > 0).float(), .017, .33)
    for sel, mass in ((core, .041), ([16, 11, 34, 37, 21, 25], .029),
                      ([29, 28, 40, 10, 20, 22, 32], .035), ([8, 5, 38, 30, 14, 15, 13, 27], .027)):
        series = count[:, sel].sum(1)
        latest = torch.where(series > 0, t, -1).amax(1)
        c6 = series.reshape(len(x), 8, 6).sum(2).log1p()
        add(2, c6, mass*.35, .5)
        add(2, (series.sum(1).log1p(), (48-latest).float().log1p(),
                c6[:, -1]-c6[:, :6].mean(1), c6[:, 4:].mean(1)-c6[:, :4].mean(1),
                series[:, 36:].sum(1).log1p(), (series > 0).sum(1).float()),
            mass*.65, .37, [2, 3, 2, 2, 2, 1])

    recorded = ur_m.any(1)
    u24 = urine[:, 24:].sum(1)
    u48 = urine.sum(1)
    perkg = u24/wt/24.
    add(1, ((u24/800.).asinh()*recorded, (u48/1400.).asinh()*recorded,
            (1.-perkg).clamp(0, 1)*recorded,
            ((u48-u24)/800.).asinh()-(u24/800.).asinh(),
            (u6[:, -1]/65.).asinh(), (u6[:, 4:].amax(1)/75.).asinh()),
        .051, .24, [3, 3, 4, 2, 1, 1])
    return torch.cat(blocks, 1), params


def _kernel(q, train, base):
    def parts(z):
        c = z[:, :base].square().sum(1)
        s = z[:, base:].square().sum(1)
        return c, s, c+s
    c, s, d = parts(q)
    ct, st, dt = parts(train)
    context = q[:, :base] @ train[:, :base].T
    signal = q[:, base:] @ train[:, base:].T
    total = signal+context
    pair = (total/(.8+d)[:, None])*(total/(.8+dt)[None, :])
    interaction = (context/(.30+c)[:, None].sqrt()/(.30+ct)[None, :].sqrt())*(
                   signal/(.65+s)[:, None].sqrt()/(.65+st)[None, :].sqrt())
    kernel = .45+total+.34*pair+.23*interaction
    diag = .45+d+.34*(d/(.8+d)).square()+.23*c*s/(.30+c)/(.65+s)
    return kernel, diag


def _gains(z, params, W, alpha):
    whitening = W.float()@z
    means = z.T@alpha.float()
    k = 0
    factors = []
    for _, _, _, role, width in params:
        h = z[:, k:k+width]
        a = whitening[:, k:k+width]
        b = means[k:k+width]
        moment = h.T@h
        change = ((moment@b)@b-(moment*(a.T@a)).sum())/moment.trace().clamp_min(1.e-5)
        rate = .40 if role == 2 else .54
        gain = 1.+rate*change.clamp(-.90, 2.8)
        factors.append(gain.sqrt().expand(width))
        k += width
    return torch.cat(factors)


# ---------------------------------------------------------------- geometry B

NB = 20
KF = 5
PSEUDO = 12.0
NSUM = 12
CB = 0.25
SHARES = (2.0, 1.0, 0.6, 0.8)

LIM = ((1, 5000), (1, 20000), (1, 20000), (15, 110), (0.5, 7), (1, 300), (0.05, 80),
       (20, 800), (0.1, 30), (5, 250),
       (0.15, 1.0), (3, 15), (0, 1), (10, 2000), (1, 60), (5, 70), (5, 300), (100, 230),
       (1, 4), (1, 15),
       (0.1, 40), (10, 300), (0.5, 1.5), (0.2, 10), (5, 250), (10, 300), (20, 300),
       (90, 200), (5, 150), (10, 700),
       (1, 2000), (1, 100), (20, 100), (20, 300), (25, 45), (0, 500), (0, 100), (0, 5000),
       (0.05, 300), (20, 300), (6.5, 8.0))

TV = (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 19, 20, 21, 22, 23,
      24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40)
GI = TV.index(11)


def _summaries(m, mn, mx, ls, obs, cnt):
    T = m.shape[-1]
    t = torch.arange(T, device=m.device)
    nan = float('nan')
    inf = float('inf')
    n = obs.sum(-1)
    has = n > 0
    two = n > 1
    n1 = n.clamp_min(1).float()
    i0 = torch.where(obs, t, T).amin(-1).clamp_max(T - 1)
    i1 = torch.where(obs, t, -1).amax(-1)
    first = m.gather(-1, i0[..., None])[..., 0]
    last = ls.gather(-1, i1.clamp_min(0)[..., None])[..., 0]
    mean = torch.where(obs, m, 0.).sum(-1) / n1
    low = torch.where(obs, mn, inf).amin(-1)
    high = torch.where(obs, mx, -inf).amax(-1)
    late = obs & (t >= T // 2)
    hl = late.any(-1)
    low2 = torch.where(late, mn, inf).amin(-1)
    high2 = torch.where(late, mx, -inf).amax(-1)
    rec = obs & (t >= (3 * T) // 4)
    nr = rec.sum(-1)
    recent = torch.where(rec, m, 0.).sum(-1) / nr.clamp_min(1).float()
    spread = (torch.where(obs, (m - mean[..., None]).square(), 0.).sum(-1) / n1).sqrt()
    since = (T - 1 - i1).float()
    out = [first, last, low, high, mean, recent, low2, high2, last - first, spread,
           cnt.sum(-1).log1p(), since]
    conds = [has, has, has, has, has, nr > 0, hl, hl, two, two, None, has]
    return torch.stack([a if c is None else torch.where(c, a, nan)
                        for a, c in zip(out, conds)], -1)


def _features(x):
    dev = x.device
    nan = float('nan')
    N = x.shape[0]
    T = x.shape[2]
    t = torch.arange(T, device=dev)
    cnt = x[..., 0].float().nan_to_num(0.).clamp_min(0.)
    v = x[..., 1:5].float().clone()
    a = v[:, 10]
    v[:, 10] = torch.where(a > 1.0, a * 0.01, a)
    a = v[:, 34]
    v[:, 34] = torch.where(a > 50.0, (a - 32.0) / 1.8, a)
    a = v[:, 40]
    v[:, 40] = torch.where(a > 100.0, a * 0.01, a)
    lo = torch.tensor([r[0] for r in LIM], device=dev, dtype=torch.float32).view(1, 41, 1, 1)
    hi = torch.tensor([r[1] for r in LIM], device=dev, dtype=torch.float32).view(1, 41, 1, 1)
    v = torch.where((v >= lo) & (v <= hi), v, nan)
    m = v[..., 0]
    obs = (cnt > 0) & ~torch.isnan(m)
    mn = torch.where(torch.isnan(v[..., 1]), m, v[..., 1])
    mx = torch.where(torch.isnan(v[..., 2]), m, v[..., 2])
    ls = torch.where(torch.isnan(v[..., 3]), m, v[..., 3])
    cnt = cnt * obs
    del v

    def merge(i, j):
        oi = obs[:, i]

        def pick(z):
            return torch.where(oi, z[:, i], z[:, j])
        return [pick(m), pick(mn), pick(mx), pick(ls), oi | obs[:, j], cnt[:, i] + cnt[:, j]]

    def derived(val, o, c):
        val = torch.where(o, val, nan)
        return [val, val, val, val, o, c]

    sb = merge(33, 26)
    db = merge(9, 24)
    mp = merge(21, 25)
    fidx = torch.where(obs[:, 10], t, -1).cummax(-1).values
    fi = m[:, 10].gather(-1, fidx.clamp_min(0))
    fi = torch.where(fidx >= 0, fi, 0.21).nan_to_num(0.21).clamp(0.21, 1.0)
    pfr = [m[:, 29] / fi, mn[:, 29] / fi, mx[:, 29] / fi, ls[:, 29] / fi, obs[:, 29], cnt[:, 29]]
    si = derived(m[:, 16] / sb[0].clamp_min(20.), obs[:, 16] & sb[4], cnt[:, 16])
    bc = derived(m[:, 5] / m[:, 8].clamp_min(0.1), obs[:, 5] & obs[:, 8], cnt[:, 5])
    pp = derived(sb[0] - db[0], sb[4] & db[4], cnt[:, 33] + cnt[:, 26])
    ex = [sb, db, mp, pfr, si, bc, pp]
    tv = torch.tensor(TV, device=dev)
    chans = []
    for k, basech in enumerate((m, mn, mx, ls, obs, cnt)):
        chans.append(torch.cat((basech[:, tv], torch.stack([e[k] for e in ex], 1)), 1))
    summ = _summaries(*chans)

    def firstval(i):
        o = obs[:, i]
        j = torch.where(o, t, T).amin(-1).clamp_max(T - 1)
        z = m[:, i].gather(-1, j[:, None])[:, 0]
        return torch.where(o.any(-1), z, nan)

    age = firstval(3)
    sex = firstval(12)
    hgt = firstval(17)
    icu = firstval(18)
    wt = firstval(39)
    bmi = wt / (hgt * 0.01).square()
    stat = [age, sex, hgt, icu, wt, bmi]

    uo = obs[:, 37]
    u = torch.where(uo, m[:, 37] * cnt[:, 37], 0.)
    hu = uo.any(-1)
    wk = wt.nan_to_num(80.)
    s48 = u.sum(-1)
    s2 = u[:, T // 2:].sum(-1)
    s1 = u[:, :T // 2].sum(-1)
    s12 = u[:, (3 * T) // 4:].sum(-1)
    uf = [s48.log1p(), s2.log1p(), s1.log1p(), s12.log1p(), s2 / wk / 24.,
          ((s2 + 50.) / (s1 + 50.)).log()]
    uf = [torch.where(hu, z, nan) for z in uf]

    ot = obs[:, tv]
    ct = cnt[:, tv]
    anyh = ot.any(1)
    vo = obs[:, 22]
    vfirst = torch.where(vo.any(-1), torch.where(vo, t, T).amin(-1).float(), nan)
    pr = [ct.sum((1, 2)).log1p(), ot.any(-1).sum(-1).float(),
          torch.where(anyh, t, -1).amax(-1).float(), anyh.sum(-1).float(),
          ct[:, :, (3 * T) // 4:].sum((1, 2)).log1p(), vfirst]

    vent = vo.any(-1).float()
    inter = [summ[:, GI, 1] + 20. * vent, summ[:, GI, 2] + 20. * vent, age + 200. * icu]

    X = torch.cat((summ.reshape(N, -1), torch.stack(stat + uf + pr + inter, 1)), 1)
    return X.clamp(-1e8, 1e8)


def _groups(dev):
    ns = len(TV) + 7
    g = []
    for s in range(ns):
        g += [s] * NSUM
    g += [ns + k for k in range(6)]
    g += [ns + 6] * 6 + [ns + 7] * 6 + [ns + 8] * 3
    return torch.tensor(g, device=dev)


def _bins(X, edges):
    Xt = X.T.contiguous()
    idx = torch.searchsorted(edges, Xt.nan_to_num(0.))
    return torch.where(torch.isnan(Xt), NB, idx)


def _smooth(c):
    r = c[..., :NB]
    out = r.clone()
    for off, w in ((1, 0.6), (2, 0.25)):
        out[..., off:] += w * r[..., :-off]
        out[..., :-off] += w * r[..., off:]
    return torch.cat((out, c[..., NB:]), -1)


def _woe(n, p, p0):
    n = _smooth(n)
    p = _smooth(p)
    a = PSEUDO
    return ((p + a * p0) / ((n - p).clamp_min(0.) + a * (1. - p0))).log() - (p0 / (1. - p0)).log()


def _folds(x, y):
    dev = x.device
    v = x[..., 1].nan_to_num(0.).double()
    c = x[..., 0].nan_to_num(0.).double()
    a = torch.arange(v.shape[1] * v.shape[2], device=dev,
                     dtype=torch.float64).view(v.shape[1], v.shape[2])
    R = torch.frac(torch.sin(a * 12.9898 + 0.5) * 43758.5453)
    h = (v * R).sum((1, 2)) + (c * R.flip(0)).sum((1, 2))
    fold = torch.zeros(len(y), dtype=torch.long, device=dev)
    off = 0
    for cls in (1, 0):
        ids = (y == cls).nonzero()[:, 0]
        o = ids[torch.argsort(h[ids])]
        fold[o] = (torch.arange(len(o), device=dev) + off) % KF
        off += len(o)
    return fold


def _kern(S, G, Z, St, Gt, Zt, P):
    c0, c1, c2, c3, D = P
    gg = G @ Gt.T
    d2 = (G.square().sum(1)[:, None] + Gt.square().sum(1)[None, :] - 2. * gg).clamp_min(0.)
    return CB + c0 * S[:, None] * St[None, :] + c1 * gg + c2 * (Z @ Zt.T) + c3 * torch.exp(-d2 / D)


def _kern_diag(S, G, Z, P):
    c0, c1, c2, c3, D = P
    return CB + c0 * S.square() + c1 * G.square().sum(1) + c2 * Z.square().sum(1) + c3


def _evidence_fit(x, y):
    dev = x.device
    X = _features(x)
    N, F = X.shape
    yf = y.float()
    qs = torch.linspace(0., 1., NB + 1, device=dev)[1:-1]
    edges = torch.nanquantile(X, qs, dim=0).T.contiguous().nan_to_num(0.)
    idx = _bins(X, edges)
    fold = _folds(x, y)
    nbin = NB + 1
    flat = (idx + nbin * torch.arange(F, device=dev)[:, None]
            + (F * nbin) * fold[None, :]).reshape(-1)
    size = KF * F * nbin
    ncnt = torch.bincount(flat, minlength=size).float().view(KF, F, nbin)
    pcnt = torch.bincount(flat, weights=yf[None, :].expand(F, N).reshape(-1),
                          minlength=size).float().view(KF, F, nbin)
    nout = ncnt.sum(0, keepdim=True) - ncnt
    pout = pcnt.sum(0, keepdim=True) - pcnt
    nf = torch.bincount(fold, minlength=KF).float()
    pfo = torch.bincount(fold, weights=yf, minlength=KF).float()
    p0 = ((pfo.sum() - pfo) / (N - nf).clamp_min(1.)).clamp(0.01, 0.99).view(KF, 1, 1)
    tab = _woe(nout, pout, p0)
    ztr = tab.reshape(-1)[flat].view(F, N).T
    tabq = tab.mean(0).contiguous()

    yb = yf.mean()
    center = ztr.mean(0)
    zc = ztr - center
    yc = (yf - yb)[:, None]
    beta = ((zc * yc).mean(0) / (yb * (1. - yb) * zc.square().mean(0) + 1e-6)).clamp(0., 1.25)
    Z = (zc * beta).double()
    grp = _groups(dev)
    ng = int(grp.max().item()) + 1
    oh = (grp[:, None] == torch.arange(ng, device=dev)[None, :]).double()
    Mg = oh / (oh * beta.double()[:, None]).sum(0).clamp_min(1.)
    G = Z @ Mg
    S = G.sum(1)
    Gc = G - G.mean(0)
    P = (SHARES[0] / float(S.square().mean().clamp_min(1e-9)),
         SHARES[1] / float(G.square().sum(1).mean().clamp_min(1e-9)),
         SHARES[2] / float(Z.square().sum(1).mean().clamp_min(1e-9)),
         SHARES[3],
         float((2. * Gc.square().sum(1).mean()).clamp_min(1e-9)))
    return (edges, tabq, center, beta, Mg, P), S, G, Z


def _evidence_apply(q, ev):
    edges, tabq, center, beta, Mg, P = ev
    X = _features(q)
    idx = _bins(X, edges)
    F = idx.shape[0]
    nbin = tabq.shape[1]
    off = nbin * torch.arange(F, device=q.device)[:, None]
    w = tabq.reshape(-1)[(idx + off).reshape(-1)].view(F, -1).T
    Z = ((w - center) * beta).double()
    G = Z @ Mg
    S = G.sum(1)
    return S, G, Z


# ------------------------------------------------------- joint EP inference

def _posterior(kernel, sign, prior, steps, sites=None):
    # Parallel EP for a probit GP with closed-form moment matching on exact
    # leave-one-out cavities.
    K = kernel.double()
    eye = torch.eye(len(K), device=K.device, dtype=K.dtype)
    if sites is None:
        prec = torch.full_like(sign, .29)
        linear = .65*sign
    else:
        prec, linear = sites
    W = None
    alpha = None
    for j in range(steps+1):
        root = prec.sqrt()
        L = torch.linalg.cholesky(eye+(K*root)*root[:, None])
        W = torch.linalg.solve_triangular(L, eye, upper=False)*root
        del L
        pseudo = linear/prec
        alpha = W.T @ (W @ (pseudo-prior))
        if j == steps:
            break
        d = W.square().sum(0).reciprocal()
        var = (d-1/prec).clamp_min(1.e-7)
        mean = pseudo-d*alpha
        z = (sign*mean/(1+var).sqrt()).clamp(-18., 12.)
        r = math.sqrt(2/math.pi)*torch.exp(-.5*z.square())/torch.erfc(-z/math.sqrt(2))
        shrink = (r*(z+r)).clamp(1.e-7, .99999)
        target = shrink/(1+var*(1-shrink))
        coeff = target*mean+sign*r*(1+var).sqrt()/(1+var*(1-shrink))
        damp = .63 if j < 3 else .80
        prec = prec.lerp(target, damp).clamp_min(1.e-6)
        linear = linear.lerp(coeff, damp)
    del K, eye
    return W, alpha, (prec, linear)


def _cavity_prob(W, alpha, sites):
    # Leave-one-out predictive probability of each training stay: the EP
    # cavity, i.e. the posterior with that stay's own site removed.
    prec, linear = sites
    d = W.square().sum(0).reciprocal()
    var = (d-1/prec).clamp_min(1.e-7)
    mean = linear/prec-d*alpha
    return .5*torch.erfc(-mean/(2+2*var).sqrt())


def _ap(score, y):
    o = torch.argsort(score, descending=True)
    t = y[o].double()
    tp = t.cumsum(0)
    k = torch.arange(1, len(t)+1, device=t.device, dtype=torch.float64)
    return float((t*tp/k).sum()/t.sum().clamp_min(1.))


GRID = (0.45, 0.6, 0.75, 0.9)


def fit(x, y):
    # Geometry A with relevance gains from an A-only EP pre-fit.
    zA, params = _basis(x)
    base = sum(rec[4] for rec in params if rec[3] == 0)
    sign = y.double()*2.-1.
    prior = math.sqrt(4.95)*torch.erfinv((2*y.double().mean()-1.).clamp(-.98, .98))
    kA, _ = _kernel(zA, zA, base)
    W, alpha, sites = _posterior(kA, sign, prior, 6)
    gains = _gains(zA, params, W, alpha)
    del W, alpha, kA
    zA = zA*gains
    kA, _ = _kernel(zA, zA, base)
    kA = kA.float()

    # Geometry B: cross-fitted evidence atlas.
    ev, S, G, Z = _evidence_fit(x, y)
    kB = _kern(S, G, Z, S, G, Z, ev[5]).float()
    scale = float(kA.diagonal().mean()/kB.diagonal().mean().clamp_min(1.e-6))
    kB = kB*scale

    # Kernel weight chosen by leave-one-out average precision.
    best = None
    for lam in GRID:
        W, alpha, s = _posterior(lam*kA+(1.-lam)*kB, sign, prior, 3, sites)
        p = _cavity_prob(W, alpha, s)
        sc = _ap(p, y)-.01*abs(lam-.65)
        if best is None or sc > best[0]:
            best = (sc, lam, s)
        del W, alpha, p
    _, lam, s = best
    K = lam*kA+(1.-lam)*kB
    del kA, kB
    W, alpha, _ = _posterior(K, sign, prior, 5, s)
    del K
    return (params, base, gains, zA.double(), ev, S, G, Z, scale, lam, W, alpha, prior)


def predict(q, state):
    params, base, gains, trainA, ev, St, Gt, Zt, scale, lam, W, alpha, prior = state
    P = ev[5]
    zq, _ = _basis(q, params)
    Sq, Gq, Zq = _evidence_apply(q, ev)
    result = []
    for piece, s, g, z in zip(zq.split(512), Sq.split(512), Gq.split(512), Zq.split(512)):
        crossA, diagA = _kernel((piece*gains).double(), trainA, base)
        crossB = _kern(s, g, z, St, Gt, Zt, P)
        diagB = _kern_diag(s, g, z, P)
        cross = lam*crossA+(1.-lam)*scale*crossB
        diag = lam*diagA+(1.-lam)*scale*diagB
        mean = prior+cross@alpha
        var = (diag-(cross@W.T).square().sum(1)).clamp_min(0.)
        result.append((.5*torch.erfc(-mean/(2+2*var).sqrt())).nan_to_num(.5))
    return torch.cat(result)

def _pack_trajectory(state):
    """Prepack constants for one fixed fit. Keep the transformed training state local."""
    blocks,base,gains,train,W,alpha,prior=state
    device=train.device
    constants=[]
    for t in (48,8):
        rows=[r for r in _CHANNELS if (r[0]==43)==(t==8)]
        constants.append(torch.tensor([r[1:7] for r in rows],device=device,dtype=torch.float32).T.contiguous())
    limits=torch.cat([x[2] if torch.is_tensor(x[2]) else torch.full_like(x[0],x[2]) for x in blocks])
    center=torch.cat([x[0] for x in blocks])
    scale=torch.cat([x[1] for x in blocks])
    idx=([i for i in range(41) if i not in (3,12,17,18)],[16,11,34,37,21,25],
         [29,28,40,10,20,22,32],[8,5,38,30,14,15,13,27])
    indices=[torch.tensor(i,dtype=torch.long,device=device) for i in idx]
    return (center,scale,limits,constants,indices),base,gains,train,W,alpha,prior

def _parallel(x, packed):
    center_fit,scale_fit,limit_fit,constants,indices=packed
    blocks=[]
    def add(role,z,*unused):
        if isinstance(z,(tuple,list)):z=torch.stack(z,1)
        blocks.append(z.float().reshape(len(x),-1))
    t = torch.arange(48,device=x.device)
    count = x[:,:,:,0].nan_to_num(0.)
    obs = count>0
    value = x[:,:,:,1].nan_to_num(0.)
    def valid_read(i,lo,hi):
        return obs[:,i] & (value[:,i]>=lo) & (value[:,i]<=hi)

    def static(i, lo, hi, default):
        m = valid_read(i,lo,hi)
        z = _first_and_last(value[:,i],m)[0]
        return torch.where(m.any(1),z,default)

    age = static(3,14,110,65.)
    sex = static(12,0,1,.5)
    height = static(17,100,228,0.)
    height = torch.where(height>0,height,161.+13*sex)
    wt = static(39,20,350,0.)
    wt = torch.where(wt>0,wt,26*(height/100).square())
    bmi = wt/(height/100).square()
    kind = static(18,1,4,0.)
    units = (kind[:,None]==torch.arange(1,5,device=x.device)).float()
    add(0,(age,(age-55).clamp(0,32),(age-65).clamp(0,20),(age-75).clamp(0,15)),
        .175,4.,(7,1,1,1))
    add(0,sex,.011,.15)
    add(0,units,.107,.17)
    add(0,(wt,height,bmi,(26-bmi).clamp(0,15),(bmi-35).clamp(0,20)),
        .040,[9.,6.,3.,2.,3.],[3,1,2,4,1])
    add(0,valid_read(39,20,350).any(1),.012,.15)

    vent = obs[:,22] & (value[:,22]>.1)
    v_any = vent.any(1).float()
    v_early = vent[:,:24].any(1).float()
    v_late = vent[:,24:].any(1).float()
    v_tail = vent[:,36:].any(1).float()
    add(0,(v_any,v_early,v_late,v_tail,v_late-v_early,vent.float().sum(1).log1p()),
        .057,.17,[2,1,3,2,2,1])
    fi = torch.where(value[:,10]>1.1,value[:,10]*.01,value[:,10])
    fi_obs = obs[:,10] & (fi>=.19) & (fi<=1.1)
    fio = _nearest(fi,fi_obs,.21+.18*vent.float())

    # Merge invasive and cuff readings before the excursion analysis.
    def read(i,lo,hi):
        if i == 10:
            return fi,fi_obs,fi,fi
        if i == 34:
            def deg(a):
                return torch.where(a>76,(a-32)/1.8,a)
            q = deg(value[:,i])
            m = obs[:,i] & (q>=lo) & (q<=hi)
            return q,m,deg(x[:,i,:,2]),deg(x[:,i,:,3])
        if i in (9,21,33):
            j = {9:24,21:25,33:26}[i]
            m = valid_read(i,lo,hi)
            b = valid_read(j,lo,hi)
            z = torch.where(m[:,:,None],x[:,i,:,1:4],x[:,j,:,1:4]).nan_to_num(0.)
            return z[:,:,0],m|b,z[:,:,1],z[:,:,2]
        return value[:,i],valid_read(i,lo,hi),x[:,i,:,2],x[:,i,:,3]

    systolic,sm,_,_ = read(33,20,300)
    creat_m = valid_read(8,.1,35)
    creat = _nearest(value[:,8],creat_m,1.)
    ur_m = valid_read(37,0,3500)
    urine = (value[:,37]*count[:,37]*ur_m).clamp(0,2500)
    u6 = urine.reshape(len(x),8,6).sum(2)/6.
    u6_m = ur_m.reshape(len(x),8,6).any(2)
    u6_m = u6_m | (ur_m.sum(1,keepdim=True)>=12)
    derived={
        41: (value[:,29]/fio.clamp_min(.19),valid_read(29,10,800)),
        42: (value[:,16]/systolic.clamp_min(20.),valid_read(16,5,275)&sm),
        43: (u6,u6_m),
        44: (value[:,5]/creat.clamp(.45,12),valid_read(5,1,350)&creat_m)
    }


    # Keep eight six-hour urine bins separate. All other trajectories have
    # 48 hourly bins. Flatten only independent batch and channel dimensions.
    atlas,tracks={},{}
    for tlen,pars in zip((48,8),constants):
        rows=[r for r in _CHANNELS if (r[0]==43)==(tlen==8)]
        args=[]
        for i,lo,hi,*_ in rows:
            if i in derived:
                z,m=derived[i]
                args.append((z,m,z,z))
            else:args.append(read(i,lo,hi))
        z,m,low,high=(torch.stack(col,1).flatten(0,1) for col in zip(*args))
        nchan=len(rows)
        lo,hi,center,unit,below,above=pars[:,None,:,None].expand(-1,len(x),-1,-1).reshape(6,-1,1).unbind(0)
        w,early,late=_clocks(m)
        has=m.any(1)
        def signed(a):
            return ((a-center)/unit).asinh().clamp(-2.8,2.8).masked_fill(~m,0.)
        raw=signed(z)
        low=signed(torch.where((low>=lo)&(low<=hi),low,z)).masked_fill(~m,3.).amin(1)*has
        high=signed(torch.where((high>=lo)&(high<=hi),high,z)).masked_fill(~m,-3.).amax(1)*has
        first,last=_first_and_last(raw,m)
        mean=(raw*w).sum(1)
        old=(raw*early).sum(1)
        new=(raw*late).sum(1)
        sd=(((raw-mean[:,None]).square()*w).sum(1)+.001).sqrt()
        signed_features=torch.stack((first,last,mean,low,high,old,new,new-old,sd,high-low),1)
        r=(z-center)/unit
        h=torch.where(below==0,above*r,torch.where(above==0,-below*r,torch.maximum(-below*r,above*r)))
        a=((h+.3)/1.95).clamp(0,1)*m
        b=((h-1.1)/2.35).clamp(0,1)*m
        track=_account(.56*a+.44*b,m,w,late)
        tail=_account(b,m,w,late)
        result=torch.cat([signed_features,track,tail],1).reshape(len(x),nchan,-1)
        for j,(i,*_) in enumerate(rows):
            atlas[i]=result[:,j,10:21]
            tracks[i]=result[:,j]
    blocks.append(torch.cat([tracks[r[0]] for r in _CHANNELS],1))
    # Projection shared by related signals. Consistent directional change
    # receives more prior mass than an isolated fluctuation of one marker.
    sets=(
        ((5,1.),(8,.33),(43,1.),(44,.32)),
        ((6,.85),(4,1.),(2,.5),(0,.3),(1,.18)),
        ((10,.7),(41,.8),(31,.9),(32,.4),(28,.38)),
        ((14,.85),(40,.78),(20,1.25)),
        ((21,.6),(33,.6),(16,.8),(42,.5),(9,.25)),
        ((34,1.),(38,.7),(30,.8)),
        ((13,.55),(19,.52),(27,.88),(15,.4)),
        ((11,1.),)
    )
    organ=[]
    for members in sets:
        pattern = sum(atlas[i]*w for i,w in members) / sum(w for _,w in members)
        organ.append(pattern)
        add(3,pattern,.020,.10,[2,1,3,1,1,2,3,4,2,2,1])
    body = sum(organ[:7])/7.
    add(3,body,.220,.045,[2,1,4,1,1,2,5,7,4,3,1])
    spread = torch.stack(organ,2)
    add(3,spread.amax(2),.027,.12)
    add(3,(spread.square().mean(2)+.001).sqrt(),.032,.07)

    # Sedation and the type of unit modulate interpretation of consciousness.
    neuro = atlas[11]
    awake = 1-neuro[:,7]
    surgery = units[:,1]
    add(3,(neuro[:,7]*(1-surgery),neuro[:,0]*(1-surgery),
           neuro[:,5]*(1-v_late),neuro[:,7]*v_late,awake*v_late,
           neuro[:,5]*surgery,neuro[:,2]*(1-surgery)),.060,.14,[4,3,2,1,1,2,2])

    # Clock and care process, including a separate comparison of the recent
    # measurement rate against that patient's own preceding day.
    core=indices[0]
    m=obs[:,core]
    n=count[:,core].clamp(0,30)
    day1=n[:,:,:24].sum(2).log1p()
    day2=n[:,:,24:].sum(2).log1p()
    total=n.sum(2).log1p()
    recency=(torch.where(m,t,-1).amax(2)+1).float()/48.
    add(2,total,.073,.48)
    add(2,day2,.043,.40)
    add(2,day2-day1,.038,.43)
    add(2,recency,.029,.24)
    add(2,(total>0),.024,.22)
    add(2,n[:,:,36:].sum(2).log1p(),.018,.49)
    add(2,(n[:,:,36:].sum(2)>0).float()-(n[:,:,:12].sum(2)>0).float(),.017,.33)
    for sel,mass in zip(indices,(.041,.029,.035,.027)):
        series=count[:,sel].sum(1)
        latest=torch.where(series>0,t,-1).amax(1)
        c6=series.reshape(len(x),8,6).sum(2).log1p()
        add(2,c6,mass*.35,.5)
        add(2,(series.sum(1).log1p(),(48-latest).float().log1p(),
               c6[:,-1]-c6[:,:6].mean(1),c6[:,4:].mean(1)-c6[:,:4].mean(1),
               series[:,36:].sum(1).log1p(),(series>0).sum(1).float()),
            mass*.65,.37,[2,3,2,2,2,1])

    recorded=ur_m.any(1)
    u24=urine[:,24:].sum(1)
    u48=urine.sum(1)
    perkg=u24/wt/24.
    add(1,((u24/800.).asinh()*recorded,(u48/1400.).asinh()*recorded,
           (1.-perkg).clamp(0,1)*recorded,
           ((u48-u24)/800.).asinh()-(u24/800.).asinh(),
           (u6[:,-1]/65.).asinh(),(u6[:,4:].amax(1)/75.).asinh()),
        .051,.24,[3,3,4,2,1,1])

    Z=torch.cat(blocks,1)
    return ((Z-center_fit)*scale_fit).clamp(-limit_fit,limit_fit)


def prepare_inference(state):
    device=state[3].device
    packed=_pack_trajectory((*state[:4],*state[-3:]))[0]
    constants=(torch.tensor([r[0] for r in LIM],device=device,dtype=torch.float32),
               torch.tensor([r[1] for r in LIM],device=device,dtype=torch.float32),
               torch.tensor(TV,device=device))
    return (packed,*state[1:],constants)

def _fast_features(x, constants):
    dev = x.device
    nan = float('nan')
    N = x.shape[0]
    T = x.shape[2]
    t = torch.arange(T, device=dev)
    cnt = x[..., 0].float().nan_to_num(0.).clamp_min(0.)
    v = x[..., 1:5].float().clone()
    a = v[:, 10]
    v[:, 10] = torch.where(a > 1.0, a * 0.01, a)
    a = v[:, 34]
    v[:, 34] = torch.where(a > 50.0, (a - 32.0) / 1.8, a)
    a = v[:, 40]
    v[:, 40] = torch.where(a > 100.0, a * 0.01, a)
    lo = constants[0].view(1, 41, 1, 1)
    hi = constants[1].view(1, 41, 1, 1)
    v = torch.where((v >= lo) & (v <= hi), v, nan)
    m = v[..., 0]
    obs = (cnt > 0) & ~torch.isnan(m)
    mn = torch.where(torch.isnan(v[..., 1]), m, v[..., 1])
    mx = torch.where(torch.isnan(v[..., 2]), m, v[..., 2])
    ls = torch.where(torch.isnan(v[..., 3]), m, v[..., 3])
    cnt = cnt * obs
    del v

    def merge(i, j):
        oi = obs[:, i]

        def pick(z):
            return torch.where(oi, z[:, i], z[:, j])
        return [pick(m), pick(mn), pick(mx), pick(ls), oi | obs[:, j], cnt[:, i] + cnt[:, j]]

    def derived(val, o, c):
        val = torch.where(o, val, nan)
        return [val, val, val, val, o, c]

    sb = merge(33, 26)
    db = merge(9, 24)
    mp = merge(21, 25)
    fidx = torch.where(obs[:, 10], t, -1).cummax(-1).values
    fi = m[:, 10].gather(-1, fidx.clamp_min(0))
    fi = torch.where(fidx >= 0, fi, 0.21).nan_to_num(0.21).clamp(0.21, 1.0)
    pfr = [m[:, 29] / fi, mn[:, 29] / fi, mx[:, 29] / fi, ls[:, 29] / fi, obs[:, 29], cnt[:, 29]]
    si = derived(m[:, 16] / sb[0].clamp_min(20.), obs[:, 16] & sb[4], cnt[:, 16])
    bc = derived(m[:, 5] / m[:, 8].clamp_min(0.1), obs[:, 5] & obs[:, 8], cnt[:, 5])
    pp = derived(sb[0] - db[0], sb[4] & db[4], cnt[:, 33] + cnt[:, 26])
    ex = [sb, db, mp, pfr, si, bc, pp]
    tv = constants[2]
    chans = []
    for k, basech in enumerate((m, mn, mx, ls, obs, cnt)):
        chans.append(torch.cat((basech[:, tv], torch.stack([e[k] for e in ex], 1)), 1))
    summ = _summaries(*chans)

    def firstval(i):
        o = obs[:, i]
        j = torch.where(o, t, T).amin(-1).clamp_max(T - 1)
        z = m[:, i].gather(-1, j[:, None])[:, 0]
        return torch.where(o.any(-1), z, nan)

    age = firstval(3)
    sex = firstval(12)
    hgt = firstval(17)
    icu = firstval(18)
    wt = firstval(39)
    bmi = wt / (hgt * 0.01).square()
    stat = [age, sex, hgt, icu, wt, bmi]

    uo = obs[:, 37]
    u = torch.where(uo, m[:, 37] * cnt[:, 37], 0.)
    hu = uo.any(-1)
    wk = wt.nan_to_num(80.)
    s48 = u.sum(-1)
    s2 = u[:, T // 2:].sum(-1)
    s1 = u[:, :T // 2].sum(-1)
    s12 = u[:, (3 * T) // 4:].sum(-1)
    uf = [s48.log1p(), s2.log1p(), s1.log1p(), s12.log1p(), s2 / wk / 24.,
          ((s2 + 50.) / (s1 + 50.)).log()]
    uf = [torch.where(hu, z, nan) for z in uf]

    ot = obs[:, tv]
    ct = cnt[:, tv]
    anyh = ot.any(1)
    vo = obs[:, 22]
    vfirst = torch.where(vo.any(-1), torch.where(vo, t, T).amin(-1).float(), nan)
    pr = [ct.sum((1, 2)).log1p(), ot.any(-1).sum(-1).float(),
          torch.where(anyh, t, -1).amax(-1).float(), anyh.sum(-1).float(),
          ct[:, :, (3 * T) // 4:].sum((1, 2)).log1p(), vfirst]

    vent = vo.any(-1).float()
    inter = [summ[:, GI, 1] + 20. * vent, summ[:, GI, 2] + 20. * vent, age + 200. * icu]

    X = torch.cat((summ.reshape(N, -1), torch.stack(stat + uf + pr + inter, 1)), 1)
    return X.clamp(-1e8, 1e8)



def _fast_evidence(q, ev, constants):
    edges, tabq, center, beta, Mg, P = ev
    X = _fast_features(q, constants)
    idx = _bins(X, edges)
    F = idx.shape[0]
    nbin = tabq.shape[1]
    off = nbin * torch.arange(F, device=q.device)[:, None]
    w = tabq.reshape(-1)[(idx + off).reshape(-1)].view(F, -1).T
    Z = ((w - center) * beta).double()
    G = Z @ Mg
    S = G.sum(1)
    return S, G, Z


# ------------------------------------------------------- joint EP inference


def score_batch(q, state):
    params, base, gains, trainA, ev, St, Gt, Zt, scale, lam, W, alpha, prior, constants = state
    P = ev[5]
    zq = _parallel(q, params)
    Sq, Gq, Zq = _fast_evidence(q, ev, constants)
    result = []
    for piece, s, g, z in zip(zq.split(512), Sq.split(512), Gq.split(512), Zq.split(512)):
        crossA, diagA = _kernel((piece*gains).double(), trainA, base)
        crossB = _kern(s, g, z, St, Gt, Zt, P)
        diagB = _kern_diag(s, g, z, P)
        cross = lam*crossA+(1.-lam)*scale*crossB
        diag = lam*diagA+(1.-lam)*scale*diagB
        mean = prior+cross@alpha
        var = (diag-(cross@W.T).square().sum(1)).clamp_min(0.)
        result.append((.5*torch.erfc(-mean/(2+2*var).sqrt())).nan_to_num(.5))
    return torch.cat(result)
