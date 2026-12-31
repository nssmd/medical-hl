import torch
import math


def _columns(*xs):
    return torch.cat([v.reshape(v.size(0), -1) for v in xs], dim=1)


def _evidence(x):
    # Harmonize units before aggregating. Keep missingness separate from level.
    lo = x.new_tensor([23, 4, 52, 30, 40, 15, 22, 40, 15, 22,
                       .15, 4, 3, 8, 107, 1.6, 24, 1, .1, 3, -6,
                       6.65, 10, 21, 20, .1, .6])
    hi = x.new_tensor([215, 65, 100, 43, 265, 170, 185, 265, 170, 185,
                       120, 1300, 22, 34, 179, 8.8, 1050, 210, 23, 58, 50,
                       7.78, 143, 645, 101, 25, 6])
    mid = x.new_tensor([87, 19, 96, 37, 121, 65, 80, 121, 65, 80,
                        11, 207, 11.4, 14.6, 138, 4, 140, 22, 1.12, 23, 13,
                        7.37, 41, 113, 48, 1.9, 3.15])
    scale = x.new_tensor([20, 5, 3, .85, 22, 14, 15, 22, 14, 15,
                          6, 95, 2.4, 2, 5.2, .74, 64, 16, 1, 5, 5,
                          .09, 13, 59, 25, 2.1, .8])
    x = x.clone()
    x[:, 24] = torch.where(x[:, 24] <= 1.01, 100*x[:, 24], x[:, 24])
    x[:, 3] = torch.where(x[:, 3] > 80, (x[:, 3] - 32)/1.8, x[:, 3])
    m = (x >= lo[:, None]) & (x <= hi[:, None])
    art = m[:, 4:7].any(1).sum(1).float()
    # Add a composite pressure channel for each pressure type.
    x[:, 7:10] = torch.where(m[:, 7:10], x[:, 7:10], x[:, 4:7])
    m[:, 7:10] = m[:, 7:10] | m[:, 4:7]
    cnt = m.sum(-1)
    valid = (cnt > 0).float()
    den = cnt.clamp_min(1)
    raw = torch.where(m, x, mid[:, None])
    avg = (raw*m).sum(-1)/den
    avg = torch.where(cnt > 0, avg, mid)
    order = raw.masked_fill(~m, 1e4).sort(-1).values
    ranks = (den - 1).unsqueeze(-1) * x.new_tensor([0., .1, .25, .5, .75, .9, 1.])
    left = ranks.long()
    qq = torch.lerp(order.gather(-1, left), order.gather(-1, ranks.ceil().long()), ranks-left)
    qq = torch.where((cnt > 0).unsqueeze(-1), qq, mid[:, None])
    mn, q1, q25, med, q75, q9, mx = qq.unbind(-1)
    t = torch.arange(x.size(2), device=x.device).float()
    start = torch.where(m, t, 72.).amin(-1).clamp_max(71)
    end = torch.where(m, t, 0.).amax(-1)
    first = raw.gather(-1, start.long().unsqueeze(-1)).squeeze(-1)
    last = raw.gather(-1, end.long().unsqueeze(-1)).squeeze(-1)
    # Winsorized centers and averages over the full and half intervals.
    w = .38*avg + .32*med + .15*(q25+q75)
    z = ((raw - mid[:, None])/scale[:, None]).clamp(-3., 3.)
    center = ((w-mid)/scale).clamp(-3., 3.)
    dev = ((raw-w.unsqueeze(-1))/scale[:, None]).clamp(-3., 3.) * m
    spread = torch.sqrt((dev.square().sum(-1)/den))
    early = m & (t < 30)
    late = m & (t >= 42)

    def pool(vals, mask, default):
        return torch.where(mask.any(-1), (vals*mask).sum(-1)/mask.sum(-1).clamp_min(1), default)

    ea = pool(z, early, center)
    la = pool(z, late, center)
    delta = (la - ea).clamp(-3, 3)
    adjacent = m[:, :, 1:] & m[:, :, :-1]
    dz = z[:, :, 1:] - z[:, :, :-1]
    step = pool(dz.abs(), adjacent, spread*.7)
    fixed = pool((dz.abs() < .03).float(), adjacent, spread*0 + .2)

    def frac(j, threshold, sign=1):
        return (((raw[:, j]-threshold)*sign > 0) & m[:, j]).sum(1)/den[:, j]

    hr, rr, sat, temp = w[:, :4].unbind(1)
    syst, diast, mapv = w[:, 7:10].unbind(1)
    wbc, plt, hgb, rdw, na, k, glu, bun, cr, bic, ag, ph, co, po, fi, lac, alb = w[:, 10:].unbind(1)
    r = ((.7*rr + .15*q25[:, 1]+.15*q75[:, 1]-19)/5).clamp(-1.3, 2.6)
    s = ((96 - .65*sat - .35*q25[:, 2])/3).clamp(-1.3, 2.5)
    fever = ((.54*temp + .46*mx[:, 3] - 37)/.9).clamp(-.55, 2.3)
    white = ((wbc-11)/6).clamp(-1., 2.2) + 1.8*((5-wbc)/3).clamp(0, 1)
    line = (art/8).clamp(0, 1)
    bg = valid[:, 22:24].amax(1)
    pair = valid[:, 23]*valid[:, 24]
    fhigh = (fi/48).log().clamp(-.8,.8)
    plow = (113/po).log().clamp(-1.2,1.25)
    # Match each gas to a nearby oxygen setting. Prefer a setting before the gas.
    lag = t[:, None] - t[None, :]
    dist = lag.abs() + (lag < 0)*1.1
    pos = (dist + (~m[:, 24, None, :])*100.).argmin(-1)
    matched = raw[:, 24].gather(1, pos)
    pf = ((raw[:, 23]*100/matched).clamp(45, 630))
    pfmask = m[:, 23] & valid[:, 24, None].bool()
    pfavg = pool(pf, pfmask, pf[:, 0]*0+235)
    pfmin = pf.masked_fill(~pfmask, 1000).amin(-1)
    pfmin = torch.where(pair.bool(), pfmin, pfavg)
    gradient = pool(matched*7.13-raw[:, 23]-1.25*raw[:, 22], pfmask, pfavg*0 + 174)
    oxygap = (235/(.73*pfavg+.27*pfmin)).log()
    # Joint, synchronous loads at several resolutions.
    soft_r = torch.sigmoid((raw[:, 1]-22)/2.8)
    soft_s = torch.sigmoid((95-raw[:, 2])/1.65)
    joint = m[:, 1] & m[:, 2]
    together = pool(soft_r*soft_s, joint, torch.sigmoid((rr-22)/2.8)*torch.sigmoid((95-sat)/1.65))
    corr = pool(dev[:, 1]*dev[:, 2], joint, rr*0)
    distress = pool(soft_r + soft_s, joint, torch.sigmoid((rr-22)/2.8)+torch.sigmoid((95-sat)/1.65))
    during = []
    for a in (0, 24, 48):
        sel = m[:, :4] & (t >= a) & (t < a+24)
        during.append(pool(z[:, :4], sel, center[:, :4]))
    window = torch.stack(during, -1)
    burden = .8*window[:, 1] - window[:, 2] + .22*window[:, 0]
    bunratio = (bun/cr.clamp_min(.5)/19).log().clamp(-1.4, 1.4)*valid[:, 17]*valid[:, 18]
    catab = (bun/22).log().clamp(-1.35, 1.35)
    frail = ((3.15-alb)/.8).clamp(-2, 2)
    shock = (hr/syst-.73).clamp(-.42, .7)
    residual_rr = r - .31*center[:, 0] + .18*center[:, 19] - .15*center[:, 25]
    desat = frac(2, 93, -1)
    fast = frac(1, 24)
    constant_rr = (fixed[:, 1]-.25)*valid[:, 1]

    # Prior contributions in log odds units, with neutral absent measurements.
    air = .38*r + .12*fast
    oxygen = .38*s + .17*desat
    gas = .26*bg + .1*valid[:, 24] + .5*plow + .24*fhigh + .28*oxygap
    inflamm = .33*fever + .205*white + .05*((35.8-temp)*2).clamp(0, 2)
    systemic = (.13*catab + .15*bunratio + .14*frail + .09*center[:, 13] +
                .10*center[:, 0] - .045*center[:, 14])
    support = -.44*line - .06*constant_rr
    lung = air + oxygen + gas
    prior = lung + inflamm + systemic + support
    domains = _columns(air, oxygen, gas, inflamm, systemic, support)
    main = _columns(r, s, fever, white, plow, fhigh, oxygap, bg, line,
                    catab, bunratio, frail, residual_rr, shock, together,
                    distress, gradient/180, constant_rr, center[:, 0], center[:, 13])
    flags = _columns(valid[:, 1:4], valid[:, 7], valid[:, 10],
                     valid[:, 13], valid[:, 17], valid[:, 20:], pair,
                     cnt[:, 22:25] > 1, art > 0)
    resp = _columns(frac(1, 20), fast, frac(1, 29), frac(1, 13, -1),
                    frac(2, 95, -1), desat, frac(2, 90, -1), frac(2, 98),
                    frac(0, 100), frac(0, 115), frac(3, 37.8), frac(9, 65, -1),
                    corr, spread[:, 1]-step[:, 1], burden.amin(1), burden.amax(1),
                    burden[:, -1]-burden[:, 0], (rr/hr)*100, (rr/syst)*100,
                    (sat/fi)*valid[:, 24], (100/fi)*rr, pfmin/235,
                    (co-40).abs()/15, (ph-7.4).abs()*10, (bic-24).abs()/5,
                    (syst-diast)/55, center[:, 0]-.5*center[:, 3],
                    (wbc/plt.clamp_min(40))*20, (na-138).abs()/5,
                    (ag+ bic-37)/6, ((cr+.2).log()), (lac/2).log(),
                    (wbc/11).log(), ((glu+30)/170).log())
    ok = [0, 1, 2, 3, 7, 8, 9]
    c = [0, 1, 2, 3, 7, 8, 9] + list(range(10,27))
    shape = _columns(*[((v-mid)/scale)[:, ok] for v in (q1, q9, mn, mx, med)],
                     spread[:, ok], step[:, ok], fixed[:, ok])
    traj = _columns(ea[:, ok], la[:, ok], delta[:, ok], window, 
                    ((first-mid)/scale)[:, ok], ((last-mid)/scale)[:, ok],
                    ((first-mid)/scale)[:, 21:26], ((last-first)/scale)[:, 21:26])
    chart = _columns(cnt[:, c].float().log1p(), start[:, c]/72 *valid[:, c],
                     ((end-start)/72)[:, ok]*valid[:, ok], art.log1p())
    anchors = _columns(prior, lung, lung+inflamm, lung+support, air+oxygen,
                       gas+support, oxygen+gas, air+inflamm, inflamm+systemic,
                       inflamm, systemic)
    # Each block has a variance budget. Correlated summaries share the budget.
    blocks = [domains, main, center[:, c], resp, shape, traj, flags, chart]
    tree = _columns(anchors, domains, main, center[:, c], resp, shape, traj, flags, chart)
    return prior, blocks, tree


def _matrix(blocks, norms=None):
    budget = [.15, .125, .128, .085, .069, .054, .055, .027]
    transformed = []
    means = []
    for i, (v, b) in enumerate(zip(blocks, budget)):
        if norms is None:
            mean = v.mean(0)
            std = v.std(0, unbiased=False).clamp_min(.11)
        else:
            mean, std = norms[i]
        means.append((mean, std))
        scaled = ((v-mean)/std).clamp(-2.9, 2.9)
        transformed.append(scaled*math.sqrt(b/v.size(1)))
        if i in (1, 2, 3, 4):
            # Shape corrections for nonlinear thresholds and two-sided tails.
            transformed.append((scaled.abs()-.7)*math.sqrt(.041/v.size(1)))
            transformed.append((torch.tanh(1.6*scaled)-.64*scaled)*math.sqrt(.035/v.size(1)))
    return torch.cat(transformed, 1), means


def _kernel(a, b):
    g = a @ b.T
    d = (a.square().sum(1)[:, None] + b.square().sum(1)[None, :] - 2*g).clamp_min(0)
    return g + .55*torch.exp(-1.05*d) + .34*torch.exp(-3*d)


def _disc_fit(features, prior, y):
    n = len(y)
    gram = _kernel(features, features)
    mask = torch.stack([1-y, y], 1)
    counts = mask.sum(0).clamp_min(1)
    group = mask/counts
    contrast = group[:, 1]-group[:, 0]
    ne = counts.prod()/n
    # Fisher discriminant with a nonzero coefficient prior. Eliminate feature
    # coefficients algebraically with the within-class centering operator.
    kg = gram - mask @ (group.T @ gram)
    centered = prior - mask @ (group.T @ prior)
    eye = torch.eye(n, device=y.device)
    combo = torch.zeros_like(prior)
    base = 0.
    for h, prior_scale, mass in ((.51, 1., .56), (2.1, .55, .44)):
        gain = ne*h
        factor = gain/max(1, n-2)
        rhs = gain*contrast - factor*prior_scale*centered
        alpha = torch.linalg.solve(eye + factor*kg, rhs)
        combo = combo + mass*alpha
        base = base + mass*prior_scale
    bias = (gram @ combo + base*prior).mean()
    return features, combo, base, bias


def _forest_fit(a, y):
    # Random quantile contrasts. All trees use the full empirical distribution
    # but search independent, randomized subsets of splits at each level.
    n, p = a.shape
    depth = 6
    width = 96
    tries = 38
    device = a.device
    gen = torch.Generator(device=device)
    gen.manual_seed(8021)
    values = a.sort(0).values
    result = []
    base = ((y.sum()+1)/(n+2)).clamp(.001, .999)
    for chunk in range(9):
        subset = torch.arange(width, device=device)[:, None]
        loc = torch.zeros((width, n), dtype=torch.long, device=device)
        prob = base.expand(width, 1)
        structure = []
        for i in range(depth):
            col = torch.randint(p, (width, tries), device=device, generator=gen)
            col[:, :6] = torch.randint(61, (width, 6), device=device, generator=gen)
            if chunk % 3 == 0:
                col[:, 6:9] = torch.randint(11, (width, 3), device=device, generator=gen)
            ix = torch.randint(n, (2, width, tries), device=device, generator=gen)
            cutoff = .5*(values[ix[0], col]+values[ix[1], col])
            test = (a.T[col] > cutoff[:, :, None]).float()
            leaves = 1 << i
            paths = (torch.arange(leaves, device=device)[None, :, None] == loc[:, None, :]).float()
            weights = torch.cat([paths, paths*y], 1)
            totals, positives = weights.sum(-1).chunk(2, 1)
            right, hit = torch.bmm(weights, test.transpose(1,2)).chunk(2,1)
            left = totals.unsqueeze(-1)-right
            localp = positives/totals.clamp_min(1)
            margin = hit - right*localp.unsqueeze(-1)
            gain = margin.square()*(1/(right+4) + 1/(left+4))
            gain.masked_fill_((left < 10) | (right < 10), -1)
            quality, best = gain.max(-1)
            pick = col.gather(1, best)
            cut = cutoff.gather(1, best)
            cut = cut.masked_fill(quality <= 0, 1e10)
            structure.append((pick, cut))
            goes = (test.gather(1, best.gather(1, loc).unsqueeze(1)).squeeze(1) > .5)
            loc = loc*2 + (goes & (quality.gather(1, loc) > 0)).long()
            nr = right.gather(2, best.unsqueeze(-1)).squeeze(-1)
            kr = hit.gather(2, best.unsqueeze(-1)).squeeze(-1)
            nr = torch.where(quality > 0, nr, 0.)
            kr = torch.where(quality > 0, kr, 0.)
            size = torch.stack([totals-nr, nr], -1)
            events = torch.stack([positives-kr, kr], -1)
            parent = .79*prob + .21*base
            child = (events+21*parent.unsqueeze(-1))/(size+21)
            prob = torch.where((quality > 0).unsqueeze(-1), child, prob.unsqueeze(-1)).flatten(1)
        val = torch.logit(prob.clamp(.002, .998)) - torch.logit(base)
        result.append((torch.cat([j for j, v in structure], 1),
                       torch.cat([v for j, v in structure], 1), val))
    return tuple(torch.cat(parts, 0) for parts in zip(*result))


def _forest_predict(a, forest):
    split, cut, scores = forest
    leaf = torch.zeros((split.size(0), a.size(0)), device=a.device, dtype=torch.long)
    idx = torch.arange(a.size(0), device=a.device)[None, :]
    for i in range(6):
        node = leaf+(1 << i)-1
        f = split.gather(1, node)
        edge = cut.gather(1, node)
        leaf = 2*leaf + (a[idx, f] > edge).long()
    return scores.gather(1, leaf).mean(0)


def fit(x,y):
    prior, blocks, a = _evidence(x)
    features, norms = _matrix(blocks)
    disc = _disc_fit(features, prior, y.float())
    forest = _forest_fit(a, y.float())
    return norms, disc, forest, prior.mean()


def predict(q,state):
    norms, disc, forest, offset = state
    prior, blocks, a = _evidence(q)
    features, _ = _matrix(blocks, norms)
    train, alpha, base, bias = disc
    f = _kernel(features, train) @ alpha + base*prior - bias
    t = _forest_predict(a, forest)
    return (.65*f + .41*t + .065*(prior-offset)).nan_to_num()
