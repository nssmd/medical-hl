"""Physiology-centred Gaussian process with latent documentation effects.

Separate oxygenation, ventilatory response and inflammatory evidence, including
their persistence over half-hour intervals. The regression has a modest
physiological prior mean and a covariance over these groups of observations.
Observation schedules receive their own random effect, mostly integrated out
when transferring to another ICU. Estimate logistic coefficients by
Polya-Gamma data augmentation and conditional Gaussian solves.
"""
import torch


def _stats(x, default):
    """Interpolated order statistics, preserving a supplied empty-bin value."""
    mask = torch.isfinite(x)
    n = mask.sum(-1)
    ordered = torch.where(mask, x, torch.inf).sort(-1).values
    r = x.new_tensor([.16, .50, .84])
    i = (n - 1).clamp_min(0).unsqueeze(-1) * r
    j = i.long()
    a = ordered.gather(-1, j)
    b = ordered.gather(-1, i.ceil().long())
    val = torch.where((n > 0).unsqueeze(-1), a + (b-a)*(i-j),
                      default.unsqueeze(-1))
    lo, med, hi = val.unbind(-1)
    mu = torch.where(n > 0, x.nan_to_num().sum(-1)/n.clamp_min(1), default)
    return lo, .50*med + .15*(lo+hi) + .20*mu, hi, n


def _mean_if(x, mask, default=0.):
    n = mask.sum(-1)
    total = torch.where(mask, x, 0.).sum(-1)
    return torch.where(n > 0, total/n.clamp_min(1), default)


def _clean(x):
    x = x.clone()
    x[:, 3] = torch.where(x[:, 3] > 80., (x[:, 3]-32.)/1.8, x[:, 3])
    for c in (2, 24):
        x[:, c] = torch.where(x[:, c] <= 1.01, x[:, c]*100., x[:, c])
    lower = x.new_tensor([22, 5, 53, 30, 48, 17, 25, 48, 17, 25,
                          .2, 4, 3, 9, 106, 1.6, 20, 1, .12, 3, -4,
                          6.70, 10, 24, 20, .1, .6])
    upper = x.new_tensor([218, 60, 100, 43, 256, 145, 165, 256, 145, 165,
                          120, 1400, 23, 33, 174, 8.8, 1020, 238, 22, 53,
                          50, 7.77, 156, 650, 100, 28, 6])
    good = (x >= lower[:, None]) & (x <= upper[:, None])
    return x.masked_fill(~good, torch.nan)


def _aligned_pf(x):
    o2 = x[:, 23]
    frac = x[:, 24]
    t = torch.arange(x.shape[-1], device=x.device)
    gap = t[:, None] - t[None]
    dt = gap.abs().float() + .35*(gap < 0)
    dt = dt[None].masked_fill(~torch.isfinite(frac[:, None]), torch.inf)
    delay, when = dt.min(-1)
    f = frac.gather(1, when)
    # Extreme low values from a possible venous sample give weak evidence.
    valid = (o2 >= 38.) & (f >= 20.)
    pf = (100.*o2/f).clamp(50., 560.)
    confidence = .4 + .6/(1. + delay/14.)
    score = torch.where(valid, (300.-pf)*confidence/128., torch.nan)
    return _stats(score, x.new_zeros(x.shape[0]))


def _features(raw):
    x = _clean(raw)
    mask = torch.isfinite(x)
    n, _, t = x.shape

    def pick(a, b):
        return torch.where(torch.isfinite(a), a, b)

    # Combine arterial and cuff pressures, retaining the route elsewhere.
    pressure = pick(x[:, 4:7], x[:, 7:10])
    syst, diast, map0 = pressure.unbind(1)
    map1 = pick(map0, (syst+2.*diast)/3.)
    pp = syst - diast
    pp = pp.masked_fill((pp < 8.) | (pp > 150.), torch.nan)
    vital = torch.cat([x[:, :4], torch.stack([syst, diast, map1, pp], 1)], 1)
    ref = x.new_tensor([88., 19., 97., 37., 121., 65., 81., 55.])
    vlo, vm, vhi, nv = _stats(vital, ref)
    _, early, _, ne = _stats(vital[:, :, :28], vm)
    _, late, _, nl = _stats(vital[:, :, -28:], vm)

    # A block with few observations borrows more of the six-hour centre.
    pieces = vital.reshape(n, 8, 12, 6)
    block_n = torch.isfinite(pieces).sum(-1)
    blocks = (pieces.nan_to_num().sum(-1)+1.5*vm[..., None]) / (block_n+1.5)
    bmin = blocks.amin(-1)
    bmax = blocks.amax(-1)
    ok = block_n > 0
    dv = vital[:, :, 1:] - vital[:, :, :-1]
    step = _mean_if(dv.abs().clamp_max(x.new_tensor(
        [20., 10., 6., 1., 36., 23., 25., 26.])[:, None]), torch.isfinite(dv))
    stable = _mean_if((dv.abs() < .35).float(), torch.isfinite(dv), .20)
    observed = (nv > 0).float()
    delta = (late-early) * (ne.float().clamp_max(4)*nl.float().clamp_max(4)/16.).sqrt()

    lref = x.new_tensor([11., 210., 11.6, 14.7, 139., 4.1, 142., 22., 1.18,
                         24., 13., 7.38, 41., 103., 46., 2., 3.2])
    llo, lm, lhi, lc = _stats(x[:, 10:], lref)
    wbc, plt, hb, rdw, na, k, glucose, bun, cr, bic, anion, ph, co2, po2, fio, lact, alb = lm.unbind(1)
    have = (lc > 0).float()
    arterial = mask[:, 4:7].any(1).sum(1).float()
    line = (arterial/5.).clamp_max(1.).sqrt()
    gas = have[:, 12:14].amax(1)
    oxygen_record = have[:, 14]

    # Milder channel-specific priors for first/last and variation features.
    groups = []

    def add(mass, *cols):
        groups.append((mass, torch.stack(cols, 1)))

    def vital_level(j, spread, mass, direction=1.):
        centre = ref[j]
        scale = direction/spread
        add(mass, *((a[:, j]-centre)*scale for a in
                    (vm, vm, vlo, vhi, early, late, bmin, bmax)))

    vital_level(1, 5., .125)
    vital_level(2, 2.6, .132, -1.)
    vital_level(3, .93, .074)
    vital_level(0, 22., .055)
    vital_level(6, 17., .020, -1.)
    vital_level(4, 25., .011, -1.)
    vital_level(7, 22., .009)
    add(.014, (vm[:, 5]-65.)/14., (vlo[:, 5]-52.)/14.,
        (vhi[:, 4]-vlo[:, 4])/33.-1., (vm[:, 0]/vm[:, 4]-.75)/.23,
        ((vm[:, 0]-88.)/22.-(vm[:, 6]-81.)/17.)*.65)

    rr = ((vm[:, 1]-19.)/5.).clamp(-1.3, 2.5)
    hyp = ((97.-vm[:, 2])/2.6).clamp(-1.15, 2.4)
    fever = ((.65*vhi[:, 3]+.35*vm[:, 3]-37.1)/1.1).clamp(-.52, 2.3)
    hr = ((vm[:, 0]-88.)/22.).clamp(-1.6, 2.)
    lowbp = ((81.-vm[:, 6])/17.).clamp(-1.5, 1.6)
    spread = vhi-vlo
    add(.026, spread[:, 1]/6.-1., (bmax[:, 1]-bmin[:, 1])/7.-1.,
        stable[:, 1]-.2, step[:, 1]/3.-1.,
        (spread[:, 1]/vm[:, 1]-.3)/.18)
    add(.023, spread[:, 2]/3.2-1., (bmax[:, 2]-bmin[:, 2])/3.4-1.,
        stable[:, 2]-.37, step[:, 2]-1.,
        (vm[:, 2]-vlo[:, 2])/1.7-1.)
    add(.017, spread[:, 0]/17.-1., step[:, 0]/4.-1., spread[:, 3]-.5,
        (bmax[:, 3]-bmin[:, 3])-.4, spread[:, 6]/19.-1.)
    add(.019, delta[:, 0]/12., delta[:, 1]/4., delta[:, 2]/2.,
        delta[:, 3]/.7, delta[:, 6]/11., delta[:, 7]/13.)
    # Agreement of physiological deviations within the same half-hour.
    rb = ((blocks[:, 1]-19.)/5.).clamp(-1.3, 2.8)
    sb = ((97.-blocks[:, 2])/2.6).clamp(-1.15, 2.6)
    hb0 = ((blocks[:, 0]-88.)/22.).clamp(-1.6, 2.5)
    together = ok[:, 1] & ok[:, 2]
    simultaneous = _mean_if((rb+.4).relu()*(sb+.5).relu(), together)
    dual = _mean_if(((rb > .35) & (sb > .25)).float(), together)
    fast = _mean_if(((rb-.15)*2.5).sigmoid(), ok[:, 1], .4)
    low_sat = _mean_if(((sb-.17)*3.).sigmoid(), ok[:, 2], .4)
    hyper = _mean_if((blocks[:, 2] > 99.).float(), ok[:, 2], .18)
    add(.044, simultaneous, dual*2., fast*2.-.8, low_sat*2.-.8, hyper*2.,
        _mean_if(torch.minimum(rb, sb), together),
        _mean_if(rb-.6*hb0, ok[:, 0] & ok[:, 1]),
        _mean_if(rb+sb, together), (rb+sb).amin(-1)*.65,
        (rb+sb).amax(-1)*.65)

    w = ((wbc-10.)/7.).clamp(-1.1, 2.5)
    leuk = ((wbc-10.).relu()/8.+(5.-wbc).relu()/3.).clamp_max(2.1)
    leuk = leuk*have[:, 0]
    add(.050, w, (lhi[:, 0]-11.)/7., leuk,
        (wbc-13.).relu()/6., (7.-wbc).relu()/3.,
        (wbc.log()-2.38)*2.)
    add(.016, (plt-210.)/104., (plt.log()-5.3)*1.9, (hb-11.6)/2.3,
        (hb-11.6).abs()/2.-.7)
    chronic = ((rdw-14.7)/2.4).clamp(-1., 2.2)
    albumin = ((3.2-alb)/.75).clamp(-1.7, 2.2)
    add(.034, chronic, albumin, (rdw-13.9).relu()/2., (3.6-alb).relu()/.8)
    az = ((bun.log()-3.09)/.76).clamp(-1.7, 2.2)
    renal = ((cr.log()-.16)/.68).clamp(-1.6, 2.6)
    add(.032, az, renal, (bun-22.)/20., (bun/(cr+.22)-16.)/9.,
        az-.75*renal, (bun.log()-.65*cr.log()-2.98)/.64)
    add(.029, (na-139.)/5., (na-139.).abs()/5.-.7, (k-4.1)/.7,
        (glucose.log()-4.95)*2.5, (bic-24.)/5., (anion-13.)/5.,
        (lact.log()-.69)/.8, (lhi[:, 15]-2.)/2.4,
        ((anion-13.)+2.5*(3.2-alb))/6.)

    # Interpret oxygen requirement jointly with oxygenation and blood gases.
    pf_lo, pf, pf_hi, n_pf = _aligned_pf(x)
    support = ((fio-45.)/28.).clamp(-1., 1.8)*oxygen_record
    poor_gas = ((99.-po2)/36.).clamp(-1.65, 1.6)*have[:, 13]
    poor_gas = poor_gas*torch.where(po2 < 40., .35, 1.)
    retention = ((co2-41.)/14.).clamp(-1.5, 2.5)
    acid = ((7.38-ph)/.11).clamp(-2., 2.)
    apparent = (support+.56*hyp).clamp(-1.8, 2.7)*oxygen_record
    mismatch = (poor_gas+.56*support).clamp(-1.7, 2.3)
    impaired = torch.where(n_pf > 0, .70*pf+.30*mismatch,
                           .58*mismatch+.33*apparent)
    add(.039, gas, oxygen_record, (n_pf > 0).float(),
        (lc[:, 13].float()/3.).clamp_max(1.),
        (lc[:, 14].float()/3.).clamp_max(1.))
    add(.040, support, (llo[:, 14]-46.)/28., (lhi[:, 14]-46.)/28.,
        (lhi[:, 14]-llo[:, 14])/34., apparent,
        (fio-65.).abs()/30.*oxygen_record)
    add(.061, poor_gas, ((100.-llo[:, 13])/42.).clamp(-2., 2.),
        (po2.log()-4.63)*1.86, pf, pf_lo, pf_hi, impaired, mismatch,
        ((po2-160.)/95.).relu())
    add(.047, retention, retention.relu(), (lhi[:, 12]-41.)/17.,
        (co2-41.).abs()/15., acid, acid.abs(),
        ((co2-41.)-.98*(bic-24.))/14.*have[:, 12],
        ((bic-24.)/5.+retention)*.5, (ph-7.4)*have[:, 12]*10.)
    regular = (1.-spread[:, 1]/3.5).relu()*(nv[:, 1] > 5).float()
    procedure = line*(.38+.62*regular)*(.70+.45*(-hyp).relu())
    add(.034, line, (arterial > 0).float(), regular, regular*gas,
        procedure, line*gas, (line+regular)*(-rr).relu())
    stress = .40*rr+.42*hyp+.18*hr
    lungs = .36*rr+.38*hyp+.44*impaired+.17*retention.relu()+.34*gas
    infection = .55*fever+.34*leuk+.20*hr
    reserve = .4*chronic+.4*albumin+.36*az-.17*renal
    add(.049, lungs, infection, reserve, stress, lungs+infection,
        lungs+.46*reserve-.65*procedure, stress-.45*hr-.22*lowbp,
        (lungs+.28).relu()*(infection+.38).relu(),
        (hyp+.4).relu()*(gas+oxygen_record)*.68,
        (.45*impaired+.6*gas)*(.35+fever.relu()),
        (rr+.7).relu()*(impaired+.4).relu(), hr-.55*fever)

    # A log-odds offset, bounded before Bayesian updating. Empty channels
    # make a neutral contribution to the corresponding physiology terms.
    prior = (.33*rr+.34*hyp+.11*hr+.26*fever+.17*leuk+.08*lowbp+
             .09*chronic+.13*albumin+.13*az-.07*renal+
             .27*impaired+.14*retention.relu()+.06*retention+
             .24*gas+.12*oxygen_record-.29*line-.16*procedure+
             .10*dual+.085*(lungs+.15).relu()*infection.clamp(-.6, 1.25))
    prior = 3.15*torch.tanh(prior/3.15)

    # Technical variation in channel coverage, timing and sample density.
    observed0 = mask.float()
    first = observed0.argmax(-1).float()
    count = observed0.sum(-1)
    site = torch.cat([observed0.amax(-1), count.log1p()/1.8,
                      first/38., observed0[:, :, :6].amax(-1),
                      observed0[:, :, 36:].amax(-1), observed,
                      (lc > 1).float(), ne.float()/28., nl.float()/28.], 1)
    return groups, site, prior


def _design(groups, site, prior, norms=None):
    z = torch.cat([a for mass, a in groups], 1).nan_to_num().clamp(-3., 3.)
    if norms is None:
        weights = torch.cat([a.new_full((a.shape[1],), (mass/a.shape[1])**.5)
                             for mass, a in groups])
        centre = z.mean(0)
        sd = ((z-centre).square().mean(0)+.14).sqrt()
        sc = site.mean(0)
        ss = ((site-sc).square().mean(0)+.065).sqrt()
        norms = (weights, centre, sd, sc, ss, prior.mean())
    weights, centre, sd, sc, ss, average = norms
    z = ((z-centre)/sd).clamp(-3., 3.)
    # Two smoothed cut points allow either direction of deviation to matter.
    u = z*weights
    v = torch.cat([(torch.tanh(1.6*(z-a))+b)*weights
                   for a, b in ((-.78, -.73), (.78, .73))], 1)
    h = ((site-sc)/ss).clamp(-2.8, 2.8)/(site.shape[1]**.5)
    return (u, v, h), prior-average, norms


def _parts(left, right):
    u, v, h = left
    w, a, b = right
    return u @ w.T, v @ a.T, h @ b.T


def _cov(parts, variant, training):
    linear, bends, schedule = parts
    if variant == 0:
        k = .47*linear+.16*bends+.045*linear.square()
    else:
        k = .92*linear+.60*bends+.26*linear.square()
    # Marginalize most of the scheduling effect on transfer.
    return k + (.32 if training else .038)*schedule


def _posterior(cov, mean, y, pos_weight):
    weight = 1.+(pos_weight-1.)*y
    prevalence = ((weight*y).sum()+.5)/(weight.sum()+1.)
    offset = mean+torch.logit(prevalence)
    k = cov+.42
    eta = offset
    signed = (y-.5)*weight
    for _ in range(12):
        a = eta.abs().clamp(.0005, 18.)
        inv = (2.*a)/(weight*torch.tanh(.5*a))
        rhs = signed*inv-offset
        precision = k.clone()
        precision.diagonal().add_(inv)
        chol = torch.linalg.cholesky(precision)
        alpha = torch.cholesky_solve(rhs[:, None], chol)[:, 0]
        eta = offset + k @ alpha
    return alpha


def fit(x, y):
    data, prior, norms = _design(*_features(x))
    same = _parts(data, data)
    coeff = []
    for i, (mult, balance) in enumerate(((1.04, 1.), (.65, 1.72))):
        cov = _cov(same, i, True)
        alpha = _posterior(cov, mult*prior, y.float(), balance)
        coeff.append((mult, alpha))
    return data, norms, coeff


def predict(q, state):
    train, norms, coeff = state
    data, prior, _ = _design(*_features(q), norms=norms)
    cross = _parts(data, train)
    out = torch.zeros_like(prior)
    for i, (mult, alpha) in enumerate(coeff):
        out += (.62 if i == 0 else .38)*(mult*prior + _cov(cross, i, False) @ alpha)
    return out.nan_to_num().clamp(-12., 12.)
