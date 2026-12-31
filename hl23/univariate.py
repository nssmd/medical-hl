import math
import torch
import torch.nn.functional as F


# Astra.  A series has a phase-dependent description (what happens when)
# and a set of phase-independent distributions (what happens how often).
# Estimate both at several scales.  In particular, estimate distributions
# of *contrasts* between delayed samples by their inverse CDFs.  These are
# coordinates of a sliced transport distance between delay clouds.  Two
# traces that differ in very rare peaks can be almost indistinguishable by
# counting excursions above ordinary thresholds.  Include both types of
# coordinates, and measure how concentrated each excursion is in time.


def _grid(end, count):
    end = max(1, end)
    return sorted(set(round(end ** (i / (count - 1))) for i in range(count)))


def _rms(x, dim=-1):
    return (x.square().mean(dim, keepdim=True) + 1.e-10).sqrt()


def _unit(x):
    x = x - x.mean(-1, keepdim=True)
    return x / _rms(x)


def _diff(x):
    return torch.diff(x, dim=-1, prepend=x[..., :1])


def _smooth(x, r):
    if r == 0:
        return x
    return F.avg_pool1d(x[:, None], 2*r + 1, stride=1, padding=r,
                        count_include_pad=False)[:, 0]


def _indices(t, ratios, device):
    positions = sorted(set(round(p * (t-1)) for p in ratios))
    return torch.tensor(positions, device=device, dtype=torch.long)


def _quantiles(u, idx):
    return u.sort(dim=-1).values.index_select(-1, idx)


def _standard(x):
    return _unit(x[:, 0].contiguous())


def _cutpoints():
    return (0, .003, .012, .035, .08, .16, .28, .40, .5, .60,
            .72, .84, .92, .965, .988, .997, 1.)


def _traces(z):
    # Both direct point comparisons and local standardized waveforms.
    # Local normalization can expose a small peak on a long flat segment.
    b, t = z.shape
    dz = _unit(_diff(z))
    direct = torch.cat([z, .38 * dz], -1)
    local = [z, dz]
    for r in _grid(t//13, 6):
        a = _smooth(z, r//2)
        mu = _smooth(a, 2*r)
        sd = ((_smooth(a.square(), 2*r) - mu.square()).clamp_min(0) + .003).sqrt()
        slope = _unit(_diff(a))
        high = (a - mu) / sd
        step = max(1, r//2, t//480)
        pos = slice(None, None, step)
        local.extend([slope[:, pos], high[:, pos], sd[:, pos], mu[:, pos]])
        if r >= 2:
            h = torch.stack([a, -a, slope, -slope], dim=1)
            peaks = F.max_pool1d(h, 2*r+1, stride=max(step, r), padding=r)
            local.append(peaks.flatten(1))
    return direct, torch.cat(local, 1)


def _describe(u, idx):
    # Quantile shape, burstiness and sign statistics of increments.
    q = _quantiles(u, idx)
    a = u.abs()
    ma = a.mean(-1)
    rms = _rms(u).squeeze(-1)
    signs = (u > 0).float()
    moments = torch.stack([ma, rms, ma/rms,
                           a.amax(-1), signs.mean(-1),
                           torch.diff(signs, dim=-1).abs().mean(-1),
                           (a > 1.5*rms[..., None]).float().mean(-1),
                           u.clamp_min(0).square().mean(-1).sqrt()/rms], -1)
    return torch.cat([q, moments], -1).flatten(1)


def _multi_lag(z, lags):
    # Sample the scale dependence of increments, curvature, integrated
    # motion and local roughness.  Changes of gain are retained here.
    b, t = z.shape
    v = torch.stack([z, _diff(z)], 1)
    out = []
    p = F.pad(z.cumsum(-1), (1, 0))
    for d, idx in lags:
        a = v[..., :-2*d]
        h = v[..., d:-d]
        e = v[..., 2*d:]
        u = (p[:, d:] - p[:, :-d]) / d
        haar = u[:, d:] - u[:, :-d]
        out.append(_describe(torch.cat([e-h, e-2*h+a, haar[:, None, :-1]], 1), idx))
    return torch.cat(out, 1)


def _passages(z, change):
    # Estimate a directed transition law.  Condition on both signal level
    # and whether the trace is arriving there from above or below.  At
    # each level measure where it goes next, how sharply it bends and how
    # much fine-scale activity accompanies the excursion.  This preserves
    # the relation of small oscillations to a larger pulse, even when
    # absolute phase is arbitrary.
    b, t = z.shape
    levels = torch.arange(-5, 6, device=z.device)
    rel = (2.35*z).clamp(-5., 5.)[:, :, None] - levels
    bins = (1.-rel.abs()).clamp_min(0)
    uphill = torch.sigmoid(3.2*change)[:, :, None]
    branches = torch.cat([bins*uphill, bins*(1.-uphill)], -1)
    out = [branches.mean(1)]
    jerk = _diff(change).abs()
    for d in _grid(t//5, 11):
        before, mid, after = z[:, :-2*d], z[:, d:-d], z[:, 2*d:]
        delta = after-mid
        bend = before+after-2*mid
        src = branches[:, d:-d].transpose(1, 2)
        prob = src / (src.sum(-1, keepdim=True)+.003*t)
        moments = torch.stack([delta, delta.abs(), delta.square(), bend,
                               bend.abs(), bend.square(), jerk[:, 2*d:],
                               change[:, 2*d:].abs()], -1)
        out.append((prob @ moments).flatten(1))
        out.append(((src @ bins[:, 2*d:])/(t-2*d)).flatten(1))
    return torch.cat(out, 1)


def _spectral(z, lagidx):
    # Spectrum of a waveform and of several envelopes.  Also retain
    # nonlinear, directional delay correlations.  Cross-channel phases
    # survive a common shift in time.  These distinguish two waveforms
    # having the same power and opposite temporal asymmetry.
    b, t = z.shape
    depth = 1 << (t-1).bit_length()
    bank = [z, _diff(z), _diff(_diff(z))]
    for d in _grid(t//24, 5):
        bank.append(_smooth(z, d//2)-_smooth(z, d*2))
        bank.append(_diff(_smooth(z, d)))
    raw = torch.stack(bank, 1)
    h = _unit(raw)
    env = _unit(h.abs())
    soft = _unit((2*h).tanh())
    gated = _unit(h * z[:, None])
    frames = torch.cat([h, env, soft, gated], 1)
    window = torch.hann_window(t, device=z.device)
    f = torch.fft.rfft(frames, n=depth)
    g = torch.fft.rfft(frames * window, n=depth)
    a = f[..., 1:].abs()/math.sqrt(t)
    w = g[..., 1:].abs()/math.sqrt(t)
    width = max(1, a.shape[-1] // 64)
    shape = (*a.shape[:2], -1, width)
    spectra = [a[..., :32].log1p(), w[..., :32].log1p(),
               (a.reshape(shape).square().mean(-1) + 1e-4).log(),
               (w.reshape(shape).square().mean(-1) + 1e-6).log(),
               w.reshape(shape).amax(-1).log1p()]
    f0, f1, f2, f3 = f.chunk(4, dim=1)
    cross = torch.cat([f*f.conj(), f0*f1.conj(), f0*f2.conj(),
                       f0*f3.conj(), f1*f3.conj()], dim=1)
    ac = torch.fft.irfft(cross, n=depth)
    ac = ac.index_select(-1, lagidx) / t
    return torch.cat(spectra, -1).flatten(1), ac.flatten(1)


def _patches(u, d):
    # A little shrinkage toward zero keeps flat patches near the origin.
    step = 1 if u.shape[1] <= 512 else 2
    x = u.unfold(-1, 12*d+1, step)[..., ::d]
    x = x - x.mean(-1, keepdim=True)
    return x / (x.square().sum(-1, keepdim=True) + .018).sqrt()


def _dictionary(u, d):
    # A spherical clustering of training delay vectors produces a set
    # of representative short waveforms.  Use a mixture of shared motifs
    # and individual patches to cover rare shapes.
    device = u.device
    p = _patches(u, d).flatten(0, 1)
    p = p[torch.randperm(len(p), device=device)[:6144]]
    k = min(48, len(p))
    centers = F.normalize(p[:k], dim=-1, eps=1e-4)
    for j in range(5):
        lab = (p @ centers.T).argmax(-1)
        membership = (lab[:, None] == torch.arange(k, device=device)).float()
        centers = F.normalize(membership.T @ p + .25*centers, dim=-1, eps=1e-4)
    return torch.cat([centers, F.normalize(p[-16:], dim=-1, eps=1.e-4)], 0).T.contiguous()


def _motifs(u, vocab):
    # Smooth responsibilities and a nearest-patch statistic capture
    # both frequent and isolated shapes.  Keep coarse location separate.
    bags, placed = [], []
    for d, dictionary in vocab:
        sim = _patches(u, d) @ dictionary
        votes = torch.softmax(sim*15., -1)
        bags.extend([votes.mean(1), votes.square().mean(1), sim.amax(1),
                     sim.amin(1), torch.logsumexp(11.*sim, dim=1)])
        n = sim.shape[1] // 3
        a = sim[:, :3*n].reshape(len(u), 3, n, -1)
        b = votes[:, :3*n].reshape(len(u), 3, n, -1)
        placed.extend([a.amax(2).flatten(1), b.mean(2).flatten(1)])
    return torch.cat(bags, -1), torch.cat(placed, -1)


def _filters(device):
    # Include sparse slopes, curvature, dense zero-DC contrasts and
    # random directions.  The same contrast has several time scales.
    i = torch.eye(9, device=device)
    a = torch.randint(9, (10,), device=device)
    b = (a + torch.randint(1, 9, (10,), device=device)) % 9
    slope = i[a] - i[b]
    j = torch.randint(4, (6,), device=device) + 1
    curve = i[4-j] + i[4+j] - 2*i[4]
    mask = torch.rand(40, 9, device=device).argsort(-1) < 3
    contrast = 3*mask.float() - 1
    noise = torch.randn(16, 9, device=device)
    noise = noise - noise.mean(-1, keepdim=True)
    return F.normalize(torch.cat([slope, curve, contrast, noise], 0),
                       dim=1).T.contiguous()


def _project(u, d, filters):
    patches = u.unfold(-1, 8*d+1, 1)[..., ::d]
    return (patches @ filters).transpose(1, 2).contiguous()


def _make_probes(u):
    t = u.shape[-1]
    bank = []
    device = u.device
    for d in _grid((t-1)//11, 12):
        filters = _filters(device)
        h = _project(u[:48], d, filters)
        idx = _indices(h.shape[-1], _cutpoints(), device)
        sample = h[..., ::max(1, h.shape[-1]//96)].transpose(0, 1).flatten(1)
        k = sample.shape[0]
        ranks = torch.randperm(k, device=device)
        pct = .018 + .964 * (ranks+.5)/k
        cut = sample.sort(-1).values.gather(1, (pct[:, None]*sample.shape[-1]).long())
        bank.append((d, filters, cut, idx))
    return bank


def _census(u, probes):
    quant, manner, location = [], [], []
    for d, filters, cut, idx in probes:
        h = _project(u, d, filters)
        quant.append(_quantiles(h, idx).flatten(1))
        h = h - cut
        mask = (h > 0).float()
        mag = h.clamp_min(0)
        n = h.shape[-1]//4
        shape = (len(u), -1, 4, n)
        bins = mask[..., :4*n].reshape(shape).mean(-1)
        mass = mag[..., :4*n].reshape(shape).mean(-1)
        ppv = mask.mean(-1)
        energy = mag.mean(-1)
        edges = torch.diff(mask, dim=-1).abs().mean(-1)
        manner.extend([ppv, energy, edges, energy/(ppv+.02),
                       bins.amax(-1)-bins.amin(-1), mass.amax(-1)])
        location.extend([bins.flatten(1), mass.flatten(1)])
    return torch.cat(quant, -1), torch.cat(manner, -1), torch.cat(location, -1)


def _instruments(z):
    # All stochastic choices end here. Random sampling is independent of
    # class label, including for inputs where examples are grouped by label.
    t, device = z.shape[-1], z.device
    s = z[torch.randperm(len(z), device=device)[:96]]
    scales = _grid((t-1)//21, 7)
    lags = [(d, _indices(t-2*d, _cutpoints(), device)) for d in _grid(t//4, 22)]
    lagidx = torch.tensor(sorted(set(range(min(t//3, 36))) |
                                 set(_grid(t//2, 52))), device=device)
    probes, vocab = [], []
    for u in [s, _unit(_diff(s))]:
        probes.append(_make_probes(u))
        vocab.append([(d, _dictionary(u, d)) for d in scales])
    return probes, vocab, lags, lagidx


def _extract(z, instruments):
    probes, vocab, lags, lagidx = instruments
    change = _unit(_diff(z))
    a, b = _traces(z)
    c = _multi_lag(z, lags)
    d, e = _spectral(z, lagidx)
    f, g = _motifs(z, vocab[0])
    h, i = _motifs(change, vocab[1])
    j, k, l = _census(z, probes[0])
    m, n, o = _census(change, probes[1])
    return (a, b, c, d, e, torch.cat([f, h], 1), torch.cat([g, i], 1),
            j, m, torch.cat([k, n], 1), torch.cat([l, o], 1), _passages(z, change))


def _training_views(z, instruments):
    out = []
    for start in range(0, len(z), 48):
        features = _extract(z[start:start+48], instruments)
        if not out:
            out = [h.new_empty((len(z), h.shape[1])) for h in features]
        for dest, h in zip(out, features):
            dest[start:start+len(h)] = h
    return out


# Whiten each coordinate robustly.  The direct waveform also supplies
# one view which preserves the native relative sizes of its excursions.
def _center(raw, direct):
    scale, mean = torch.std_mean(raw, dim=0, correction=0)
    if direct:
        scale = _rms(scale)
    scale = scale.clamp_min(2.e-5)
    h = ((raw-mean) / scale * .6).asinh()
    correction = h.mean(0)
    size = ((h-correction).square().sum()/len(h) + 1.e-4).rsqrt()
    return (h-correction)*size, (mean, scale, correction, size)


def _coordinates(raw, adjust):
    mean, scale, correction, size = adjust
    return (((raw-mean)/scale*.6).asinh()-correction)*size


def _focus(x, xx, targets, tr):
    # Estimate repeatability of each coordinate.  The residual variance
    # across replicates, compared with variance across the population,
    # estimates the nuisance fraction of a coordinate.  Shrink towards a
    # flat metric when the number of available replicates is small.
    n = len(tr) if tr is not None else len(targets)
    if n <= targets.shape[1]:
        return x.new_ones(x.shape[-1])
    if tr is not None:
        mask = x.new_zeros(len(x))
        mask[tr] = 1.
        power = mask @ xx
        labels = mask[:, None] * targets
    else:
        power = xx.sum(0)
        labels = targets
    total = labels.T @ x
    counts = labels.sum(0).clamp_min(1.)
    residuals = power - (total.square() / counts[:, None]).sum(0)
    scatter = power - total.sum(0).square()/n
    freedom = n-targets.shape[1]
    prior = .008 * scatter.mean().clamp_min(1.e-8)
    frac = (residuals.clamp_min(0) * ((n-1)/freedom) + prior) / (scatter.clamp_min(0) + prior)
    shrink = .14 + 3./freedom
    w = ((1.+shrink)/(frac+shrink)).square().clamp(.24, 28.)
    return w / w.mean()


def _geometry(x, w):
    # A partial normalization keeps radius information while limiting
    # the influence of outlying points, particularly for small samples.
    gram = (x*w) @ x.T
    mult = (.24 + .76*gram.diagonal()).rsqrt()
    gram = (gram*mult[:, None])*mult
    return gram, (w, mult, gram.diagonal().clone())


def _query_geometry(q, x, geometry):
    w, mult, norm = geometry
    u = q*w
    qq = (u*q).sum(1)
    shrink = (.24 + .76*qq).rsqrt()
    cross = ((u@x.T)*shrink[:, None])*mult
    return cross, qq*shrink.square(), norm


def _basis(k, a, b):
    d = (a[:, None]+b-2*k).clamp_min(0.)
    local = .18*k + .82*torch.exp(-.91*d)
    return torch.stack([k + .8, local + .8], 0), d


def _estimate(k, targets):
    diag = k.diagonal()
    candidates, _ = _basis(k, diag, diag)
    candidates[0].diagonal().add_(.24)
    candidates[1].diagonal().add_(.059)
    rhs = targets.unsqueeze(0).expand(2, -1, -1).contiguous()
    return torch.linalg.solve_ex(candidates, rhs)[0]


def _scores(k, a, b, targets, coef):
    # Add a neighborhood estimate whose radius is specific to the query.
    features, dist = _basis(k, a, b)
    r = dist.topk(min(dist.shape[1], 8), dim=1, largest=False).values
    bandwidth = .093*r[:, :1] + .16*(r[:, -1:] - r[:, :1]) + .002
    neighbors = torch.softmax(-dist/bandwidth, 1) @ targets
    regressions = features @ coef
    return torch.cat([regressions, neighbors[None]], 0)


def _folds(y, targets):
    # A singleton is always a training reference, never a validation case.
    n = len(y)
    count = 5 if n < 220 else 3
    order = (y.float() + torch.rand(n, device=y.device)*.9).argsort()
    split = torch.empty_like(y)
    split[order] = torch.arange(n, device=y.device) % count
    split[targets.sum(0)[y] < 2] = -1
    out = []
    for k in range(count):
        train = (split != k).nonzero().flatten()
        valid = (split == k).nonzero().flatten()
        if len(valid) > 0:
            out.append((train, valid, targets[train]))
    return out


def _heldout_scores(x, targets, groups):
    # Refit even the diagonal metric without the held-out labels.
    xx = x.square()
    base, _ = _geometry(x, x.new_ones(x.shape[1]))
    pieces = []
    for tr, val, labels in groups:
        w = _focus(x, xx, targets, tr)
        focused, _ = _geometry(x, w)
        preds = []
        for k in [base, focused]:
            diag = k.diagonal()
            selected = k.index_select(1, tr)
            coef = _estimate(selected.index_select(0, tr), labels)
            preds.append(_scores(selected.index_select(0, val), diag[val],
                                 diag[tr], labels, coef))
        pieces.append(torch.cat(preds, 0))
    return torch.cat(pieces, 1)


def _relative(raw, scale):
    return ((raw-raw.mean(-1, keepdim=True)) / scale[:, None, None]).clamp(-2.8, 2.8)


def _blend(raw, scale, temperature, weight):
    normalized = _relative(raw, scale)
    probability = torch.softmax(normalized*temperature[:, None, None], -1)
    mixed = .54*normalized + .46*probability
    return (mixed*weight[:, None, None]).sum(0)


def _calibrate(raw, correct):
    # Compare methods on held-out classification and calibrated log loss.
    # An explicit grid is enough for a single temperature per method.
    n, c = len(correct), raw.shape[-1]
    scales = (raw.amax(-1)-raw.mean(-1)).mean(-1).clamp_min(.014)
    relative = _relative(raw, scales)
    target = correct[None, :, None].expand(len(raw), -1, -1)
    true = relative.gather(2, target).squeeze(-1)
    acc = (relative.argmax(-1) == correct).float().mean(1)
    chance = math.log(max(2, c))
    grid = raw.new_tensor([.36, .63, 1., 1.68, 2.8, 5., 9.])*math.sqrt(chance)
    losses = []
    for t in grid.unbind():
        loss = (relative*t).logsumexp(-1) - true*t
        losses.append(loss.clamp_max(chance+3.).mean(-1))
    ce, best = torch.stack(losses, -1).min(-1)
    temperature = grid[best]
    gap = relative.amax(-1)-true
    close = torch.exp(-gap * (1.+math.sqrt(chance))).mean(-1)
    utility = .56*acc + .21*close + .23*(1.-ce/chance)
    evidence = min(29., 4.+1.21*math.sqrt(n))
    weights = torch.softmax(utility*evidence, 0)
    return scales, temperature, weights


def _first_fit(x, y):
    z = _standard(x)
    targets = F.one_hot(y).float()
    groups = _folds(y, targets)
    instruments = _instruments(z)
    views = _training_views(z, instruments)
    prepared, cv = [], []
    for j in range(len(views)):
        train, adjust = _center(views[j], j == 0)
        views[j] = None
        prepared.append((train, adjust))
        if groups:
            cv.append(_heldout_scores(train, targets, groups))
    if groups:
        correct = torch.cat([y[val] for _, val, _ in groups])
        calibration = _calibrate(torch.cat(cv, 0), correct)
    else:
        m = len(views)*6
        calibration = (z.new_full((m,), .35), z.new_full((m,), 2.5),
                       z.new_full((m,), 1./m))
    scales, temperature, weights = calibration
    contribution = weights.reshape(-1, 2, 3).sum(-1)
    summary = z.new_zeros((len(z), len(z)))
    models = []
    for j, (train, adjust) in enumerate(prepared):
        w = _focus(train, train.square(), targets, None)
        pair = []
        for h, metric in enumerate([torch.ones_like(w), w]):
            gram, geometry = _geometry(train, metric)
            summary.add_(contribution[j, h]*gram)
            pair.append((geometry, _estimate(gram, targets)))
        models.append((train, adjust, pair))
    # Average *geometries* as well as individual decisions.  One regularized
    # regression can then exploit complementarity between different views.
    common_weight = weights.reshape(-1, 3).sum(0)
    common_scale = (weights*scales).reshape(-1, 3).sum(0)/common_weight.clamp_min(1.e-8)
    common_temp = (weights*temperature).reshape(-1, 3).sum(0)/common_weight.clamp_min(1.e-8)
    joint = (_estimate(summary, targets), common_scale, common_temp, common_weight)
    return instruments, models, targets, calibration, contribution, joint


def _batch(z, state):
    instruments, models, targets, calibration, contribution, joint = state
    views = _extract(z, instruments)
    all_scores = []
    common = z.new_zeros((len(z), len(targets)))
    qnorm = z.new_zeros(len(z))
    tnorm = z.new_zeros(len(targets))
    for j, (train, adjust, pair) in enumerate(models):
        query = _coordinates(views[j], adjust)
        for h, (geometry, coef) in enumerate(pair):
            k, a, b = _query_geometry(query, train, geometry)
            all_scores.append(_scores(k, a, b, targets, coef))
            u = contribution[j, h]
            common.add_(k*u)
            qnorm.add_(a*u)
            tnorm.add_(b*u)
    various = _blend(torch.cat(all_scores, 0), *calibration)
    coef, scale, temp, weight = joint
    united = _blend(_scores(common, qnorm, tnorm, targets, coef), scale, temp, weight)
    return .62*various + .38*united


def _first_query(q, state):
    # Fixed computational batch sizes avoid changing numerical reduction
    # paths between individual predictions and batch predictions.  Each
    # query uses only its own coordinates and the frozen training state.
    out = []
    if not len(q):
        return q.new_empty((0, state[2].shape[1]))
    for u in q.split(32):
        n = len(u)
        if n < 32:
            u = torch.cat([u, u[:1].expand(32-n, -1, -1)], 0)
        out.append(_batch(_standard(u), state)[:n])
    return torch.cat(out, 0).nan_to_num()

# For many classes and very few examples per class the within-record
# variability provides a second scale besides the across-record variance.
# Learn the precision of each coordinate by splitting each training signal
# into two intervals and measuring change. No query-dependent statistics.
def _signature(u):
    q=u.new_tensor([.002,.008,.02,.04,.08,.15,.25,.4,.5,.6,.75,.85,.92,.96,.98,.992,.998])
    def profile(x):
        a=torch.quantile(x,q,dim=1).T
        b=torch.quantile(x.abs(),q,dim=1).T
        return torch.cat([a,b],1)
    shape=[];level=[];flow=[];freq=[];texture=[]
    z=_unit(u)
    level.extend([profile(u),profile(u-u.median(-1,True).values)])
    for d in (1,2,3,5,8,13,21,34,55,89,144,233):
        a=u[:,d:]-u[:,:-d]
        b=a[:,d:]-a[:,:-d]
        level.append(profile(a))
        shape.extend([profile(_unit(a)),profile(_unit(b))])
        m=(u[:,d:]+u[:,:-d])*.5
        flow.extend([profile(a.clamp_min(0)),profile(a.clamp_max(0)),profile((m-m.mean(1,True))*a)])
        p1=a[:,d:]
        p2=a[:,:-d]
        curv=torch.atan2((p1-p2).abs()+1.e-8,(p1+p2).abs()+1.e-8)
        texture.extend([profile(curv),profile((p1*p2).sign()*(p1*p2).abs().sqrt())])
    for a in (u,_diff(u),_diff(_diff(u)),u-_smooth(u,7)):
        for k in (4,10,24,48,110):
            w=a.unfold(1,k,max(1,k//6))
            texture.extend([profile(w.std(2)),profile(w.amax(2)-w.amin(2))])
        g=torch.fft.rfft(_unit(a))
        h=torch.fft.irfft(g.abs().square(),n=u.shape[-1])/u.shape[-1]
        freq.extend([h[:,:100],F.adaptive_avg_pool1d(g.abs().log1p().unsqueeze(1),64)[:,0]])
    return [torch.cat(v,1) for v in (shape,level,flow,freq,texture)]

def fit(x,y):
    state=_first_fit(x,y)
    if len(y)>6*(int(y.max())+1) or x.shape[-1]<600:
        return state,None
    a,b=x[:,0].chunk(2,1)
    first,second,allv=map(_signature,(a,b,x[:,0]))
    family=[]
    for l,r,t in zip(first,second,allv):
        center=t.median(0,True).values
        spread=(t-center).abs().mean(0,True).clamp_min(1.e-7)
        noise=(l-r).abs().mean(0,True)/spread
        w=(1+4*noise).reciprocal().clamp(.025,.97)
        w=w/w.mean()
        family.append((center,spread,w,((t-center)/spread).clamp(-5,5)))
    return state,(family,F.one_hot(y).float())

def _stable_query(q,state):
    base,param=state
    p=_first_query(q,base)
    if param is None:return p
    family,T=param
    raw=_signature(q[:,0])
    d=0.
    for (center,spread,w,t),u in zip(family,raw):
        z=((u-center)/spread).clamp(-5,5)
        dis=torch.cdist(z*w,t*w,p=1)/t.shape[1]
        d=d+(dis+.015).log()
    near=(-d*2.9).softmax(1)@T
    p=p-p.mean(1,True)
    return .50*(p/p.norm(dim=1,keepdim=True).clamp_min(1.e-6))+.50*F.normalize(near,dim=1)

def predict(q,state):
    if state[1] is None:return _stable_query(q,state)
    return torch.cat([_stable_query(i,state) for i in q.split(1)])
