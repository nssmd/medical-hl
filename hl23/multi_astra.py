import math
import torch
import torch.nn.functional as F


# Several views of a trial are allowed to disagree. For each view we fit
# regularized similarity regressions, recover all deleted-case predictions
# analytically, and combine them with a positive, prior-regularized stack.
# In particular, deciding whether the task is about a phase-locked response,
# oscillatory power, spatial coordination, or local motifs is supervised.
# All coordinate systems for the individual views are label free.

def _avg(x, k):
    return F.adaptive_avg_pool1d(x, k)


def _flat(z):
    return z.reshape(z.shape[0], -1)


def _cat(*args):
    return torch.cat([_flat(a) for a in args], dim=1)


def _dc(z, axis=-1):
    return z - z.mean(axis, keepdim=True)


def _rms(z, axis=-1):
    return z.square().mean(axis, keepdim=True).clamp_min(1.e-14).sqrt()


def _unit(z):
    z = _dc(z)
    return z / _rms(z)


def _log(z):
    return z.clamp_min(1.e-12).log()


def _triu(z, margin=0):
    i = torch.triu_indices(z.shape[-2], z.shape[-1], offset=margin, device=z.device)
    return z[..., i[0], i[1]]


def _corr(z):
    u = _unit(z)
    return _triu(u @ u.mT / z.shape[-1], 1)


def _smooth(z, k):
    h = max(1, int(k) // 2)
    return F.avg_pool1d(z, 2*h+1, stride=1, padding=h, count_include_pad=False)


def _stats(x):
    # Robust lower, central and upper moments of the empirical distribution.
    s = x.sort(-1).values
    pts = [int(f * (x.shape[-1]-1)) for f in (.015, .1, .25, .5, .75, .9, .985)]
    m = x.mean(-1, True)
    r = _rms(x-m)
    return _cat(s[..., pts], m, r, _log(r), (x-m).abs().mean(-1),
                _rms((x-m).abs().sqrt()), s[..., :1], s[..., -1:])


def _saveview(out, prior, x, radial=.45, normalize=1.):
    if x.numel():
        out.append((prior, _flat(x), radial, normalize))


def _invroot(z, shrink):
    d, u = torch.linalg.eigh(z.double())
    d = (d.clamp_min(0) + shrink*d.mean(-1, True).clamp_min(1.e-10)).rsqrt()
    return ((u * d.unsqueeze(-2)) @ u.mT).float()


def _erp(x, out, bank, learn, weight):
    # Smooth event-related traces, in both sensor and noise coordinates.
    n, d, t = x.shape
    fast = t < 150
    many = d >= 32
    u = _avg(x, min(48, t)) if t > 72 else x
    v = _dc(u)
    if learn:
        a = v.permute(1, 0, 2).reshape(d, -1)
        b = v.flatten(0, 1)
        bank['spatial'] = _invroot(a @ a.mT / a.shape[-1], .03 if fast else .065)
        bank['temporal'] = _invroot(b.mT @ b / b.shape[0], .08)
    W = bank['spatial']
    y = W @ v
    sz = 12 if fast else 6
    _saveview(out, weight*.83, _avg(u, sz), .15, .45)
    _saveview(out, weight*.8, _avg(v, sz), .15, .55)
    _saveview(out, weight*.68, _avg(y, sz), .1, .2)
    _saveview(out, weight*.72, y @ bank['temporal'], .1, .1)
    _saveview(out, weight*.45, _unit(_avg(u, sz*2)), .24)
    _saveview(out, weight*.36, _cat(u.mean(-1), u[..., -6:].mean(-1),
                                   u[..., -10:].mean(-1)-u[..., :10].mean(-1)), .25)
    if fast:
        # Short recordings: the DC reference and last few samples have
        # disproportionately large effects on uncertainty.
        chop = v.shape[-1]//2
        _saveview(out, .68*weight, _avg(y[..., chop:], 8), .1, .25)
        _saveview(out, .58*weight, _avg(_dc(y[..., chop:]), 8), .12, .25)
        _saveview(out, .58*weight, _avg(_dc(v, 1), 14), .12, .15)
        _saveview(out, .42*weight, _avg(u, 24), .12, .6)
        if d > 1:
            _saveview(out, .35*weight, _avg(u[:, 1:]-u[:, :-1], 15), .12, .4)
    elif not many:
        # For low channel counts, allow a compact subset or even a single
        # sensor to carry the predictive slow component.
        for j in range(d):
            q = u[:, j:j+1]
            _saveview(out, weight*1.9/d, _avg(q, 7), .27)
            _saveview(out, weight*1.3/d, _avg(_dc(q), 7), .25)
        _saveview(out, weight*.45, _avg(W @ u, 8), .2, .2)
        _saveview(out, weight*.42, _avg(u, 25), .22)
        _saveview(out, weight*.34, _avg(_dc(u, 1), 7), .22)


def _filterbank(x, spans):
    # Simultaneously accumulate full-trial cross-spectra and local energies.
    # Complex products are implemented in real arithmetic. Frequencies are
    # specified in cycles per trial, without assuming a clock in metadata.
    n, d, t = x.shape
    step = max(2, t // 8)
    width = min(t, 3 * step)
    f = torch.arange(t//2+1, device=x.device, dtype=x.dtype)
    g = torch.arange(width//2+1, device=x.device, dtype=x.dtype)*t/width
    h = torch.hann_window(width, device=x.device)
    taper = torch.hann_window(t, device=x.device).pow(.18)
    masks = []
    local = []
    for a, b in spans:
        edge = min(5., max(.7, (b-a)*.12))
        m = ((f-a)/edge+.5).clamp(0,1)*((b-f)/edge+.5).clamp(0,1)
        masks.append((m / m.sum().clamp_min(.1)).sqrt())
        edge = max(3., edge)
        m = ((g-a)/edge+.5).clamp(0,1)*((b-g)/edge+.5).clamp(0,1)*(g>0)
        local.append(m / m.sum().clamp_min(.1))
    masks = torch.stack(masks)
    local = torch.stack(local).mT.contiguous()
    covs, pieces = [], []
    for chunk in x.split(18):
        x0 = _dc(chunk)
        z = torch.fft.rfft(x0*taper, norm='ortho')
        z = torch.view_as_real(z)
        terms = []
        for j, (a,b) in enumerate(spans):
            l = max(1,int(a)-5)
            r = min(z.shape[2],int(b)+6)
            s = (z[:,:,l:r]*masks[j,l:r,None]).flatten(2)
            terms.append(s @ s.mT)
        covs.append(torch.stack(terms, 1))
        short = _dc(x0.unfold(-1, width, step))
        v = torch.fft.rfft(short*h, norm='ortho').abs().square()
        pieces.append(_log(v @ local))
    return torch.cat(covs), torch.cat(pieces)


def _brain(x, out, bank, learn):
    n,d,t = x.shape
    dense = t > 1700 and d>=32
    fast = t < 150
    if dense:
        spans = [(2,17),(17,37),(37,58),(58,92),(92,138),
                 (161,240),(242,358),(360,555),(560,810),
                 (25,91),(210,465)]
        groups = [(0,1,2,3,4), (4,5,6,7,8), (9,10)]
        strength = 1.
    elif fast:
        spans = [(1,4),(4,7),(7,12),(12,18),(18,25),(4,15)]
        groups = [(0,1,2,3,4)]
        strength = .30
    else:
        spans = [(1,7),(7,19),(19,31),(31,46),(46,68),(68,112),(112,152),(152,235)]
        groups = [(0,1,2,3,4,5,6,7)]
        strength = .21
    C, lp = _filterbank(x, spans)
    V = C.diagonal(dim1=-2, dim2=-1).clamp_min(1.e-9)
    E = _log(V)
    R = V.rsqrt()
    cor = (C * R.unsqueeze(-1)) * R.unsqueeze(-2)
    if learn:
        # Trial-normalized reference prevents a small number of artefacts
        # from setting the tangent coordinate system of the entire bank.
        norm = V.mean(-1,True).unsqueeze(-1)
        ref = (C/norm).mean(0)
        bank['basis'] = _invroot(ref, .045)
    W = bank['basis']
    canon = W @ C @ W.mT
    diag = canon.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-10)
    sc = diag.mean(-1, True).unsqueeze(-1)
    M = canon / sc
    # Rational approximation of the matrix log, bounded on both sides.
    # It is stable even for narrow, rank-deficient frequency bands.
    eye = torch.eye(d, device=x.device)
    if dense:
        # Off-diagonals of a regularized correlation in common coordinates
        # are very cheap for large montages.
        v = (M.diagonal(dim1=-2,dim2=-1) + .7).rsqrt()
        tangent = _triu(M*v.unsqueeze(-1)*v.unsqueeze(-2))
    else:
        tang = torch.linalg.inv_ex(M+eye)[0]
        tangent = _triu(eye-2*tang)
    for tag in groups:
        indices = list(tag)
        p = E[:,indices]
        e = lp[:,:,:,indices]
        a = _dc(p)
        _saveview(out, .78*strength, p, .28)
        _saveview(out, .95*strength, a, .24)
        _saveview(out, .63*strength, _dc(p,1), .25)
        _saveview(out, .83*strength, _dc(_log(diag[:,indices])), .23)
        _saveview(out, .72*strength, _triu(cor[:,indices],1), .27,.55)
        _saveview(out, 1.07*strength, tangent[:,indices], .24,.42)
        _saveview(out, .87*strength, _dc(e.mean(2),1), .23)
        _saveview(out, .52*strength, _dc(e,2), .28)
    if dense:
        # Spatial and spectral contrasts cancel unknown recording gain.
        _saveview(out, 1.5, _dc(_dc(E[:,:9],1)), .19)
        _saveview(out, 1.2, _dc(E[:,:9]), .19)
        _saveview(out, .86, _dc(E[:,:8]-E[:,8:9]), .2)
        _saveview(out, .7, _dc(_dc(lp.mean(2),-1),1), .2)
        for j in range(len(spans)):
            _saveview(out, .33, _dc(E[:,j]), .24)
            _saveview(out, .23, tangent[:,j], .22, .42)
        # Common-average referenced powers and trial-wise changes.
        B = C - C.mean(-1, True)
        ca = _log(_dc(B,-2).diagonal(dim1=-2,dim2=-1))
        _saveview(out, .84, _dc(ca), .23)
        _saveview(out, .81, _dc(_dc(ca),1), .23)
        _saveview(out, .4, _dc(lp[:,:,-2:].mean(2) - lp[:,:,:2].mean(2),1), .23)
        _saveview(out, .63, _dc(lp[:,:,1:-1].mean(2),1), .18)
    elif fast:
        _saveview(out, .35, _corr(_dc(x,1)), .32)
        _saveview(out, .40, _corr(bank['spatial'] @ x), .32)
        _saveview(out, .28, _dc(_log(diag[:, :4]), 1), .25)
    else:
        _saveview(out, .28, _stats(x), .3)
        _saveview(out, .18, _cat(_corr(x),_corr(x.diff(dim=-1))), .39)
    if dense:
        return C


def _spatial_features(cov, projections):
    a = projections.mT @ cov
    projected = _log((a*projections.mT).sum(-1))
    pairs = projected[:,:,:4] - projected[:,:,4:].flip(-1)
    direct = _dc(_log(cov.diagonal(dim1=-2,dim2=-1)))
    contrasts = _dc(direct[:,:9],1)
    return [_flat(projected), _flat(pairs), _flat(direct), _flat(contrasts)]


def _spatial_model(cov, y):
    # Estimate common spatial patterns in each band. A small shrinkage
    # term in the denominator limits solutions that only exploit noise.
    ref = cov.mean(0)
    delta = (cov*(y[:,1]-y[:,0])[:,None,None,None]).mean(0)
    w = _invroot(ref,.063)
    vals, vectors = torch.linalg.eigh(w @ delta @ w.mT)
    basis = w @ torch.cat((vectors[:,:,:4], vectors[:,:,-4:]), -1)
    center = y.mean(0,True)
    models = []
    for features in _spatial_features(cov,basis):
        m = features.mean(0,True)
        scale = _rms(features-m,0).clamp_min(.015)
        z = ((features-m)/scale).clamp(-4.,4.)
        # Softly emphasize high-effect coordinates. Both the filters
        # and this screen are always estimated inside the validation fold.
        effect = ((y[:,1]-y[:,0]) @ z)/math.sqrt(y.shape[0])
        gain = .065 + torch.sigmoid(1.35*(effect.abs()-2.65))
        gain = gain/gain.norm().clamp_min(.01)
        a = z*gain
        coef = torch.linalg.solve_ex(a @ a.mT + .89*torch.eye(y.shape[0],device=y.device),y-center)[0]
        models.append((m,scale,gain[:,None]*(a.mT @ coef)))
    return basis, models


def _spatial_predict(cov,model):
    basis, models = model
    terms = []
    for x,(m,s,coef) in zip(_spatial_features(cov,basis),models):
        terms.append(((x-m)/s).clamp(-4.,4.) @ coef)
    return torch.stack(terms)


def _crossfit(cov, y):
    n = y.shape[0]
    folds = torch.empty(n,dtype=torch.long,device=y.device)
    for j in range(2):
        rows = (y[:,j]>0).nonzero().flatten()
        perm = torch.randperm(rows.numel(),device=y.device)
        folds[rows] = perm % 5
    predictions = cov.new_zeros((4,n,2))
    # Each prediction uses only filters and discriminants fitted on the
    # other four folds. The final filter gets the complete training split.
    for j in range(5):
        model = _spatial_model(cov[folds!=j],y[folds!=j])
        predictions[:,folds==j] = _spatial_predict(cov[folds==j],model)
    predictions = predictions + (y.sum(0,True)-y)/(n-1)
    return predictions, _spatial_model(cov,y)


def _period(x):
    # Correlation descriptors on the original and differentiated signals.
    z = _unit(x)
    t = z.shape[-1]
    P = torch.fft.rfft(z, n=2*t, norm='ortho').abs().square()
    a = torch.fft.irfft(P, n=2*t)[..., :t//2]*2
    lo = max(1,t//21)
    region = a[..., lo:]
    v, i = region.max(-1)
    return _cat(_avg(a, min(t//2,36)), region.amin(-1), v, i.float(),
                region.abs().mean(-1), region.square().mean(-1))


def _spectrum(x, out, wt):
    t = x.shape[-1]
    h = torch.hann_window(t, device=x.device)
    s = torch.fft.rfft(_dc(x)*h, norm='ortho').abs()[...,1:]
    L = s.shape[-1]
    p = s.square()
    q = p / p.sum(-1, True).clamp_min(1.e-10)
    i = torch.arange(1, L+1, device=x.device).float()
    stats = [_cat((q*i).sum(-1), (q*i.square()).sum(-1),
                  -(q*_log(q)).sum(-1), q.amax(-1), q.argmax(-1).float())]
    levels = []
    start = 0
    while start < L:
        stop = min(L, start*2+3)
        r = p[...,start:stop]
        levels.append(r.mean(-1))
        ratio = r/r.sum(-1,True).clamp_min(1.e-10)
        stats.append(_cat(-(ratio*_log(ratio)).sum(-1), ratio.amax(-1), (ratio*i[start:stop]).sum(-1)))
        start = stop
    level = _log(torch.stack(levels,-1))
    _saveview(out, wt*.79, level, .67)
    _saveview(out, wt*.83, _dc(level), .67)
    _saveview(out, wt*.59, _cat(*stats), .6)
    _saveview(out, wt*.85, _log(_avg(s, min(32,L))), .67)
    _saveview(out, wt*.6, _cat(_avg(q.sqrt(),min(55,L)), q[...,:min(36,L)].sqrt()), .62, .5)
    _saveview(out, wt*.58, _cat(_period(x),_period(x.diff(dim=-1))), .6)


def _multiscale(x, out, wt):
    t = x.shape[-1]
    _saveview(out, .75*wt, _stats(x), .62)
    _saveview(out, .52*wt, _stats(_unit(x)), .62)
    _saveview(out, .46*wt, _cat(_corr(x),_corr(x.diff(dim=-1))), .63)
    sizes = []
    shapes = []
    transients = []
    k = 1
    while 5*k < t:
        # Nonoverlapping subintervals, pooled over all relative phases.
        base = _smooth(x,k) if k>2 else x
        a = base[:,:,k:] - base[:,:,:-k]
        b = a[:,:,k:] - a[:,:,:-k]
        for u in (a,b):
            v = _rms(u)
            sizes.append(_cat(_log(v), _log(u.abs().mean(-1)), v))
            z = u / v
            shapes.append(_cat(z.abs().mean(-1), z.abs().amax(-1),
                               z.clamp(-7,7).pow(3).mean(-1),
                               (z.abs()-.65).clamp(0,.9).mean(-1)))
        pieces = _avg(a.abs(), 12)
        transients.append(_stats(pieces))
        k *= 2
    _saveview(out, .97*wt, _cat(*sizes), .66)
    _saveview(out, .72*wt, _cat(*shapes), .6)
    _saveview(out, .69*wt, _cat(*transients), .62)
    _saveview(out, .54*wt, _cat(_avg(x,8), _avg(x.diff(dim=-1).abs(), 8)), .67)


def _motifs(x, out, wt):
    # Pool signed responses of compact, offset-free spatiotemporal
    # stencils. First-order excursions, subthreshold activity and the
    # location and length of excursions give separate evidence.
    n,d,t = x.shape
    bursts, occupancy, where = [], [], []
    u = torch.arange(96, device=x.device, dtype=x.dtype)[:,None]+1
    v = torch.arange(d,device=x.device,dtype=x.dtype)[None,:]+1
    for j,k in enumerate((1,2,3,5,8,13,21,34)):
        if 5*k >= t:
            break
        w = torch.sin(3.53*u*v + j*2.32)
        b = torch.cos(5.21*(u+2)*(v+1)+j*1.27)
        a = w @ x
        c = b @ x
        l = a[:,:,k:]-a[:,:,:-k]
        r = c[:,:,k:]-c[:,:,:-k]
        z = torch.cat((l[:,:,k:] + r[:,:,:-k],
                       l[:,:,k:] - l[:,:,:-k],l[:,:,k:]), 1)
        e = _rms(z)
        p = z/e
        mu = p.clamp(0,4)
        bursts.append(_cat(e, z.amax(-1),z.amin(-1), p.amax(-1), p.amin(-1)))
        occupancy.append(_cat(mu.mean(-1), (p-.65).clamp(0,1).mean(-1),
                              (-p-.65).clamp(0,1).mean(-1),
                              (p*3+.5).clamp(0,1).mean(-1)))
        where.append(_cat(_avg(mu,3), (mu[:,:,1:]-mu[:,:,:-1]).abs().mean(-1)))
    _saveview(out, wt, _cat(*bursts),.62)
    _saveview(out, wt, _cat(*occupancy),.65)
    _saveview(out, wt*.55, _cat(*where),.68)


def _motion(x, out):
    # Rotation invariants of the multiaxis trajectory.
    vel = F.pad(x.diff(dim=-1), (1,0))
    acc = F.pad(vel.diff(dim=-1), (1,0))
    invariants = torch.cat((_rms(x,1),_rms(_dc(x),1),_rms(vel,1),_rms(acc,1),
                            (vel*x).sum(1,True), (vel*acc).sum(1,True)), 1)
    _spectrum(x,out,1.)
    _multiscale(x,out,1.)
    _spectrum(invariants[:,:4],out,.83)
    _multiscale(invariants,out,.77)
    _motifs(x,out,1.75)
    _motifs(_unit(torch.cat((x,invariants[:,:4]),1)),out,1.3)
    _saveview(out, .72, _cat(_avg(_unit(x),22),_avg(_unit(invariants),22)),.75)


def _sounds(x, out):
    # For a bank of synchronous features, characterize dynamics of the
    # envelope, its periodicities and cross-channel texture independently.
    r = _rms(x,1)
    m = x.mean(1,True)
    dens = _rms(x.diff(dim=1),1)
    env = torch.cat((r,m,dens,x.amax(1, True),x.amin(1, True)),1)
    _saveview(out, 1.25, _stats(x), .54)
    _saveview(out, .91, _stats(x.diff(dim=-1)), .6)
    _saveview(out, 1., _corr(x), .62)
    _saveview(out, .73, _cat(_corr(x.diff(dim=-1)),_corr(x.diff(dim=1))),.53)
    _saveview(out, .88, _period(x), .53)
    _saveview(out, .73, _stats(_dc(x,1)), .53)
    _saveview(out, .98, _stats(_unit(x)), .55)
    for z in (x, _dc(x,1)):
        broad = []
        for k in (1,3,7,15,30,60):
            v = _smooth(z,k) if k>1 else z
            a = v[...,k:]-v[...,:-k]
            b = a[...,k:]-a[...,:-k]
            broad.append(_cat(_rms(a),_rms(b), a.abs().mean(-1),
                              a.abs().amax(-1), _rms(a)/_rms(z)))
        _saveview(out, 1., _cat(*broad), .51)
    # Channel groups preserve correlations among adjacent frequency bins.
    pooled = _avg(x.transpose(1,2), 10).transpose(1,2)
    _multiscale(env,out,.74)
    _spectrum(env,out,.69)
    _spectrum(pooled,out,.58)
    _motifs(pooled,out,.67)


def _peaks(x, fs):
    # Use sharp, locally prominent changes across leads to estimate beat
    # locations. For uncertain detections, taper the template contribution.
    n,d,t = x.shape
    base = x - _smooth(x, int(fs*.36))
    u = _unit(base)
    energy = _smooth(F.pad((u.diff(dim=-1)).abs(),(1,0)).mean(1,True), int(fs*.045))
    v = energy[:,0]
    h = int(.22*fs)
    large = F.max_pool1d(energy,2*h+1,1,h)[:,0]
    med = v.median(-1,True).values
    bound = (v.amax(-1, True)-med).clamp_min(1.e-6)
    w = ((v-med-.16*bound)/(.28*bound)).clamp(0,1)
    cand = torch.where((v==large)&(w>.06),w,0.)
    # Sort chronologically with missing peaks at the right.
    count = min(t, int(3.2*t/fs)+2)
    positions = torch.arange(t, device=x.device)
    centers = torch.where(cand>0, positions, t).sort(dim=-1).values[:,:count]
    on = (centers < t).float()
    centers = centers.clamp_max(t-1)
    amplitudes = cand.gather(1,centers)*on
    dt = centers.diff(dim=-1).float()/fs
    good = on[:,1:]
    rr = (dt*good).sum(1)/good.sum(1).clamp_min(1)
    std = ((dt-rr[:,None]).square()*good).sum(1)/good.sum(1).clamp_min(1)
    rmssd = (dt.diff(dim=-1).square()*good[:,1:]).sum(1)/good[:,1:].sum(1).clamp_min(1)
    rate = _cat(on.sum(1), amplitudes.sum(1), rr, std.sqrt(), rmssd.sqrt(),
                v.amax(-1,True), med, bound, _rms(v))
    radius = int(.225*fs)
    idx = torch.arange(-radius,radius+1,device=x.device)
    loc = (centers[:,:,None] + idx).clamp(0,t-1)
    segments = base.gather(2, loc.flatten(1)[:,None].expand(-1,d,-1)).reshape(n,d,count,-1)
    weights = amplitudes[:,None,:,None]
    template = (segments*weights).sum(2)/weights.sum(2).clamp_min(1)
    gain = (template[:,:,None]*segments).sum(-1,True)/(template.square().sum(-1,True)[:,:,None]+1.e-6)
    fitted = template[:,:,None]*gain.clamp(.35,1.65)*weights
    # Only the nearest detection contributes. No scatter reductions.
    dist = positions[None,None,:] - centers[:,:,None]
    cost = dist.abs() + (on==0).long()[:,:,None]*t
    nearest = cost.argmin(1,True)
    shift = dist.gather(1,nearest)
    idx2 = (nearest*(2*radius+1)+(shift+radius).clamp(0,2*radius))
    own = fitted.flatten(2).gather(2,idx2.expand(-1,d,-1))
    taper = ((radius-shift.abs()).float()/(.09*fs)).clamp(0,1)
    residual = base - own*taper
    blank = (cost.amin(1,True).float()/(.065*fs)).clamp(0,1).square()
    trend = _cat(_rms(residual)/_rms(base),_rms(template)/_rms(base),
                 _rms(base)/_rms(x),_rms(x.diff(dim=-1))/_rms(base))
    return base, residual, base*blank, rate, trend


def _flutter(x, fs):
    # Frequency and organization of rapid atrial oscillations. Use broad
    # and narrow spectral estimates with independent lead normalization.
    t = x.shape[-1]
    window = torch.hann_window(t, device=x.device)
    a = torch.fft.rfft(_dc(x)*window, n=t*2, norm='ortho').abs().square()
    f = torch.arange(a.shape[-1], device=x.device, dtype=x.dtype)*fs/(2*t)
    i = int(3*2*t/fs)
    j = int(10*2*t/fs)+1
    spectrum = _smooth(a, 5)[...,i:j]
    p = spectrum / spectrum.sum(-1,True).clamp_min(1.e-8)
    peak = p.amax(-1)
    index = f[i:j]
    mean = (p*index).sum(-1)
    center = index[p.argmax(-1)]
    power = (p.pow(3)*index).sum(-1)/p.pow(3).sum(-1).clamp_min(1.e-9)
    entropy = -(p*_log(p)).sum(-1)
    lo = (p*(index<=5.5)).sum(-1)
    hi = (p*(index>=7)).sum(-1)
    features = torch.stack([mean,center,power,lo,hi,peak,entropy],1)
    return _cat(features, features.mean(-1)), _cat(_avg(p.sqrt(),15),_avg(p.mean(1,True).sqrt(),15))


def _ecg(x, out):
    n,d,t = x.shape
    short = t<1200
    fs = t/(5 if short else 10)
    base, residual, blanked, rate, trend = _peaks(x,fs)
    _saveview(out, .78, rate, .65)
    _saveview(out, .98, trend, .6)
    _saveview(out, .73, _cat(rate,trend), .6)
    _spectrum(x,out,.64 if short else 1.)
    _multiscale(x,out,.61 if short else 1.)
    _multiscale(residual,out,.4 if short else .88)
    # Comparison of spectral shapes above and below the beat rate.
    noise = []
    for signal in (x,base,residual):
        a = torch.fft.rfft(signal, norm='ortho').abs()[...,1:]
        bands = []
        start = 0
        for hz in (.5,1.5,3,5,8,12,18,27,42,60,100,140):
            end = min(a.shape[-1], int(hz*t/fs))
            if end > start:
                bands.append(_log(a[...,start:end].square().mean(-1)))
            start = end
        b = torch.stack(bands,-1)
        noise.append(_cat(_dc(b),_dc(b).mean(1),b.diff(dim=-1)))
    _saveview(out,.97,_cat(*noise),.62)
    if short:
        org, pattern = [], []
        for signal in (residual,blanked,base):
            a,b = _flutter(signal,fs)
            org.append(a)
            pattern.append(b)
        # A trimmed second estimate reduces the influence of ventricular
        # complexes even when peak timing is unreliable.
        u = _unit(base).clamp(-.9,.9)
        a,b = _flutter(u,fs)
        _saveview(out,1.55,_cat(*org,a),.47)
        _saveview(out,1.21,_cat(*pattern,b),.63)
        _saveview(out,.95,org[0],.5)
        _saveview(out,.72,pattern[0],.65)
        lo = _flutter(residual[...,:t//2],fs)[0]
        hi = _flutter(residual[...,t//2:],fs)[0]
        _saveview(out,.7,_cat(lo,hi,hi-lo),.57)
    else:
        # Multi-lead motion: measure shared contamination and the
        # distribution of local high-frequency power along the trial.
        z = _unit(x)
        _multiscale(_dc(z,1),out,.6)
        local = []
        for y in (z, _dc(z,1), _unit(residual)):
            for u in (y, y.diff(dim=-1), _smooth(y,25)):
                r = _avg(u.square(),50).sqrt()
                local.append(_cat(_stats(r),_period(r)))
        _saveview(out,1.05,_cat(*local),.69)
        _saveview(out,.95,_cat(_corr(z),_corr(residual),_corr(base),_corr(_smooth(z,30))),.65)


def _views(x, bank, learn):
    # Broad structural regimes. Low-dimensional fast movement, small
    # multi-lead physiological samples, dense frames and aligned trials.
    d,t = x.shape[1:]
    k = bank['k']
    small = k>=3 and d<=5 and t>=400
    motion = k>=3 and not small
    frames = d>=40 and t<1000
    if learn:
        if motion:
            center = 0.
            scale = x.square().mean().sqrt().clamp_min(1.e-6)
        else:
            center = x.mean(-1,True).median(0,True).values
            scale = _rms(x-center).median(0,True).values
            floor = (x-center).abs().mean((0,2),keepdim=True)*.06
            scale = torch.maximum(scale,floor).clamp_min(1.e-8)
        bank['center'] = center
        bank['scale'] = scale
    u = ((x-bank['center'])/bank['scale']).clamp(-18,18)
    out = []
    evidence = None
    if small:
        _ecg(u,out)
    elif motion:
        _motion(u,out)
    elif frames:
        _sounds(u,out)
    else:
        _erp(u,out,bank,learn,.33 if d>=32 else 1.)
        cov = _brain(u,out,bank,learn)
        if cov is not None:
            v = cov.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1.e-9)
            evidence = cov / v[:,:,None,None]
    return out, evidence


def _normalize(raw, exponent, params=None):
    # Winsorized, partially studentized coordinates and a smooth radial
    # normalization. A large artefact cannot determine the entire Gram.
    x = torch.nan_to_num(raw).clamp(-1.e8,1.e8)
    if params is None:
        center = x.median(0,True).values
        mad = (x-center).abs().mean(0,True)
        height = (x-center).abs().amax(0,True)
        deviation = (mad*1.25 + .02*height).clamp_min(1.e-7)
        scale = deviation.pow(exponent)*deviation.mean().pow(1.-exponent)
        z = ((x-center)/scale).clamp(-5.,5.)
        offset = z.mean(0,True)
        norm = (z-offset).square().sum(-1).mean().sqrt().clamp_min(.001)
        params = (center,scale,offset,norm)
    else:
        center,scale,offset,norm = params
        z = ((x-center)/scale).clamp(-5.,5.)
    z = (z-offset)/norm
    z = z * (.69+.31*z.square().sum(-1,True)).rsqrt()
    return z, params


def _kernel(a,b):
    linear = a @ b.mT
    d = (a.square().sum(-1,True) + b.square().sum(-1)[None] - 2*linear).clamp_min(0)
    radial = .72*torch.exp(-.68*d) + .28*torch.exp(-1.86*d)
    return torch.stack((linear, radial))


def _dual(K,Y):
    # Solve all candidate regularizations with an unpenalized intercept.
    # P annihilates the constant vector. PRESS residual = (P y)_i/P_ii.
    n,k = Y.shape
    lam = K.new_tensor([.055,.50,4.])
    eye = torch.eye(n,device=Y.device)
    oo, co, bias = [], [], []
    for z in K.split(14):
        R = z[:,None] + lam[None,:,None,None]*eye
        A = torch.linalg.inv_ex(R.flatten(0,1))[0]
        s = A.sum(-1,True)
        c = s/s.sum(-2,True).clamp_min(1.e-7)
        b = c.mT @ Y
        alpha = A @ Y - s*b
        diag = (A.diagonal(dim1=-2,dim2=-1).unsqueeze(-1)-s*c).clamp_min(1.e-7)
        oo.append(Y-alpha/diag)
        co.append(alpha)
        bias.append(b)
    return torch.cat(oo), torch.cat(co), torch.cat(bias)


def _stack(O,Y,prior):
    # Remove the training-fold class frequency before estimating skill.
    # This is particularly important with very small, balanced classes:
    # each deletion changes the intercept in the opposite direction.
    n,k = Y.shape
    base = Y.mean(0,True)
    yc = Y-base
    magnitude = yc.square().sum(-1).mean().sqrt().clamp_min(.2)
    t = yc / magnitude
    Z = O - (Y.sum(0,True)-Y)/(n-1)
    rms = Z.square().sum(-1).mean(-1).sqrt().clamp_min(.021)
    Z = Z/rms[:,None,None]
    Z = Z.clamp(-2.3,2.3)
    fit = (Z*t).sum((-2,-1))/n
    energy = Z.square().sum((-2,-1))/n
    corr = fit/(energy+.06).sqrt()
    # Soft evidence for each view. For sparse data the prescribed view
    # mass dominates, limiting selection bias in deleted-case predictions.
    eta = min(20.,.88*math.sqrt(n)) if n>=35 else .42*math.sqrt(n)
    p = (prior.log()+eta*corr).softmax(0)
    # Estimate complementary predictive value after regularizing the
    # covariance by a diagonal prior. Keep a component of model averaging
    # to avoid a noisy change of winner between related small samples.
    cov = _flat(Z) @ _flat(Z).mT / n
    penalty = .29 if n>=35 else .9
    r = torch.linalg.solve_ex(cov+torch.diag(penalty/p), fit)[0].clamp_min(0)
    r = r/(r.sum()+1.e-7)
    frac = .55 if n>=35 else .18
    w = frac*r+(1-frac)*p
    w = w/w.sum()
    signal = (w*fit).sum()
    scale = (w @ cov @ w).clamp_min(.1)
    calibration = (signal/scale).clamp(.24,1.4) * magnitude
    return base, rms, w*calibration


def fit(x,y):
    n = x.shape[0]
    k = int(y.max().item())+1
    Y = (y[:,None]==torch.arange(k, device=x.device)[None]).float()
    if k==1 or n==1:
        return {'constant':Y.mean(0,True)}
    bank = {'k':k}
    views, evidence = _views(x,bank,True)
    basis, kernel, prior = [],[],[]
    for wt, raw, radial, exponent in views:
        z, norm = _normalize(raw,exponent)
        basis.append((z,norm))
        kernel.append(_kernel(z,z))
        for p in (1.-radial,radial):
            for p0 in (.31,.43,.26):
                prior.append(wt*p*p0)
    del views
    K = torch.cat(kernel)
    del kernel
    O, coef, intercept = _dual(K,Y)
    if evidence is not None and k==2 and n>=10:
        cross, model = _crossfit(evidence, Y)
        bank['discriminant'] = model
        O = torch.cat((O,cross))
        prior.extend([1.12,.88,1.18,1.21])
    base,rms,weight = _stack(O,Y,x.new_tensor(prior))
    bank['basis_data'] = basis
    bank['coeff'] = coef
    bank['offset'] = intercept-base
    bank['weight'] = weight
    bank['rms'] = rms
    bank['base'] = base
    return bank


def _batch(q,state):
    if 'constant' in state:
        return state['constant'].expand(q.shape[0],-1)
    views, evidence = _views(q,state,False)
    kernel = []
    for (_, raw, _, exponent), (z,norm) in zip(views,state['basis_data']):
        a,_ = _normalize(raw,exponent,norm)
        kernel.append(_kernel(a,z))
    K = torch.cat(kernel)
    score = K[:,None] @ state['coeff'].view(K.shape[0],3,K.shape[-1],-1)
    deviations = score.flatten(0,1)+state['offset']
    if 'discriminant' in state:
        deviations = torch.cat((deviations, _spatial_predict(evidence,state['discriminant'])))
    z = deviations/state['rms'][:,None,None]
    answer = state['base'] + (z.clamp(-2.3,2.3)*state['weight'][:,None,None]).sum(0)
    return torch.nan_to_num(answer)

def predict(q,state):
    # Preserve independence under shape-sensitive floating point reductions.
    if q.shape[1]>=40 and q.shape[-1]<1000:
        return torch.cat([_batch(v,state) for v in q.split(1)],0)
    return _batch(q,state)
