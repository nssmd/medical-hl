"""Independent kernels for the time course, dynamics and geometry of a record.

The sampling rate, reference electrode, gain and alignment of new recordings
are unknown. A useful invariance for one view can destroy the evidence in
another. I keep absolute levels, temporal contrasts, and self-normalized
dynamics separate until the evidence for each can be assessed on the train
split. All comparisons at inference are against frozen training references.
"""

import math
import torch
import torch.nn.functional as F


def _rms(a, dim=-1, keepdim=True):
    return a.square().mean(dim, keepdim=keepdim).clamp_min(1e-12).sqrt()


def _unit(a):
    b = a - a.mean(-1, keepdim=True)
    return b / _rms(b)


def _pool(a, width):
    if width == 1:
        return a.mean(-1, keepdim=True)
    if width == a.size(-1):
        return a
    return F.adaptive_avg_pool1d(a, width)


def _smooth(a, r):
    if r < 1:
        return a
    return F.avg_pool1d(a, 1+2*r, 1, r, count_include_pad=False)


def _channel_setup(x):
    n, d, t = x.shape
    ss, mm = torch.std_mean(x, dim=-1, correction=0)
    origin = mm.median(0).values
    within = ss.median(0).values
    spread = (mm - origin).abs().median(0).values
    scale = torch.maximum(within, spread * .15)
    floor = scale.mean().clamp_min(1e-9) * 1e-5
    scale = scale.clamp_min(floor)
    origin = origin[None, :, None]
    scale = scale[None, :, None]
    # A fixed bank of one-channel, bipolar and wider spatial contrasts.
    g = torch.Generator(device=x.device)
    g.manual_seed(934813)
    r = 168 if d <= 12 else 128
    sp = torch.randn(r, d, device=x.device, generator=g)
    idx = torch.arange(r, device=x.device)
    one = (idx[:, None] % d == torch.arange(d, device=x.device)[None]).float()
    other = torch.roll(one, shifts=d//2 or 1, dims=0)
    sp = torch.where((idx < r//3)[:, None], one, sp)
    sp = torch.where(((idx >= r//3) & (idx < r//2))[:, None], one-other, sp)
    sp = sp / sp.norm(dim=1, keepdim=True).clamp_min(1e-5)
    # Signed, zero-DC compact filters with both smooth and jagged lobes.
    base = torch.rand(r, 9, generator=g, device=x.device).argsort(1)
    h = (base < (2 + (idx % 3))[:, None]).float()
    h[::5] = h[::5].cumsum(1)
    h[1::5] = torch.cos((1 + idx[1::5, None] % 5) *
                        (torch.arange(9, device=x.device)[None]+.5) * (math.pi/9))
    h -= h.mean(1, keepdim=True)
    h /= h.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return {'origin': origin, 'scale': scale, 'proj': sp, 'h': h[:, None]}


def _event_rows(x, amount, put):
    # A pulse can move through the observation window. Derivative energy
    # locates its flank even when voltage polarity changes across leads.
    # We also measure periodicity without committing to the peak detector.
    n, d, t = x.shape
    step = max(1, round(t/580))
    a = _smooth(x, max(0, t//2000))
    delta = F.pad((a[:, :, step:] - a[:, :, :-step]).abs(), (step//2, step-step//2))
    z = delta / (_rms(delta) + .001)
    env = _smooth(z.clamp_max(10).square().mean(1, keepdim=True), max(1, t//180))
    broad = _smooth(x.abs().mean(1, keepdim=True), max(1, t//200))
    env2 = _smooth((a - _smooth(a, max(3, t//42))).abs().mean(1, keepdim=True),
                   max(1, t//200))
    # Three complementary reference pulses, with two thresholds on the
    # first one. Stabilize amplitude thresholds with intra-record quantiles.
    waves = torch.cat([env, env, env2, broad], 1)
    middle = waves.median(-1, keepdim=True).values
    peakscale = waves.topk(max(3, t//40), dim=-1).values.mean(-1, keepdim=True)
    salience = (waves - middle) / (peakscale-middle).clamp_min(1e-4)
    threshold = x.new_tensor([.24, .49, .40, .36])[None, :, None]
    # Length scales expressed as fractions of a record.
    radius = max(2, t//20)
    high = F.max_pool1d(waves, 2*radius+1, 1, radius)
    flags = (waves == high) & (salience >= threshold)
    flags = flags & ~F.pad(flags[..., :-1], (1,0))
    grid = torch.arange(t, device=x.device).view(1,1,-1)
    times = torch.where(flags, grid, t).topk(min(t,24), dim=-1, largest=False).values
    ok = times < t
    intervals = (times[..., 1:] - times[..., :-1]).float() / t
    good = ok[..., 1:]
    count = good.float().sum(-1).clamp_min(1)
    def average(v):
        return (v * good).sum(-1)/count
    mean_rr = average(intervals)
    sd_rr = average((intervals - mean_rr[..., None]).square()).sqrt()
    med_idx = ((count.long() - 1)//2).unsqueeze(-1)
    ordered = torch.where(good, intervals, 1.).sort(-1).values
    median_rr = ordered.gather(-1, med_idx).squeeze(-1).minimum(mean_rr*1.5)
    irr = sd_rr / mean_rr.clamp_min(.04)
    drift = (intervals[...,1:] - intervals[...,:-1]) * good[...,1:]
    lagdiff = drift.abs().sum(-1)/(count-1).clamp_min(1)
    drift = drift.sum(-1)/(count-1).clamp_min(1)
    strength = salience.gather(2, times.clamp_max(t-1))
    den = ok.sum(-1).clamp_min(1)
    peakmean = (strength*ok).sum(-1) / den
    peakdev = ((strength - peakmean[..., None]).abs() * ok).sum(-1) / den
    flagsum = ok.float().sum(-1)
    activity = ((salience-.15).clamp(0,1)).mean(-1)
    put('recurrence', torch.cat([flagsum, 1/(mean_rr+.035), 1/(median_rr+.035),
                                 mean_rr, median_rr, intervals.mul(good).amax(-1),
                                 activity, activity/(1+flagsum)],1), 1.6*amount, .53)
    put('irregularity', torch.cat([irr, sd_rr, lagdiff, drift, peakmean, peakdev,
                                   (peakscale / (middle.abs()+.01)).log1p().squeeze(-1),
                                   lagdiff/(mean_rr+.03),
                                   average((intervals - mean_rr[...,None]).abs())], 1),
        .93*amount, .57)

    # Beat morphology is described in coordinates centered on the pulse.
    centers = times[:,0]
    valid = ok[:,0].float()[:,None,:,None]
    offsets = torch.linspace(-.055, .09, 65, device=x.device).mul(t).round().long()
    samp = (centers[...,None] + offsets).clamp(0,t-1)
    clips = x.gather(-1, samp.flatten(1)[:,None].expand(-1,d,-1)).reshape(n,d,-1,65)
    clips = clips - clips[...,:10].mean(-1,keepdim=True)
    avg = (clips * valid).sum(2)/valid.sum(2).clamp_min(1)
    dev = ((clips - avg[:,:,None]).abs() * valid).sum(2)/valid.sum(2).clamp_min(1)
    put('beat form', torch.cat([avg.abs(), dev, _pool(avg,18)],-1), .58*amount, .35)
    residual = x - _smooth(x, max(2,t//30))
    quiet = 1 - _smooth((salience[:,:1]*4).clamp(0,1), max(1,t//80))
    residual = residual * quiet.square()
    a = torch.cat([env, env2, broad, quiet, residual],1)
    rms = _rms(a)
    a = _unit(a)
    power = torch.fft.rfft(a, n=2*t).abs().square()/t
    ac = torch.fft.irfft(power, n=2*t)
    # The broad-lag profile also fires on noncardiac rhythmic movements.
    put('timing', _pool(ac[...,t//20:t*3//5], 65), 1.15*amount, .26, .62)
    energy = power[...,2:min(200,t)]
    groups = [rms.log(), _pool(energy.log1p(),44),
              _pool(energy.sqrt(),22),
              energy[..., :25].sqrt()]
    put('pulse spectrum',torch.cat(groups,-1), 1.23*amount, .39)

    # Measure the location, concentration and drift of the background
    # oscillation between pulses. The detector need not estimate an exact
    # pulse time. Compare softly blanked and unblanked fluctuation spectra.
    if t >= 240:
        bands = []
        seq = torch.cat([residual, x-_smooth(x,max(2,t//32))],1)
        grid = torch.linspace(0,1,t,device=x.device)
        freq = torch.arange(15,59,device=x.device).float()
        for center in [.50,.27,.73]:
            width = .35 if center == .5 else .19
            window = torch.exp(-.5*((grid-center)/width).square())
            f = torch.fft.rfft(window*seq)[...,15:59].abs().square()
            rel = _smooth(f,1)/f.mean(-1,keepdim=True).clamp_min(1e-6)
            p = rel.square()
            p = p/p.sum(-1,keepdim=True).clamp_min(1e-6)
            mean = (p*freq).sum(-1,keepdim=True)
            width = (p*(freq-mean).square()).sum(-1,keepdim=True).sqrt()
            spectral = torch.cat([mean,width,p.amax(-1,keepdim=True),
                (p*(p+1e-7).log()).sum(-1,keepdim=True),
                _pool(rel,5)],-1)
            bands.append(spectral)
        put('interbeat oscillation', torch.cat([bands[0],(bands[1]+bands[2])*.5,
            bands[2]-bands[1]],-1),amount*.86,.46)

        # Relative regularity and speed after pooling across leads.
        # A subject-specific change in gain has no effect on these features.
        fundamental = power[:,:4,5:31]
        smooth = _smooth(fundamental,1)
        p = (smooth / smooth.amax(-1,keepdim=True).clamp_min(1e-6)).pow(3)
        p = p / p.sum(-1,keepdim=True).clamp_min(1e-6)
        location = (p * torch.arange(5,31,device=x.device)).sum(-1)
        stable = torch.cat([flagsum,location,1/(mean_rr+.04),
            1/(median_rr+.04),irr,p.amax(-1),activity],1)
        put('cadence',stable,amount*1.07,.59)


def _texture(v, cfg, put, importance):
    # Small random temporal stencils applied to spatial projections.
    # Separate magnitude from shape. The soft threshold statistics preserve
    # pulse tails and the temporal arrangement of high responses.
    t = v.size(-1)
    length = min(840,t)
    x = _pool(v,length)
    u = cfg['proj'] @ x
    u = _unit(u).clamp(-6,6)
    e = torch.cat([u[:,::2], _unit(u[:,1::2].diff(dim=2, prepend=u[:,1::2,:1]))],1)
    h = cfg['h']
    response, shape, order = [], [], []
    strides = [1,2,4,8,16,32,64]
    for i, st in enumerate(strides):
        if st*8 > length-1:
            break
        a = e if i % 2 == 0 else u
        b = F.conv1d(F.pad(a, (4*st,4*st), mode='reflect'), h.roll(7*i,0),
                     groups=e.size(1), dilation=st)
        ampl = _rms(b)
        c = b/(.065 + ampl)
        aa = c.abs()
        mx = c.amax(-1,keepdim=True)
        mn = c.amin(-1,keepdim=True)
        pos = c.clamp(0,1)
        response.extend([ampl.log1p(), b.amax(-1,keepdim=True), b.amin(-1,keepdim=True),
                         b.abs().mean(-1,keepdim=True), b.clamp(-.3,.3).mean(-1,keepdim=True)])
        shape.extend([mx, mn, aa.mean(-1,keepdim=True),
                      (4*c).clamp(-1,1).mean(-1,keepdim=True),
                      (c-1).clamp(-.3,.3).mean(-1,keepdim=True),
                      (c+1).clamp(-.3,.3).mean(-1,keepdim=True),
                      c.diff(dim=2).abs().mean(-1,keepdim=True)])
        order.extend([_pool(pos,4),_pool(aa,4)])
    put('contrast energy',torch.cat(response,-1), importance*.6,.26)
    put('contrast shape',torch.cat(shape,-1), importance*.63,.21)
    put('contrast order',torch.cat(order,-1),importance*.24,.45)


def _summary(a):
    v = _rms(a)
    z = a / v
    # Winsorized standardized moments at one temporal scale.
    absolute = z.abs()
    b = z.clamp(-4,4)
    return torch.cat([
        v.log(), z.amax(-1,keepdim=True), z.amin(-1,keepdim=True),
        absolute.mean(-1,keepdim=True), absolute.clamp_max(.25).mean(-1,keepdim=True),
        b.square().square().mean(-1,keepdim=True),
        (b*b.abs()).mean(-1,keepdim=True),
        b.clamp(-.35,.35).mean(-1,keepdim=True),
        b.diff(dim=2).abs().mean(-1,keepdim=True),
        b.clamp_min(.9).mean(-1,keepdim=True),
        b.clamp_max(-.9).mean(-1,keepdim=True)],-1)


def _scales(x, u, put, amount):
    n,d,t = u.shape
    vals = []
    amplitudes = []
    order = []
    for step in [1,2,4,8,16,32,64,128,256]:
        if step*5 > t:
            break
        v = x if step == 1 else F.avg_pool1d(x,step,step)
        r = v.diff(dim=-1)
        if step == 1:
            vals.append(_summary(v))
        vals.append(_summary(r))
        amplitudes.append(torch.cat([_rms(r).log(),_rms(v).log(),
                                     r.abs().mean(-1,keepdim=True).clamp_min(1e-5).log(),
                                     _rms(r.diff(dim=-1)).log()],-1))
        order.extend([_pool(r.abs(),4),_pool(v.abs(),4)])
    put('variation',torch.cat(amplitudes,-1),.72*amount,.38)
    put('shape over scales',torch.cat(vals,-1),.89*amount,.32)
    put('local energy',torch.cat(order,-1), .33*amount,.47)
    if d > 1:
        contrasts = _unit(u-u.mean(dim=1,keepdim=True))
        groups = [contrasts, _unit(contrasts.diff(dim=-1))]
        put('spatial contrast',torch.cat([_summary(z) for z in groups],-1),
            .27*amount,.41)
    # Spatially contiguous responses matter for some filterbank inputs.
    if d >= 10:
        vec = []
        for r in [1,3,7]:
            w = u[:,r:]-u[:,:-r]
            vec.extend([_pool(_summary(w).transpose(1,2),10).flatten(1),
                        _pool(_summary(w.diff(dim=-1)).transpose(1,2),10).flatten(1)])
        put('neighbor texture',torch.cat(vec,1),.5*amount,.37)


def _bands(t):
    # Cycle counts cover short aligned epochs to multisecond trials. Both
    # neighboring bands and broad passbands are kept for spatial features.
    last = t//2+1
    if t < 170:
        limits = [(1,4),(3,9),(7,16),(13,34),(4,23),(1,last)]
    else:
        limits = [(1,9),(7,20),(17,34),(25,46),(40,63),(60,97),
                  (90,170),(165,315),(21,99),(1,last)]
    return [(l,min(h,last)) for l,h in limits if l+2 < last]


def _localized(x,put,amount):
    # Compare power in overlapping windows of the same recording. Ratios
    # within a sensor reject multiplicative nuisance gains while the spatial
    # contrast measures local desynchronization relative to common motion.
    n,d,t = x.shape
    seg = t//3
    step = seg//2
    taper = torch.hann_window(seg,device=x.device)
    frames = x.unfold(-1,seg,step)[...,:5,:]
    frames = (frames-frames.mean(-1,keepdim=True))*taper
    power = torch.fft.rfft(frames,dim=-1).abs().square()
    energy = []
    for l,h in [(1,4),(4,8),(7,14),(12,20),(18,32),(31,54),(7,32)]:
        if l >= power.size(-1):
            break
        raw = power[...,l:h].mean(-1)
        reg = .06*raw.mean(-1,keepdim=True)
        energy.append((raw+reg+1e-6).log())
    a = torch.stack(energy,-1)
    phase = a-a.mean(2,keepdim=True)
    spatial = phase - phase.mean(1,keepdim=True)
    trend = (spatial[:,:,3:]-spatial[:,:,:2]).mean(2)
    mid = spatial[:,:,1:4].mean(2)
    put('within trial power', torch.cat([phase.flatten(1),spatial.flatten(1)],1),
        .56*amount,.69,.8)
    put('transient power',torch.cat([trend,mid],-1),.32*amount,.75,.77)
    put('regional noise floor',torch.cat([a.median(2).values,
        a.amin(2),a.amax(2)-a.amin(2)],-1),.38*amount,.52)


def _frequency(x, v, put, amount, bands):
    n,d,t = v.shape
    # A mild raised-cosine taper suppresses leakage of end discontinuities.
    a = torch.arange(t, device=x.device).float()
    window = ((a.minimum(t-1-a) / (t*.09)).clamp_max(1)*(math.pi/2)).sin()
    st = torch.fft.rfft(x * window,dim=-1)
    power = st.abs().square()/t
    tr = x.square().mean(-1,keepdim=True).clamp_min(1e-8)
    rel = power/tr
    envelope = _pool(rel[...,1:].sqrt(), min(t//2,90))
    coarse = _pool(rel[...,1:].sqrt(),min(18,t//2))
    lo = rel[...,1:min(61,t//2+1)]
    put('frequency curve', torch.cat([envelope.log1p(),coarse.log1p(), lo.log1p()],-1),
        amount*.83,.38)
    ac = torch.fft.irfft(rel,n=t,dim=-1)
    put('recurrence curve',torch.cat([_pool(ac[...,1:t//2],min(100,t//2)),ac[...,1:16]],-1),
        amount*.47,.33,.57)
    cov, features = [], []
    for l,h in bands:
        f = st[...,l:h]
        re = f.real.contiguous()
        im = f.imag.contiguous()
        a = re @ re.transpose(1,2) + im @ im.transpose(1,2)
        cov.append(a)
        e = a.diagonal(dim1=-2,dim2=-1).clamp_min(1e-8).log()
        p = power[...,l:h]
        relative = e - tr.squeeze(-1).log()
        features.extend([e,relative,e-e.mean(-1,keepdim=True),
                         (p.mean(-1)+1e-8).log() - (p+1e-8).log().mean(-1)])
    put('band ratios',torch.cat(features,1), amount*.83,.57)
    return torch.stack(cov,1)


def _whitener(a, shrink, power=.5):
    # Symmetric whitening is independent of electrode order. Shrink the
    # eigenvalues to keep common references and dead channels well posed.
    av = a.diagonal(dim1=-1,dim2=-2).mean(-1).clamp_min(1e-10)
    b = a / av[...,None,None]
    val, vec = torch.linalg.eigh(b.double())
    weights = (val.clamp_min(0)+shrink).pow(-power)
    return ((vec * weights[...,None,:]) @ vec.transpose(-2,-1)).float()


def _cov_views(covs, cfg, train, put, scale):
    n,k,d,_ = covs.shape
    tr = covs.diagonal(dim1=-1,dim2=-2).mean(-1).clamp_min(1e-7)
    normalized = covs / tr[...,None,None]
    if train:
        cfg['white'] = _whitener(normalized.mean(0), .033 if d > 8 else .019)
    w = cfg['white']
    mat = w @ normalized @ w.transpose(-1,-2)
    mat = mat / mat.diagonal(dim1=-1,dim2=-2).mean(-1).clamp_min(.03)[...,None,None]
    # A bounded rational approximation to the matrix log, supplemented by
    # linear covariance. This avoids singularities in very narrow bands.
    eye = torch.eye(d,device=covs.device)
    pair = torch.triu_indices(d,d,device=covs.device)
    def pack(u):
        f = u[...,pair[0],pair[1]]
        return f * torch.where(pair[0] == pair[1],.7071,1.)
    # Solve bands separately for the high-density case to limit workspace.
    partial = []
    for z in mat.split(max(1, 3000000//max(1,n*d*d)),dim=1):
        inv = torch.linalg.inv_ex((z + eye).reshape(-1,d,d))[0].reshape(z.shape)
        partial.append(pack(2*eye - 4*inv + .22*(z-eye)))
    tangent = torch.cat(partial,1)
    # Keep intermediate frequencies together when a narrow band alone
    # contains too few cycles to estimate a full spatial covariance.
    mid = slice(2,6) if k > 7 else slice(1,4)
    put('low subspace',tangent[:,:2],scale*.47,.79,.2)
    put('middle subspace',tangent[:,mid],scale*1.17,.84,.16)
    put('wide subspace',tangent[:,-2:],scale*.87,.84,.19)
    put('all subspaces',tangent,scale*.57,.79,.26)
    if k > 7:
        put('high subspace',tangent[:,6:-2],scale*.35,.71,.29)
        put('center subspace',tangent[:,2:4],scale*.68,.83,.15)
    linear = pack(mat)
    put('covariance shifts',torch.cat([linear[:,mid],linear[:,-2:]],1),
        scale*.72,.82,.27)
    diag = normalized.diagonal(dim1=-1,dim2=-2)
    diagonal = (diag+.004).log()
    a = normalized[:,-1]
    s = a.diagonal(dim1=-1,dim2=-2).clamp_min(.0001).rsqrt()
    corr = a * s[:,None,:]*s[:,:,None]
    put('connectivity',pack(corr),.39*scale,.52,.69)
    put('power topography',torch.cat([diagonal,
        (mat.diagonal(dim1=-1,dim2=-2)+.005).log()],1),.57*scale,.7,.86)


def _aligned(a,cfg,train,put,level,brief):
    # A matrix-normal noise model: alternatingly estimate spatial and
    # temporal correlation of the evoked potential. No labels enter these
    # estimates. This provides a matched-filter metric in three variants.
    n,d,k = a.shape
    if train:
        b = a - a.mean(0,keepdim=True)
        b = b / (_rms(b,(1,2)) + .15)
        cs = (b @ b.transpose(1,2)).mean(0)
        w1 = _whitener(cs,.036 if d>8 else .074)
        u = w1 @ b
        ct = (u.transpose(1,2) @ u).mean(0)
        wt = _whitener(ct,.09,.43)
        res = b @ wt
        ws = _whitener((res @ res.transpose(1,2)).mean(0),.032 if d>8 else .067)
        cfg['align'] = ws, wt
    ws,wt = cfg['align']
    early = a[:,:,:max(1,k//4)].mean(-1,keepdim=True)
    spatial = ws @ a
    corrected = spatial - spatial.mean(-1,keepdim=True)
    def segments(v):
        return torch.cat([_pool(v,1)*1.6, _pool(v,3),_pool(v,6)*.69,
                          v[...,k*2//3:].mean(-1,keepdim=True)*1.26],-1)
    put('absolute course',segments(a),.83*level,.75,.85)
    put('spatial course',segments(spatial),.94*level,.9,.24)
    put('baseline contrast',segments(ws @ (a - early)),.65*level,.82,.34)
    put('phase',_pool(corrected, min(k,18)),.58*level,.7,.33)
    put('joint residual',spatial @ wt,(.62+brief*.38)*level,.92,.17)
    put('temporal contrast',corrected @ wt,(.39+brief*.32)*level,.85,.23)
    # Some trials end at an action. Increasing temporal resolution towards
    # the end preserves its immediate precursor without fitting a latency.
    late = a[...,k//2:]
    contrast = ws @ (late - early)
    high = corrected[...,k*2//3:]
    tail = torch.cat([_pool(contrast,3),_pool(high,4),high[...,-2:],
                      high[...,-max(k//5,1):].mean(-1,keepdim=True)*1.9],-1)
    put('endpoint',tail,level*(.39+1.53*brief),.94,.19)
    put('instantaneous endpoint',(spatial @ wt)[...,k//2:],
        level*(.21+.82*brief),.92,.2)
    # Carry level and slope separately so DC can be discarded cheaply.
    put('offset',torch.cat([a.mean(-1), _pool(a,2)[:,:,1]],-1),
        level*(.39-.16*brief),.72,.94)


def _extract(x,cfg,train):
    n,d,t = x.shape
    bands = _bands(t)
    # Smooth priors on the amount of replicated evidence available for a
    # rhythm, a spatial pattern or a short, aligned waveform. Thin views
    # with only one lead or a handful of repeats should not dominate.
    brief = 1/(1+(t/122)**2)
    few = 1/(1+(d/4.75)**4)
    rhythm = few*min(1.,(t/480)**1.6)
    level = .38 + 1.3*brief + .65*(1-few) + .35*min(1.,t/740)
    level *= 1-.68*rhythm
    geo = (.25 + 1.21*(1-few))*(1-.47*brief)
    spectral = (1-.63*brief) * (1.03-.23*rhythm)
    texture = (1-.67*brief) * (1.16-.38*rhythm)
    if train:
        cfg['prior'] = {}
    data = {}
    def put(name,value,weight,linear,p=.99):
        if train:
            cfg['prior'][name] = (weight,linear,p)
        data.setdefault(name,[]).append(value.flatten(1).contiguous())

    covs = []
    aligned = []
    step = max(6,min(64, 2900000//(d*t), 4100000//(min(t,840)*cfg['h'].size(0))))
    for r in x.split(step):
        s = ((r-cfg['origin']) / cfg['scale']).clamp(-10,10)
        a = s-s.mean(-1,keepdim=True)
        u = _unit(s).clamp(-7,7)
        aligned.append(_pool(s,min(40,t)))
        covs.append(_frequency(a,u,put,spectral,bands))
        _scales(a,u,put,texture)
        if t >= 192:
            _localized(a,put,spectral)
        _texture(u,cfg,put,texture)
        if t >= 135 and d <= 8:
            _event_rows(u,rhythm,put)
        if d <= 6:
            # Canonical rotation-invariant companion channel for motion.
            length = _unit(s.square().mean(1,keepdim=True).sqrt())
            speed = _unit(a.diff(dim=-1).square().mean(1,keepdim=True).sqrt())
            put('radial and speed',torch.cat([_summary(length),_summary(speed),
                 _pool(length.abs(),10),_pool(speed.abs(),10)],-1),.32*texture,.44)
    _cov_views(torch.cat(covs,0),cfg,train,put,geo)
    _aligned(torch.cat(aligned,0),cfg,train,put,level,brief)
    return {k: torch.cat(items,0) if len(items)>1 else items[0] for k,items in data.items()}


def _normalize(f, exponent, params=None):
    # Choose a floor for feature scales and shrink the influence of trials
    # with very high energy. Frozen train-only centering is crucial for the
    # low-dimensional statistics and for independent query evaluation.
    f = torch.nan_to_num(f,nan=0.,posinf=0.,neginf=0.)
    if params is None:
        mu = f.mean(0)
        sd = (f-mu).square().mean(0)
        avg = sd.mean().clamp_min(1e-12)
        floor = (.00012 if exponent>.9 else .009)*avg
        weights = ((sd + floor)/avg).pow(-.5*exponent)/avg.sqrt()
        # Avoid amplifying summation round-off in constant descriptors.
        weights = torch.where(sd > 1e-12*mu.square(), weights, 0.)
        z = ((f - mu)*weights).clamp(-4.8,4.8)
        scale = z.square().sum(1).mean().clamp_min(.001)
        params = (mu,weights,scale)
    else:
        mu,weights,scale = params
        z = ((f - mu)*weights).clamp(-4.8,4.8)
    denom = .53*scale + .47*z.square().sum(1,keepdim=True)
    return z * denom.rsqrt(), params


def _kernel(x,z,mix):
    a = x @ z.T
    if mix < .999:
        d = (x.square().sum(1,keepdim=True) + z.square().sum(1)[None,:] - 2*a).clamp_min(0)
        # Two neighborhood widths with a shared linear component.
        r = .64*torch.exp(-.62*d) + .36/(1+2.35*d)
        a = mix*a + (1-mix)*r
    return a


def _ridge(grams, target):
    # Exact leave-one-out residuals with a free intercept, calculated from
    # the diagonal of the precision matrix. The small target correction
    # removes the known shift of the held-out intercept. The formula is
    # well-defined even when a singleton class disappears in a deletion.
    k,n,_ = grams.shape
    c = target.size(1)
    penalties = target.new_tensor([.09,.73,4.8])
    eye = torch.eye(n,device=target.device)
    y = target[None]
    out = []
    coef = []
    for a in grams.split(16):
        h = (a[:,None] + penalties[None,:,None,None]*eye).reshape(-1,n,n)
        inv = torch.linalg.inv_ex(h)[0]
        inv = inv - inv.mean(2,keepdim=True)
        alpha = inv @ y
        diag = inv.diagonal(dim1=1,dim2=2).clamp_min(1e-6)
        pred = y - alpha / diag[...,None] + y/max(n-1,1)
        pred = pred - pred.mean(1,keepdim=True)
        out.append(pred)
        coef.append(alpha)
    oof = torch.cat(out,0).reshape(k,3,n,c)
    alpha = torch.cat(coef,0).reshape(k,3,n,c)
    return oof,alpha


def _blend(grams, target, prior):
    k,n,_ = grams.shape
    c = target.size(1)
    if n == c:
        # Without replicated labels, no deletion can estimate reliability.
        # Use a mixture of centered similarities to class prototypes.
        return (prior/prior.sum())[:,None,None] * target[None]
    # Bring each predictor onto the response scale before combining them.
    # Use a prior over regularization and temper its update on tiny splits.
    regprior = target.new_tensor([.25,.48,.27])
    strength = min(19., math.sqrt(n)*.79*(c/2)**.27)
    norm = target.square().sum().sqrt().clamp_min(1e-5)
    truth = target / norm
    def learn_reg(g):
        oof,alpha = _ridge(g,target)
        root = oof.square().sum((2,3),keepdim=True).sqrt()
        denom = root.clamp_min(norm*.035)
        oof = oof / denom
        alpha = alpha / denom
        quality = (oof*truth).sum((2,3))
        regw = torch.softmax(regprior.log() + quality*(strength*.73),dim=1)
        return ((regw[...,None,None]*oof).sum(1),
                 (regw[...,None,None]*alpha).sum(1))

    oof,alpha = learn_reg(grams)
    consensus = oof.flatten(1)
    corr = consensus @ consensus.T
    signal = consensus @ truth.flatten()
    # Combining many weak correlated experts can count one family many
    # times. Penalize redundancy using held-out predictions, using soft
    # updates so even very small training samples retain a stable mixture.
    evidence = prior.log() + signal*strength
    weights = torch.softmax(evidence,dim=0)
    for i in range(5):
        penalty = corr @ weights
        certainty = (.5*(signal*weights).sum()).clamp(.04,.37)
        step = torch.softmax(evidence-strength*certainty*penalty,dim=0)
        weights = .57*weights+.43*step
    # A complementary fit lets reliable feature spaces share residuals.
    common = (grams * weights[:,None,None]).sum(0,keepdim=True)
    joint,combined = learn_reg(common)
    joint_confidence = (joint*truth).sum()
    avg = (oof * weights[:,None,None]).sum(0,keepdim=True)
    avg_confidence = (avg*truth).sum()/avg.norm().clamp_min(.03)
    blend = (.42+ .36 * torch.tanh((joint_confidence-avg_confidence)*strength)).clamp(.12,.77)
    empirical = (blend*joint + (1-blend)*avg)
    den = empirical.norm().clamp_min(.05)
    vote = weights[:,None,None]*(blend*combined + (1-blend)*alpha)
    # Calibrate toward class frequencies only to the extent that they
    # are informative. On balanced archives this is a common scale factor.
    reliability = (empirical*truth).sum()/den
    calibration = (reliability-.44/math.sqrt(n)).clamp(.125,.97)
    return vote * (norm*calibration/den)


def fit(x,y):
    cfg = _channel_setup(x)
    tables = _extract(x,cfg,True)
    n = y.numel()
    labels = F.one_hot(y).float()
    freq = labels.mean(0)
    centered = labels - freq
    states,gram_list,priors = {},[],[]
    offsets,scales = [],[]
    for key in list(tables):
        weight,linear,p = cfg['prior'][key]
        f = tables.pop(key)
        z,params = _normalize(f,p)
        g = _kernel(z,z,linear)
        mean = g.mean(0)
        g = g - mean[None,:] - mean[:,None] + mean.mean()
        scale = g.diagonal().mean().clamp_min(.04)
        gram_list.append(g/scale)
        offsets.append(mean)
        scales.append(scale)
        priors.append(weight)
        states[key] = (z,params)
    gram = torch.stack(gram_list,0)
    prior = x.new_tensor(priors)
    vote = _blend(gram,centered,prior)
    vote = vote / torch.stack(scales)[:,None,None]
    vote = vote - vote.mean(1,keepdim=True)
    # Shrink small count discrepancies to a uniform prior. The unavoidable
    # extra member of a class after a small split conveys little evidence
    # for a population imbalance.
    c = freq.numel()
    spread = (c*freq-1).square().mean()
    retention = spread / (spread + .68*(c-1)/max(n,1))
    base = (freq-1/c)*retention + 1/c
    intercept = base - (torch.stack(offsets)[:,:,None]*vote).sum((0,1))
    return cfg,states,vote,intercept


def predict(q,state):
    cfg,states,coef,bias = state
    parts = _extract(q,cfg,False)
    scores = []
    for i,key in enumerate(states):
        z,params = states[key]
        _,linear,p = cfg['prior'][key]
        v,_ = _normalize(parts.pop(key),p,params)
        scores.append(_kernel(v,z,linear) @ coef[i])
    return torch.nan_to_num(torch.stack(scores).sum(0)+bias,nan=0.,posinf=1.,neginf=-1.)
