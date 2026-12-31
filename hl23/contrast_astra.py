"""Contrast Astra.  Transfer by learning relative space, time and event coordinates.

An observation is described in three reference frames. One is locked to the
start of the trial, one to the subject's own cross spectrum, and one to the
sample's own sequence of joint excursions. The last two need no alignment
between records. In particular, band-specific spatial structure is encoded by
a change of metric (a bounded covariance contrast), alongside the directed
flow between sensors. The metrics themselves use no labels.

Each view contributes a family of kernel ridge predictions. Exact deleted-row
predictions learn both relevance and redundancy, with explicit shrinkage back
to structural priors for very small collections.
"""
import math
import torch
import torch.nn.functional as F


def _rms(x, dim=-1, keepdim=True):
    return x.square().mean(dim, keepdim=keepdim).clamp_min(1.e-14).sqrt()


def _pool(x, m):
    return F.adaptive_avg_pool1d(x, min(x.size(-1), m))


def _cat(seq):
    return torch.cat([v.flatten(1) for v in seq], dim=1)


def _moment_features(x):
    # Separate gain, asymmetry and impulsiveness. These are intentionally
    # insensitive to where an event happened within the observation.
    s = _rms(x)
    v = x / s
    a = v.abs()
    return torch.cat([s.log(), a.mean(-1, True), v.amax(-1, True),
                      -v.amin(-1, True), (v*a).mean(-1, True),
                      v.square().square().mean(-1, True).log1p()], -1)


def _quant(x):
    v = x.sort(-1).values
    j = x.new_tensor([.01, .05, .15, .3, .5, .7, .85, .95, .99])
    return v.index_select(-1, (j * (x.size(-1)-1)).round().long())


def _scales(x):
    # Only small summaries of the entire training input need to be materialized.
    mean, std = [], []
    for a in x.split(24):
        mean.append(a.mean(-1, True))
        std.append(a.std(-1, keepdim=True, unbiased=False))
    m, s = torch.cat(mean), torch.cat(std)
    m0 = m.median(0, True).values
    spread = (m-m0).abs().median(0, True).values
    scale = s.median(0, True).values + .3*spread + .02*s.mean(0, True)
    scale = scale.clamp_min(1.e-9)
    return m0, scale


def _base(x, scales):
    # Compute spectra and compact summaries in independent chunks.
    n,d,t = x.shape
    r = ((x-scales[0])/scales[1]).clamp(-24,24)
    m = r.mean(-1,True)
    x0 = r-m
    s = _rms(x0)
    z = (x0 / (s + .015)).clamp(-9,9)
    a = _pool(r, min(48, max(15, t//2)))
    b = _pool(z, min(t,72))
    dif = z.diff(dim=-1)
    amp = _cat([m, s.log(), _moment_features(x0), _moment_features(dif),
                _quant(z), _quant(dif), _quant(x0)])
    # A short taper prevents an endpoint step from propagating through
    # every frequency band. Phase is retained.
    u = torch.arange(t,device=x.device,dtype=x.dtype)
    w = torch.minimum(u+1,t-u).div(.055*t).clamp(max=1)
    w = torch.sin((math.pi/2)*w).square()
    f = torch.fft.rfft(x0*w, dim=-1, norm='ortho')[...,1:].contiguous()
    return a,b,amp,f


def _inv_root(c, shrink):
    # A symmetric inverse square root, used for a small shared reference only.
    e, v = torch.linalg.eigh(c.double())
    delta = shrink*e.mean(-1,True).clamp_min(1.e-9)
    w = (e.clamp_min(0)+delta).rsqrt()
    return ((v*w.unsqueeze(-2))@v.transpose(-2,-1)).float()


def _erp(a, b, state):
    # Aligned views retain slow absolute potentials, trial-relative deflections
    # and a matrix-normal whitening of the faster evoked response.
    n,d,h = b.shape
    g = _pool(a,9)
    j = _pool(b,12)
    if 'space' not in state:
        ref = b - b.mean(0,True)
        c = (ref @ ref.transpose(1,2)).mean(0)/h
        state['space'] = _inv_root(c,.11)
        v = state['space'] @ ref
        state['clock'] = _inv_root((v.transpose(1,2) @ v).mean(0)/d,.31)
        c = g-g.mean(0,True)
        state['slow'] = _inv_root((c@c.transpose(1,2)).mean(0)/g.size(-1),.20)
    w = state['space']
    jref = j-j[...,:3].mean(-1,True)
    # Give a broad plateau its own coordinates even when many observations
    # are dominated by sharp, high-power spikes.
    yield 'level', _cat([g, state['slow'] @ g]), .80, .78, .27
    yield 'tilt', _cat([j, w @ j, jref*.55, w @ jref*.55]), 1.05, .80, .0
    v = w @ b
    yield 'evoked', _cat([v@state['clock'], .55*v]), 1.15, .88, .0
    # Contrast prefix and suffix over all possible interior landmarks.
    t = a.size(-1)
    loc = torch.arange(1,t,device=a.device,dtype=a.dtype)
    cs = a.cumsum(-1)[...,:-1]
    delta = (loc*a.mean(-1,True)-cs)/(loc*(t-loc)).sqrt()
    yield 'drift', _cat([delta,state['slow']@delta]), .75,.82,.25


def _bands(t):
    # Cells are expressed in cycles per observation. Nested support allows
    # the same analysis on short potentials and heavily oversampled trials.
    bands = [(1,4), (3,11), (8,23), (15,31), (22,41), (30,57),
             (43,76), (61,103), (86,145), (123,225), (197,368),
             (330,640), (560,1090), (990,2100)]
    extra = [(1,t//2), (2,16), (19,94), (97,365)]
    out = []
    for a,b in bands+extra:
        if a <= t//2 and min(b,t//2)-a>=2:
            item = (a-1,min(b,t//2))
            if item not in out:
                out.append(item)
    return out


def _cross(f, state):
    # Decompose each band into average power, power distribution, spatial
    # contrast and phase circulation. All covariance matrices are D by D.
    n,d,h = f.shape
    eye = torch.eye(d, dtype=f.real.dtype, device=f.device)
    ia,ib = torch.triu_indices(d,d,device=f.device)
    ja,jb = torch.triu_indices(d,d,1,device=f.device)
    contrasts, directions, powers, shapes, sync = [],[],[],[],[]
    modulations, middle = [],[]
    bands = _bands(2*h)
    learn = 'ref' not in state
    covs, skew = [], []
    for a,b in bands:
        # Complex Gram of D spatial coordinates in the positive frequency
        # subspace. The antisymmetric part changes sign under reversal.
        fs = f[...,a:b]
        gram = (fs @ fs.transpose(1,2).conj())/(b-a)
        p = gram.real.diagonal(dim1=1,dim2=2).clamp_min(1.e-12)
        scale = p.mean(1,True).unsqueeze(-1)
        covs.append(gram.real/scale)
        skew.append(gram.imag/scale)
        powers.append(p.log())
        denom = (p.unsqueeze(1)*p.unsqueeze(2)).rsqrt()
        corr = gram.real*denom
        sync.append(corr[:,ja,jb])
        if 14<=a<86 and b<=145:
            # Demodulation: shift this slice to baseband and measure its
            # analytic envelope. A multiplicative gain cancels in the
            # within-band log contrasts. No sampling frequency required.
            tmp = torch.fft.ifft(fs,n=96,norm='ortho')
            env = _pool(tmp.real.square()+tmp.imag.square(),6)
            logenv = (env+1.e-11).log()
            change = logenv-logenv.mean(-1,True)
            modulations.extend([change,change-change.mean(1,True)])
    # A reference for each band, independent of trial gain and robust to
    # contamination by bright sources. Whiten all trials in the same frame.
    if learn:
        avg = torch.stack([c.mean(0) for c in covs])
        state['ref'] = _inv_root(avg,.044)
    w = state['ref']
    for i,(u,v) in enumerate(zip(covs,skew)):
        c = w[i] @ u @ w[i]
        # The positive-definite sum normalizes both the covariance difference
        # and the lead-lag term. Unlike unregularized logarithms this also
        # works for a band with many more sensors than Fourier coefficients.
        trace = c.diagonal(dim1=1,dim2=2).mean(-1,True).unsqueeze(2)
        c = c/(trace+.07)
        p = torch.linalg.inv_ex(c+.81*eye)[0]
        difference = eye - 1.62*p
        contrasts.append(difference[:,ia,ib])
        if 14<=bands[i][0]<86 and bands[i][1]<=145:
            middle.append(contrasts[-1])
        circulation = (w[i] @ v @ w[i])/(trace+.07)
        flow = p @ circulation @ p
        directions.append(flow[:,ja,jb])
        shapes.append(c.diagonal(dim1=1,dim2=2).clamp_min(1.e-7).log())
    pw = torch.stack(powers,-1)
    rel = pw-pw.mean(-1,True)
    map_power = pw-pw.mean(1,True)
    loc = torch.stack(shapes,-1)
    yield 'power', _cat([pw,rel]), 1.05,.43,.88
    yield 'map', _cat([map_power,loc]),1.05,.68,.76
    yield 'affine', _cat(contrasts),1.55,.83,.0
    if middle:
        yield 'carrier', _cat(middle),1.09,.86,.0
        yield 'modulation', _cat(modulations),.85,.72,.32
    yield 'phase', _cat(directions),.74,.78,.0
    yield 'sync', _cat(sync),.79,.68,.25
    # Fine spectra, spectral occupancy, and joint temporal recurrence.
    log_power, grouped, acs = [], [], []
    nf = min(h,144)
    for ff in f.split(24):
        e = ff.real.square()+ff.imag.square()
        tot = e.mean(-1,True).clamp_min(1.e-12)
        ratio = e/tot
        group = ratio.mean(1,True)
        log_power.append((ratio[...,:nf]+.03).log())
        grouped.append(_cat([(group[...,:nf]+.01).log(),
                             (_pool(group,64)+.004).log(),
                             (_pool(e.mean(1,True),64)+1.e-9).log()]))
        ac = torch.fft.irfft(F.pad(ratio,(1,0)),n=2*h)[...,:h]
        acs.append(_cat([_pool(ac,48),_pool(ac.abs(),48),
                         _pool(ac.mean(1,True),96)]))
    yield 'spectrum', torch.cat(log_power).flatten(1),.55,.43,.60
    yield 'aggregate',torch.cat(grouped),.48,.23,.81
    yield 'return', torch.cat(acs),.93,.26,.35


def _smooth(x, r):
    k = 2*r+1
    return F.avg_pool1d(x,k,stride=1,padding=r,count_include_pad=False)


def _intervals(energy, t, gap):
    # Independently locate local maxima in a joint energy curve. Suppress
    # simultaneous detections on a plateau. All invalid slots sort to the end.
    n = energy.size(0)
    dev = energy.device
    axis = torch.arange(t,device=dev).reshape(1,1,-1)
    z = _smooth(energy,max(1,t//380))
    top = F.max_pool1d(z,2*gap+1,stride=1,padding=gap)
    q = _quant(z)
    floor = q[...,4:5] + .25*(q[...,8:9]-q[...,4:5])
    good = (z==top)&(z>floor)&(z>F.pad(z[...,:-1],(1,0)))
    times = torch.where(good,axis,t).sort(-1).values[:,:,:1+t//gap]
    valid = times<t
    num = valid.sum(-1,True).float()
    active = valid[...,1:]
    lags = times.diff(dim=-1).float()/t
    norm = active.sum(-1,True).clamp_min(1).float()
    av = (lags*active).sum(-1,True)/norm
    sd = (((lags-av)**2*active).sum(-1,True)/norm).sqrt()
    mid = torch.where(active,lags,1.).sort(-1).values.gather(
        -1,((norm.long()-1)//2))
    mid = torch.where(num>=2,mid,torch.zeros_like(mid))
    change = (lags.diff(dim=-1).abs()*active[...,1:]).sum(-1,True)/norm
    # Trimmed inter-event rate and irregularity are often more transferable
    # than the amplitudes or shapes of individual sensor pulses.
    desc = _cat([num, av, mid, sd, sd/(av+.02),change])
    return desc, times,valid


def _events(z):
    n,d,t = z.shape
    timing, beats, residuals = [], [], []
    for i,r in enumerate([max(1,t//500),max(1,t//220)]):
        v = _smooth(z,r)
        inc = v-_smooth(v,4*r)
        e = (inc/_rms(inc)).square().mean(1,True)
        detr = z-_smooth(z,max(2,t//36))
        amp = (detr/_rms(detr)).square().mean(1,True)
        e = e+.42*amp
        for gap in [max(3,t//17),max(3,t//11)]:
            desc,times,valid = _intervals(e,t,gap)
            timing.append(desc)
        # A second period estimate uses all the energy, so missing a peak
        # does not double the estimate. Look for nonzero-lag recurrence
        # over a broad range of plausible numbers of events.
        wave = _smooth(e.sqrt(),max(1,t//280))
        wave = wave-wave.mean(-1,True)
        power = torch.fft.rfft(wave,n=2*t).abs().square()
        ac = torch.fft.irfft(power,n=2*t)
        rho = ac[...,t//20:t//3]/(ac[...,:1]+1.e-8)
        lag = torch.arange(t//20,t//3,device=z.device,dtype=z.dtype)/t
        weights = (38*rho-4*lag).softmax(-1)
        timing.extend([(weights*lag).sum(-1,True),rho.amax(-1,True),
                       (weights/lag).sum(-1,True)])
        # Learn an event template *within* each record. Characterize what
        # remains after removing its recurrent, pulse-locked component.
        rad = max(4,t//22)
        offset = torch.arange(-rad,rad+1,device=z.device)
        ix = times.unsqueeze(-1)+offset
        ok = valid.unsqueeze(-1)&(ix>=0)&(ix<t)
        loc = ix.clamp(0,t-1).flatten(2).expand(-1,d,-1)
        pts = detr.gather(2,loc).reshape(n,d,times.size(-1),-1)
        tmpl = (pts*ok).sum(2,True)/ok.sum(2,True).clamp_min(1)
        noise = ((pts-tmpl)*ok).flatten(2)
        v = ((pts*ok).flatten(2))
        ratio = _rms(noise)/_rms(v)
        beats.extend([ratio, _moment_features(tmpl.squeeze(2)),
                      _pool(tmpl.squeeze(2),25)])
        # Soft downweighting of the pulse neighbourhood reveals weak
        # background oscillations without relying on a perfect event count.
        env = _smooth(e, max(1,t//140))
        weight = 1/(1+env)
        rest = (detr*weight)
        freq = torch.fft.rfft(rest,norm='ortho').abs().square()[...,1:]
        freq = freq/freq.mean(-1,True).clamp_min(.00001)
        residuals.extend([_moment_features(rest), _pool(freq[...,:96],24).log1p(),
                          _pool(freq,32).log1p(), _moment_features(e)])
    return _cat(timing),_cat(beats),_cat(residuals)


def _structure(z):
    # Nonlinear variograms. Measure how quickly the joint state returns,
    # and whether pairs begin or finish an excursion together. Independent
    # of a global shift, allows phase shifts between sensors.
    n,d,t = z.shape
    ia,ib = torch.triu_indices(d,d,1,device=z.device)
    x = torch.cat([z,(z[:,ia]+z[:,ib])*.707,(z[:,ia]-z[:,ib])*.707,
                   z.square().mean(1,True).sqrt()],1)
    x = x-x.mean(-1,True)
    dynamics, shapes = [], []
    for lag in sorted(set([1,2,3,5,8,13, max(2,t//64),max(2,t//32),
                           t//18,t//12,t//8,t//5,t//3])):
        if lag<1 or 2*lag>=t:
            continue
        diff = x[...,lag:]-x[...,:-lag]
        curvature = diff[...,lag:]-diff[...,:-lag]
        energy = diff[:,:d].square().mean(1,True).sqrt()
        dynamics.extend([_moment_features(energy),_moment_features(diff),
                         _moment_features(curvature)])
        step = _pool(x,min(90,max(5,t//lag)))
        shapes.extend([_quant(step),_quant(diff),
                       _quant(curvature),_quant(energy)])
    return _cat(dynamics),_cat(shapes)


def _views(x, state):
    n,d,t = x.shape
    if 'scales' not in state:
        state['scales'] = _scales(x)
    a,b,amp,f = [torch.cat(seq) for seq in zip(
        *[_base(v,state['scales']) for v in x.split(20)])]
    yield from _erp(a,b,state)
    yield 'tails',amp, .85,.20,.91
    del a,b,amp
    yield from _cross(f,state)
    del f
    if d<=9:
        data = []
        for v in x.split(28):
            z = v-v.mean(-1,True)
            z = (z/_rms(z)).clamp(-10,10)
            data.append(_structure(z))
        dyn,shape = [torch.cat(seq) for seq in zip(*data)]
        yield 'excursion',dyn,1.4,.20,.95
        yield 'geometry',shape,1.2,.14,.95
        del data,dyn,shape
    if t>=120 and d<=12:
        data = []
        for v in x.split(32):
            z = v-v.mean(-1,True)
            z = (z/_rms(z)).clamp(-10,10)
            data.append(_events(z))
        timing,beats,residuals = [torch.cat(seq) for seq in zip(*data)]
        yield 'rhythm',timing,1.9,.38,.95
        yield 'pulse',beats,.72,.20,.95
        yield 'residue',residuals,1.03,.27,.95


def _embedding(x, exponent, ref=None):
    x = torch.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)
    if ref is None:
        loc = x.mean(0,True)
        scale = x.std(0,False,True)
        typical = _rms(scale).clamp_min(1.e-6)
        scale = (.035*typical + scale)/typical
        inv = scale.pow(-exponent)/typical
        w = (x-loc)*inv
        divisor = w.square().sum(1).mean().clamp_min(1.e-9).sqrt()
        inv = inv/divisor
        ref = loc,inv
    else:
        loc,inv = ref
    # Soft radial truncation protects the linear term from query outliers.
    # Limit individual coordinates too, especially for tiny training sets.
    a = (x-loc)*inv
    cap = 13/math.sqrt(a.size(1))
    a = a.clamp(-cap,cap)
    sq = a.square().sum(1,True)
    a = a/(.51+.49*sq).sqrt()
    return a.contiguous(),ref


def _kernel(a,b,linear):
    # A long range linear component plus two smooth local distance scales.
    ip = a @ b.T
    d2 = (a.square().sum(1,True)+b.square().sum(1).unsqueeze(0)-2*ip).clamp_min(0)
    return linear*ip+(1-linear)*(.65*torch.exp(-.62*d2)+.35*torch.exp(-2.1*d2))


def _deleted(k, y):
    # Eliminate the intercept by a rank-one correction to the precision.
    # The diagonal of the same residual operator gives exact deleted scores.
    n = y.size(0)
    ridges = y.new_tensor([.070,.68,6.8])
    eye = torch.eye(n,device=k.device,dtype=y.dtype)
    a = torch.linalg.inv_ex(k[:,None] + ridges[:,None,None]*eye)[0]
    one = a.sum(-1,True)
    leverage = one.transpose(-1,-2)/one.sum(-2,True)
    bias = leverage @ y
    beta = a@y-one*bias
    diag = a.diagonal(dim1=-2,dim2=-1)-one.squeeze(-1)*leverage.squeeze(-2)
    # Subtract the prior of the remaining observations. The correction
    # matters when there are only a few examples of each class.
    held = y*(n/(n-1)) - beta/diag.unsqueeze(-1).clamp_min(1.e-10)
    return held,beta,bias


def _blend(held, target, prior):
    # Convert skill to reliability, then discount redundant views by solving
    # a regularized prediction covariance system. Soft priors let tiny sets
    # borrow strength from similar geometries. No iterative model training.
    n,c = target.shape
    s = held.flatten(0,1).flatten(1)
    norm = s.square().sum(1).div(n).add(.0025).sqrt()
    z = s/norm[:,None]
    skill = (z @ target.flatten())/n
    sim = (z@z.T)/n
    prior = (prior[:,None]*s.new_tensor([.24,.43,.33])).flatten()
    # Count at most two independent contrasts per example when multiclass.
    certainty = .57*math.sqrt(n*min(2,c-1))
    gain = (certainty*skill).clamp(-4,8)
    mix = torch.softmax(gain+prior.log(),0)
    penalty = .58+.55*math.sqrt(15/n)
    system = sim + torch.diag(penalty/mix)
    rhs = skill + .15 + .14*(skill@mix).clamp_min(0)
    raw = torch.linalg.solve_ex(system,rhs).result.clamp_min(0)
    weights = .80*(raw/raw.sum().clamp_min(1.e-7))+.20*mix
    weights = weights/weights.sum()
    out = weights@z
    # Fit a common score scale. Shrink towards a weakly informative model.
    # Large prior offsets are preserved on imbalanced training sets.
    amp = (weights@skill).clamp_min(0)
    strength = ((amp+.055)/(out.square().sum()/n+.15)).clamp(.12,1.55)
    return (strength*weights/norm).view(held.size(0),held.size(1))


def fit(x,y):
    state = {}
    n = len(x)
    if n<2:
        return {'fixed':torch.ones(1,1,device=x.device)}
    bank,kernels,priors = {},[],[]
    for name,features,prior,linear,power in _views(x,state):
        a,ref = _embedding(features,power)
        bank[name] = ref,a,linear
        kernels.append(_kernel(a,a,linear))
        priors.append(prior)
        del features,a
    # A shared kernel before fitting is complementary to fitting first and
    # combining predictions. It is especially useful if no view dominates.
    grams = torch.stack(kernels).double()
    prior = grams.new_tensor(priors)
    pooled = prior/prior.sum()
    k = torch.cat([grams,(pooled[:,None,None]*grams).sum(0,True)])
    k = (k+k.transpose(-1,-2))*.5
    prior = torch.cat([prior,prior.new_tensor([2.3])])
    labels = F.one_hot(y).double()
    mu = labels.mean(0,True)
    sigma = (labels-mu).square().sum().div(n).sqrt().clamp_min(.01)
    target = (labels-mu)/sigma
    held,beta,bias = _deleted(k,target)
    weights = _blend(held,target,prior)*sigma
    beta = (beta*weights[:,:,None,None]).sum(1)
    bias = mu+(bias*weights[:,:,None,None]).sum((0,1))
    coeff = beta[:-1]+pooled[:,None,None]*beta[-1:]
    return dict(refs=state,bank=bank,beta=coeff,bias=bias)


def predict(q,state):
    if 'fixed' in state:
        return state['fixed'].expand(q.size(0),-1)
    # Query features and similarities use only frozen training references.
    # No reductions on the query dimension occur here.
    out = state['bias']
    for i,(name,features,_,_,_) in enumerate(_views(q,state['refs'])):
        ref,b,linear = state['bank'][name]
        a,_ = _embedding(features,0,ref)
        k = _kernel(a,b,linear)
        out = out+k.double() @ state['beta'][i]
        del features,k,a
    return torch.nan_to_num(out.float(),nan=0.,posinf=0.,neginf=0.)
