import torch
import torch.nn.functional as F
import math

# ASTRA: adaptive spectral and time-resolved analysis.
# There are two populations of discriminants, with very different invariances.
# 1. Signed coherent voltages. In a few time scales one can estimate spatial
#    noise and signal separately, including noise which is shared across sensors.
# 2. Incoherent oscillations and events. Compare their spatial distributions,
#    local changes, and low-order scattering statistics, ignoring phase.
# The units of a vote in this system are out-of-sample standard deviations.
# In particular, a weakly regularized classifier cannot dominate on scale alone.


def _sym(a):
    return (a + a.transpose(-1, -2)) * .5


def _rms(a, axis, keep=True):
    return a.square().mean(axis, keepdim=keep).clamp_min(1.e-14).sqrt()


def _whiten(a, shrink, power=-.5):
    v, u = torch.linalg.eigh(_sym(a))
    v = v.clamp_min(0)
    reg = v.mean(-1, keepdim=True).clamp_min(1.e-10) * shrink
    s = (v + reg).pow(power)
    return (u * s.unsqueeze(-2)) @ u.transpose(-1, -2)


def _centered(a):
    return a - a.mean(0, keepdim=True)


class _Views:
    # Accumulate Gram matrices by view. Each feature block is adjusted
    # separately for dispersion and for extreme trials. Keep the training
    # coordinates to permit evaluation against exactly the same reference set.
    def __init__(self, data, training):
        self.data = data
        self.training = training
        self.grams = {}
        self.diag = {}
        self.mass = {}
        self.idx = 0

    def add(self, key, z, wt=1., mode=1, radial=.5):
        z = z.flatten(1).float()
        i = ('coords',self.idx)
        self.idx += 1
        if self.training:
            m = z.mean(0, keepdim=True)
            s = _rms(z-m, 0)
            g = _rms(s, 1)
            if mode == 0:
                s = g
            elif mode == 1:
                s = s + .08*g
            elif mode == 2:
                s = (s*g + .025*g*g).sqrt()
            else:
                s = s.clamp_min(1.e-6)
        else:
            m,s,c,scale,base = self.data[i]
        z = ((z - m)/s).clamp(-6,6)
        if self.training:
            c = z.square().sum(1,keepdim=True).mean().clamp_min(1.e-8)
        z = z * ((1+radial)/(c + radial*z.square().sum(1,keepdim=True))).sqrt()
        if self.training:
            scale = z.square().sum(1).mean().clamp_min(1.e-4).rsqrt()
            base = z*scale
            self.data[i] = m,s,c,scale,base
        z = z*scale
        self.grams[key] = self.grams.get(key, 0) + wt * (z @ base.T)
        self.diag[key] = self.diag.get(key, 0) + wt * z.square().sum(1)
        self.mass[key] = self.mass.get(key, 0) + wt

    def finalize(self):
        for k in self.mass:
            self.grams[k] /= self.mass[k]
            self.diag[k] /= self.mass[k]
        if self.training:
            self.data['norms'] = self.diag


# Trial lengths provide an approximate scale for choosing Fourier bands,
# expressed below in cycles per trial. Broad overlapping regions are also
# used, since sampling rates and the actual carrier frequencies are unknown.
def _regions(d,t):
    if t <= 105:
        bands = [(1,4),(3,7),(6,11),(9,17),(1,13),(1,24)]
    elif t >= 650:
        bands = [(1,9),(8,24),(21,39),(28,48),(39,66),(55,96),
                 (83,135),(130,223),(20,94),(1,62),(1,225)]
    else:
        bands = [(1,8),(6,21),(16,46),(35,89),(77,180),(1,55),(1,185)]
    return [(l,min(h,t//2+1)) for l,h in bands if min(h,t//2+1)-l >= 2]


def _detail(z, s):
    # signed octave contrasts, and contrasts of the contrast envelopes
    a = z.unfold(-1,2*s,max(1,s//2))
    return (a[...,s:].mean(-1) - a[...,:s].mean(-1))


def _texture(x, w):
    # Distribution of local waveform patches in sensor coordinates and
    # in dense spatial projections. Captures intermittent events including
    # those displaced in time, without a trial-wide alignment.
    if x.size(2)>320:
        x = F.adaptive_avg_pool1d(x,320)
    x = torch.cat([x,w@x],1)
    out = []
    for s in (1,3,8,19,38):
        if x.size(2)<4*s:
            continue
        z = _detail(x,s)
        r = _rms(z,-1)
        a = z.abs()
        q = z/(r+.0001)
        out.extend([r.squeeze(-1).log(), (a.mean(-1)+1.e-5).log(),
                    q.amax(-1), q.amin(-1), (q.abs()-1).relu().mean(-1),
                    (q.abs()-.4).clamp(-.4,.4).mean(-1)])
        if z.size(-1)>10:
            env = _detail(a,3).abs().mean(-1)
            out.append((env + 1.e-6).log())
    return torch.cat(out,1)


def _front(x,v):
    n,d,t=x.shape
    dev=x.device
    arr = v.data
    # Keep the DC signal. Offsets and gains are learned across recordings
    # rather than time points, so absolute slow potentials remain available.
    if v.training:
        sd,mu = torch.std_mean(x,2,correction=0)
        center = mu.median(0).values
        amp = (sd.square() + (mu-center).square()).sqrt().median(0).values
        floor = .0001*amp.mean().clamp_min(1.e-5)
        amp = amp.clamp_min(floor)
        w = torch.randn(72,d,device=dev) / math.sqrt(d)
        arr['norm'] = center[None,:,None], amp[None,:,None], w
    center,amp,w = arr['norm']
    bands = _regions(d,t)
    # Tapered Fourier vectors model oscillatory energy. Removing the
    # weighted mean stops constant offsets leaking into the lowest bands.
    window = torch.hann_window(t,periodic=False,device=dev).sqrt()*.85+.15
    maxbin = min(280,t//2+1)
    width = min(48,t)
    waves = torch.empty(n,d,width,device=dev)
    cov = torch.empty(len(bands)+2,n,d,d,device=dev)
    compact = []
    for start in range(0,n,32):
        sl = slice(start,min(start+32,n))
        y = ((x[sl]-center)/amp).clamp(-16.,16.)
        waves[sl] = F.adaptive_avg_pool1d(y,width)
        a = y-y.mean(2,keepdim=True)
        cov[-2,sl] = (a @ a.transpose(1,2))/t
        a = y[:,:,1:]-y[:,:,:-1]
        cov[-1,sl] = (a @ a.transpose(1,2))/t
        yy = (y-(y*window).sum(2,keepdim=True)/window.sum())*window
        f = torch.fft.rfft(yy,dim=-1,norm='ortho')[...,:maxbin]
        ab = torch.view_as_real(f).flatten(-2)
        for b,(l,h) in enumerate(bands):
            seg = ab[:,:,2*l:2*h]
            cov[b,sl] = (seg @ seg.transpose(1,2))/(h-l)
        power = f.abs().square()[:,:,1:]
        p = (F.adaptive_avg_pool1d(power,min(48,power.size(-1)))+1.e-7).log()
        # Level-free texture as well as order statistics and scale
        a = (y-y.mean(2,keepdim=True))
        r = _rms(a,-1)
        b = (a/r).clamp(-7,7)
        sorted_y = y.sort(-1).values
        qs = torch.stack([sorted_y[:,:,round((t-1)*j)] for j in
                          (.01,.05,.15,.35,.5,.65,.85,.95,.99)],2)
        stats = torch.cat([qs, r.log(), (b**3).mean(-1,True),
                           (b**4).mean(-1,True).log1p()],2)
        energy = (F.adaptive_avg_pool1d(a.square(),5)+1.e-7).log()
        # A multiscale bank of successive changes at individual sensors.
        slopes = torch.stack([_rms(y[:,:,j:]-y[:,:,:-j],2,False).log()
                              for j in (1,3,8,21,55,144) if j<t//2],2)
        txt = _texture(y,w)
        compact.append((p,stats,energy,slopes,txt))
    p,stats,energy,slopes,txt = [torch.cat(batch,0) for batch in zip(*compact)]
    v.add('texture',txt,1,1)
    v.add('shape',stats,1.,3)
    v.add('shape',slopes,1.,3)
    v.add('shape',energy,.55,3)
    v.add('modulation',energy-energy.mean(-1,True),1,1)
    v.add('fourier',p,1,3)
    v.add('fourier',p-p.mean(2,True),.65,3)
    v.add('fourier',p.mean(1),.3,3)
    return waves,cov


def _coherent(a,v):
    n,d,t = a.shape
    dev=a.device
    # Orthogonal cosine coordinates on the trial. Estimate the spatial
    # metric anew at each resolution from trial-to-trial fluctuations.
    idx = torch.arange(t,device=dev,dtype=a.dtype)
    basis = ((idx[:,None]+.5)*idx[None,:]*(math.pi/t)).cos()/math.sqrt(t)
    basis[:,1:] *= math.sqrt(2.)
    p = a @ basis
    if v.training:
        avg = p.mean(0,keepdim=True)
        v.data['mean_wave'] = avg
    p = p-v.data['mean_wave']
    for k in (1,3,6,11,21,30):
        z = p[:,:,:k]
        if v.training:
            sc = _rms(z,(0,2))
            sc = sc + .08*sc.mean()
            u = z/sc
            # Bound the leverage of episodes with high common-mode energy.
            r = _rms(u,(1,2))
            u = u/(.35+r)
            R = (u @ u.transpose(1,2)).mean(0)/k
            W = _whiten(R,.045)
            v.data['spat',k] = sc,W
        sc,W = v.data['spat',k]
        z = z/sc
        b = W @ z
        if k == 1:
            v.add('dc',z,1,0,.25)
            v.add('dc',b,.8,0,.25)
        if k in (3,6):
            v.add('slow',z,1.,0,.18)
            v.add('slow',b,1.,0,.18)
            v.add('drift',z[:,:,1:],.7,0,.3)
            v.add('drift',b[:,:,1:],1,0,.3)
        if k in (6,11,21):
            v.add('voltage',z,.42,0)
            v.add('voltage',b,1.,0)
            # Partly compensate for the decreasing spectral envelope.
            v.add('erp',b,1.,2)
            v.add('ac',b[:,:,1:],1.,0)
            if k == 11:
                # Temporal variation with explicit removal of the
                # frequencies dominated by slow baseline drifts.
                v.add('ac',b[:,:,2:],.65,2)
        if k in (11,21,30):
            v.add('erp',b[:,:,1:],.6,1)
            v.add('fast',b[:,:,4:],1,0)
            # Orthogonalized spatial patterns of the early and late
            # parts of the waveform. Softly discount the middle.
            h = b @ basis[:,:k].T
            j = t//3
            v.add('edges',torch.cat((h[:,:,:j],h[:,:,-j:]),2),.8,0)
            v.add('edges',h[:,:,-j:]-h[:,:,:j].mean(2,True),1.,0)
    # A separate estimator with structured spatial noise covariance
    # learned on the higher harmonics, used for matched-filter detection.
    if v.training:
        u = p[:,:,5:]
        s = _rms(u,(0,2))
        u = u/(s+.01*s.mean())
        u = u/(.4+_rms(u,(1,2)))
        R = (u@u.transpose(1,2)).mean(0)/u.size(-1)
        v.data['matched'] = (s+.01*s.mean()),_whiten(R,.09)
    sc,W = v.data['matched']
    z = W @ (p[:,:,:14]/sc)
    v.add('matched',z[:,:,:5],.7,0,.2)
    v.add('matched',z,1.,2,.3)
    v.add('matched',z[:,:,1:8],.7,0,.2)



def _paired(cov,v,t):
    # The same sensor artifact can raise power simultaneously in many
    # frequencies. Spatially discount directions whose high power is shared
    # with a flanking band *in this trial*. The discount uses a symmetric
    # matrix resolvent. This preserves a common set of coordinates across
    # trials, in contrast to separate eigenvectors for each periodogram.
    B,n,d,_ = cov.shape
    ids = (2,3,4,5) if t>=650 else (1,2,3)
    eye = torch.eye(d,device=cov.device)
    ij = torch.triu_indices(d,d,device=cov.device)
    for i in ids:
        if i+1>=B-2:
            continue
        samples = cov[i-1:i+2]
        if v.training:
            s = samples.diagonal(dim1=2,dim2=3).mean(2).median(1).values
            v.data['pairscale',i] = s.clamp_min(1.e-9)
        s = v.data['pairscale',i]
        a = samples[1]/s[1]
        b = .5*(samples[0]/s[0]+samples[2]/s[2])
        common = .5*(a+b)
        if v.training:
            tr = common.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]
            V = _whiten((common/(.6+tr)).mean(0),.05)
            v.data['pairW',i] = V
        V = v.data['pairW',i]
        res = torch.linalg.inv_ex(_sym(V@common@V)+3.*eye)[0]
        delta = V@(a-b)@V
        contrast = _sym(res@delta@res)
        v.add('paired',contrast[:,ij[0],ij[1]],1.,0)
        v.add('paired',contrast.diagonal(dim1=1,dim2=2),.25,1)


def _bands(cov,v,t):
    B,n,d,_ = cov.shape
    dev=cov.device
    ij = torch.triu_indices(d,d,device=dev)
    eye = torch.eye(d,device=dev)
    power = cov.diagonal(dim1=-1,dim2=-2).clamp_min(1.e-10).log().transpose(0,1)
    v.add('power',power,1,1)
    v.add('power',power-power.mean(2,True),.7,1)
    v.add('power',power-power.mean(1,True),.55,1)
    if t>=650:
        v.add('mu_power',power[:,2:6],1.,1)
        v.add('mu_power',power[:,2:6]-power[:,2:6].mean(2,True),1.,1)
    csp_ids = ([2,3,4,5,8,9] if t>=650 else
               ([0,1,2,4,B-2] if t<=105 else [0,1,2,3,B-2]))
    csp_ids = [i for i in csp_ids if i<B]
    for i in range(B):
        a = cov[i]
        # Generalized reference covariance. Compress changes in trace
        # to keep both spatial shape and band energy.
        tr = a.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]
        if v.training:
            scale = tr.median().clamp_min(1.e-9)
            u = a/(tr+.12*scale)
            C = u.mean(0)
            W = _whiten(C,.018)
            v.data['ref',i] = scale,W
        scale,W = v.data['ref',i]
        u = a/(tr+.12*scale)
        g = u.diagonal(dim1=1,dim2=2).clamp_min(.002).rsqrt()
        if i in (B-2,B-1):
            corr = (g.unsqueeze(1)*u)*g.unsqueeze(2)
            v.add('connect',corr[:,ij[0],ij[1]],1,2)
        z = _sym(W @ u @ W)
        diag = z.diagonal(dim1=1,dim2=2).clamp_min(.0001)
        if i in csp_ids:
            # Replace the raw matrix in this temporary buffer after use.
            cov[i] = z
        # A bounded tangent map on the covariance cone. Unlike a matrix
        # logarithm it tolerates even very low rank periodograms.
        h = torch.linalg.inv_ex(z + 1.15*eye)[0]
        feat = _sym(h)[:,ij[0],ij[1]]
        if i >= B-2:
            key = 'broad'
        elif t>=650:
            key = ('delta' if i in (0,1,9) else 'mu' if i in (2,3) else
                   'beta' if i in (4,5) else 'rhythm' if i==8 else 'upper')
        else:
            key = ('delta' if i<=1 else 'rhythm' if i in (2,3,B-4) else 'upper')
        v.add(key,feat,1.,0,.32)
        # Both spectrally pooled and relatively narrow-band maps.
        if t>=650 and i in (2,3,4,5,8):
            v.add('rhythm',z[:,ij[0],ij[1]],.5 if i!=8 else 1.5,0,.75)
            v.add('mu_power',diag.log(),.4,1)
        if i>=B-2:
            v.add('broad',z[:,ij[0],ij[1]],.7,0)
    return csp_ids


# Cross-fitted common spatial patterns, used in addition to the full
# covariance embeddings. Pool cells of the bank only after selecting
# discriminant directions inside each band, on the fitting fold alone.
def _csp_one(c, y, mask):
    B,n,d,_ = c.shape
    k = min(4,d//2)
    counts = torch.stack([mask*(1.-y),mask*y])
    classw = counts/counts.sum(1,keepdim=True).clamp_min(1)
    mu = (classw @ c.reshape(B,n,d*d)).reshape(B,2,d,d)
    W = _whiten(.5*(mu[:,1]+mu[:,0]),.14)
    s,r = torch.linalg.eigh(_sym(W @ (mu[:,1]-mu[:,0]) @ W))
    r = W @ torch.cat([r[:,:,:k], r[:,:,-k:]],2)
    f = _project(c,r)
    m = mask/mask.sum().clamp_min(1)
    avg = m @ f
    f = f-avg
    sd = (m @ f.square()+.025).sqrt()
    f = (f/sd).clamp(-4,4)
    scatter = (f.T*m) @ f
    a = (classw[1]-classw[0]) @ f
    beta = torch.linalg.solve_ex(scatter+1.8*torch.eye(a.size(0),device=a.device),a)[0]
    return r,avg,sd,beta


def _project(c,r):
    B,n,d,_=c.shape
    h = ((c.reshape(B,n*d,d) @ r).reshape(B,n,d,-1)*r[:,None,:,:]).sum(2)
    logp = (h.clamp_min(0)+.025).log()
    return logp.transpose(0,1).reshape(n,-1)


def _csp(cov,ids,v,y):
    c = cov[ids]
    n = c.size(1)
    if v.training:
        oof = torch.zeros_like(y)
        # Random class-stratified partitions remove any dependence on
        # trial ordering from the sampling distribution.
        for rep in range(2):
            order = torch.argsort(y*2+torch.rand_like(y))
            fold = torch.empty_like(order)
            fold[order] = torch.arange(n,device=y.device)%5
            for j in range(5):
                mask = (fold!=j).float()
                r,m,s,a = _csp_one(c,y,mask)
                z = ((_project(c,r)-m)/s).clamp(-4,4)
                oof += (1-mask)*(z @ a) * .5
        r,m,s,a = _csp_one(c,y,torch.ones_like(y))
        scale = _rms(_centered(oof),0)
        v.data['csp'] = r,m,s,a,scale
        return _centered(oof)/scale
    r,m,s,a,scale = v.data['csp']
    return (((_project(c,r)-m)/s).clamp(-4,4) @ a)/scale


def _views(x,data,training,y=None):
    v = _Views(data,training)
    waves,cov = _front(x,v)
    _coherent(waves,v)
    _paired(cov,v,x.size(-1))
    ids = _bands(cov,v,x.size(-1))
    if training:
        data['use_csp'] = x.size(0)<=600 and x.size(1)>=4
    if data['use_csp']:
        csp = _csp(cov,ids,v,y)
    else:
        csp = None
    v.finalize()
    return v,csp


def _kernels(v,d,t):
    # Soft priors depend on the spatial and temporal resolutions. Very
    # brief trials tend to be event locked. For long, high density trials,
    # individualized spectral and spatial patterns can be estimated more
    # reliably. Evidence from held-out rows can move mass across families.
    if t <= 105:
        shape,erp,slow,spec = .09,.52,.20,.19
    elif d<=12:
        shape,erp,slow,spec = .12,.16,.48,.24
    elif t>=650:
        shape,erp,slow,spec = .08,.12,.07,.73
    else:
        shape,erp,slow,spec = .49,.09,.12,.30
    pri = {
        'dc':.24*slow, 'slow':.41*slow, 'drift':.35*slow,
        'voltage':.21*erp,'ac':.19*erp,'erp':.15*erp,
        'edges':.14*erp,'matched':.25*erp,'fast':.06*erp,
        'shape':.39*shape, 'texture':.33*shape, 'fourier':.20*shape,
        'modulation':.08*shape
    }
    if 'mu' in v.grams:
        m = {'mu':.14,'beta':.14,'rhythm':.20,'mu_power':.11,
             'delta':.06,'upper':.065,'broad':.075,
             'connect':.035,'power':.055}
    else:
        m = {'delta':.18,'rhythm':.15,'upper':.085,
             'broad':.21,'connect':.11,'power':.145}
    m["paired"] = .115 if t>=650 else .062
    for k,p in m.items():
        pri[k] = p*spec
    for key,a in v.grams.items():
        diag = v.diag[key]
        base = v.data['norms'][key]
        dist = (diag[:,None]+base[None,:]-2*a).clamp_min(0)
        # Keep physiological effects linear unless there is evidence
        # for a curved decision surface. Include a local model especially
        # for amplitude, texture and connectivity measurements.
        if key in ('shape','texture','connect','fourier','power','broad'):
            u = .52
        else:
            u = .16
        k = (1-u)*a + u*(-.72*dist).exp()
        yield key, k, pri[key]
    pools = [
        (['slow','dc','drift','matched'], slow*.32),
        (['voltage','erp','ac','edges','matched'],erp*.42),
        (['shape','texture','power','fourier','connect'],shape*.47),
        (['delta','upper','rhythm','broad','power'],spec*.18)]
    if 'mu' in v.grams:
        pools.append((['mu','beta','rhythm','mu_power','paired'],spec*.41))
    for i,(keys,p) in enumerate(pools):
        k = sum(v.grams[j] for j in keys)/len(keys)
        norm = sum(v.diag[j] for j in keys)/len(keys)
        old = sum(v.data['norms'][j] for j in keys)/len(keys)
        dd = (norm[:,None]+old[None,:]-2*k).clamp_min(0)
        # Complementary linear and radial models on pooled embeddings.
        yield ('joint',i), k, p*.84
        yield ('local',i), (-1.15*dd).exp(), p*(.68 if i==2 else .25)
    if v.data['use_csp']:
        yield 'csp',None,spec*(.22 if t>=650 else .12)


def _ridge(k,y):
    # Exact leave-one-out predictions of a kernel ridge classifier with
    # an unpenalized intercept. No internal partitioning is necessary.
    # Remove the leave-one-out class prior too: on weak problems its
    # tiny negative correlation with the target can be substantial.
    n = k.size(0)
    reg = k.new_tensor([.16,1.45,11.5])[:,None,None]*max(1.,n/350.)
    eye = torch.eye(n,device=k.device)
    inv = torch.linalg.inv_ex(_sym(k)[None,:,:]+reg*eye)[0]
    inv = _sym(inv)
    intercept = inv.sum(2)
    intercept = intercept/intercept.sum(1,keepdim=True).clamp_min(1.e-7)
    offset = intercept @ y
    weights = (inv @ (y[None,:]-offset[:,None]).unsqueeze(2)).squeeze(2)
    leverage = inv.diagonal(dim1=1,dim2=2) - inv.sum(2)*intercept
    oof = y[None,:]-weights/leverage.clamp_min(1.e-7)
    oof = oof-(y.sum()-y)[None,:]/max(n-1,1)
    shift = oof.mean(1)
    oof = oof-shift[:,None]
    scale = _rms(oof,1,False).clamp_min(.0003)
    oof = oof/scale[:,None]
    r = oof @ y / max(n,1)
    # Keep the regularization mixture diffuse for a noisy or small sample.
    wt = ((r-r.mean())*min(11.,math.sqrt(n)*.5)+
          r.new_tensor([-.45,.22,0.])).softmax(0)
    norm = _rms(wt@oof,0).clamp_min(.25)
    mult = wt/(scale*norm)
    coef = mult @ weights
    bias = mult @ (offset-shift)
    return (wt@oof)/norm, (coef,bias)


def _shrink(z):
    # Continuous winsorization leaves the central part almost unchanged.
    return z/(1.+.043*z.square()).sqrt()


def _combine(z,y,prior):
    # Shrink each estimated correlation toward the pooled evidence of
    # similar predictions. Allocate mass by evidence and by contribution
    # after removing redundant predictions. Every step is analytic.
    n = z.size(0)
    q = y.mean().clamp(.01,.99)
    target = (y-q)/(q*(1-q)).sqrt()
    z = _shrink(z)
    loc = z.mean(0)
    sd = _rms(z-loc,0,False).clamp_min(.05)
    z = (z-loc)/sd
    R = z.T@z/n
    r = z.T@target/n
    prior = prior/prior.sum()
    S = R.clamp(0,1).pow(3)*prior[None,:]
    corr = .79*r+.21*(S@r)/S.sum(1).clamp_min(1.e-6)
    temp = min(14.,.87*math.sqrt(n))
    logits = prior.log()+temp*corr
    w = logits.softmax(0)
    for _ in range(5):
        # Discount covariance with the existing committee. Set the
        # discount by a conservative estimate of its overall signal.
        a = R @ w
        eff = ((corr@w-.5/math.sqrt(n)).clamp_min(0)/
               (w@a).clamp_min(.16)).clamp_max(.86)
        u = (logits - (.60*temp*eff)*a).softmax(0)
        w = .52*w+.48*u
    score = z@w
    # Shared-variance Gaussian discriminant gives a prior correction in
    # units of the final score. Shrink on small samples and temper when
    # the variance model is uncertain. Balanced labels need no shift.
    m1 = (score*y).sum()/y.sum().clamp_min(1)
    m0 = (score*(1.-y)).sum()/(1.-y).sum().clamp_min(1)
    var = (score-(m0+(m1-m0)*y)).square().mean().clamp_min(.01)
    sep = ((m1-m0)-.6/math.sqrt(n)*var.sqrt()).clamp_min(.23*var.sqrt())
    imbalance = ((1.-q)/q).log()
    threshold = .5*(m1+m0)+.87*var*imbalance/sep
    return w/sd,threshold+loc@(w/sd)


def fit(x,y):
    y = y.float()
    data = {}
    v,csp = _views(x,data,True,y)
    pred = []
    prior = []
    rules = {}
    centered = _centered(y)
    centered = centered/_rms(centered,0)
    for key,k,p in _kernels(v,x.size(1),x.size(2)):
        if key == 'csp':
            out = csp
        else:
            out,rules[key] = _ridge(k,centered)
        pred.append(out)
        prior.append(p)
    z = torch.stack(pred,1).nan_to_num(0.,0.,0.)
    weights,bias = _combine(z,y,z.new_tensor(prior))
    return data,rules,weights,bias


def predict(q,state):
    data,rules,weights,bias = state
    v,csp = _views(q,data,False)
    pred = []
    for key,k,p in _kernels(v,q.size(1),q.size(2)):
        if key == 'csp':
            out = csp
        else:
            a,b = rules[key]
            out = k @ a + b
        pred.append(out)
    z = torch.stack(pred,1).nan_to_num(0.,0.,0.)
    s = (_shrink(z)@weights-bias).nan_to_num(0.,5.,-5.)
    return torch.stack([-s,s],1)
