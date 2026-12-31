import torch, math
import torch.nn.functional as F

# Classify through distances between distributions of local trajectories.
# Captures, separately, what occurs, what precedes it and how it changes
# the other channels. Each view supplies a deleted-case prediction and
# is scored for complementarity to the existing predictions.

def _flat(*args):
    return torch.cat([z.flatten(1) for z in args],1)

def _center(x):
    return x-x.mean(-1,True)

def _unit(x):
    v=_center(x)
    return v/(v.square().mean(-1,True)+1.e-9).sqrt()

def _low(x,k):
    return F.avg_pool1d(x,k*2+1,1,k,count_include_pad=False)

def _bins(x,b):
    return F.adaptive_avg_pool1d(x,b)

def _cov(x):
    z=_center(x)
    return (z@z.mT)/x.shape[-1]

def _upper(x):
    a,b=torch.triu_indices(x.shape[-1],x.shape[-1],device=x.device)
    return x[...,a,b]

def _desc(x):
    return _flat(x.mean(2),x.std(2),x.abs().mean(2),x.abs().amax(2),
                 _upper(_cov(_unit(x))))

def _sketch(x):
    # Delay-cloud quantiles with random spatial projection and fixed moments.
    n,d,t=x.shape
    rng=torch.Generator(device=x.device).manual_seed(1973+d)
    w=torch.randn((24,d),device=x.device,generator=rng)
    w=torch.cat([torch.eye(d,device=x.device),F.normalize(w,dim=1)],0)
    a=w@x
    qs=a.new_tensor([.008,.025,.07,.18,.33,.5,.67,.82,.93,.975,.992])
    def feat(z):
        return torch.quantile(z,qs,dim=2).permute(1,2,0).flatten(1)
    desc=[feat(a)]
    for lag in sorted(set(max(1,int(t*k)) for k in (.002,.01,.033,.09,.21))):
        l=a[:,:,:-lag];r=a[:,:,lag:]
        # Signed difference, contrast, and nonlinear contrast measure
        # different aspects of the underlying transition distribution.
        desc.append(_flat(feat(r-l),feat((r-l)*(r+l)),feat(r*l)))
    return torch.cat(desc,1)

def _ecg(x):
    n,d,t=x.shape
    rate=t/5
    v=_unit(x-_low(x,int(rate*.27)))
    delta=F.pad(v.diff(dim=-1),(1,0))
    energy=_low(delta.square().mean(1,True),max(1,int(rate*.026)))
    size=int(rate*.24)
    peak=F.max_pool1d(energy,2*size+1,1,size)
    q=torch.quantile(energy,.975,dim=-1,keepdim=True)
    amp=(energy.float()/(q+1.e-7)).clamp(0,2)
    mark=(amp>.32)&(energy==peak)
    sparse=mark.float()*amp.sqrt()
    z=torch.arange(t,device=x.device)
    intervals=(z[None,None]+1)-torch.cummax(torch.where(mark,z+1,0),dim=-1).values
    rr=F.pad(intervals[:,:,:-1],(1,0))+1
    mask=mark&(rr<1.9*rate)&(rr>.24*rate)
    f=rr.float()/rate
    # Sample at and between detections. For short traces, include
    # quantile-based features that do not need complete intervals.
    rrhist=torch.exp(-((f[...,None]-torch.linspace(.26,1.55,22,device=x.device))/.074).square())
    ratefeat=(rrhist*mask[...,None]).sum(2)
    qs=x.new_tensor([.01,.07,.2,.35,.5,.65,.8,.93,.99])
    def stats(a):return torch.quantile(a,qs,dim=-1).permute(1,2,0)
    beat=[]
    for b in [sparse,energy,delta.abs().mean(1,True),v.abs().mean(1,True)]:
        a=_unit(b)
        ac=torch.fft.irfft(torch.fft.rfft(a,n=2*t).abs().square(),n=2*t)[...,:t]/t
        l=ac[...,int(.28*rate):int(1.5*rate)]
        beat.extend([_bins(l,64),F.adaptive_max_pool1d(l,32),l.amax(-1),l.argmax(-1).float()/t])
    yield .92,_flat(*beat,ratefeat,_bins(energy,12),stats(energy))
    # Suppress sharp events to compare residual irregularity.
    suppress=1.-F.max_pool1d(mark.float(),2*int(.085*rate)+1,1,int(.085*rate))
    y=(v*suppress)
    p=torch.fft.rfft(y).abs().square()
    p=(p/p.sum(-1,True).clamp_min(1.e-6)).sqrt()
    yield .8,_flat(_bins(p[...,:min(96,t//2)],32),_bins(p[...,14:60],17),
                   p[...,14:60].argmax(-1).float(),p[...,14:60].amax(-1))
    out=[]
    for s in (v,y,delta*suppress,x-_low(x,int(rate*.07)),_low(x,int(.15*rate))):
        env=_low(s.square(),max(int(.05*rate),1)).sqrt()
        out.extend([stats(s),stats(s.abs()),stats(env),_upper(_cov(s))])
    yield 1.2,_flat(*out)
    # Describe the relative phase slopes of the first four harmonics.
    v=torch.fft.rfft(_unit(energy))
    freq=torch.arange(3,15,device=x.device)
    rh=[]
    for k in range(1,5):
        rh.append((v[...,freq].pow(k)*v[...,freq*k].conj()).angle())
        rh.append(v[...,freq*k].abs().log1p())
    yield .44,_flat(*rh)

def _brain(x):
    n,d,t=x.shape
    dense=d>=40 and t>1200
    rate=1000 if dense else 256
    yield 1.4,_flat(_bins(x,12),_bins(x,36))
    yield .95,_flat(_bins(_center(x),24),_bins(_center(x).diff(dim=-1),9))
    # Tangents around the trial-average covariance are whitened at fit,
    # never by pooled test statistics. Band-to-band contrasts reduce gain.
    spans=[(0,2),(2,5),(5,10),(9,16),(16,30),(30,55)]
    if dense:spans=[(4,8),(7,12),(9,15),(12,19),(16,24),(21,30),(28,41),(45,85),(65,105)]
    if t<180:spans=[(1,12),(8,32),(18,64)]
    v=_center(x)
    if dense:v=v-v.mean(1,True)
    Z=torch.fft.rfft(v)
    logs=[];sig=[];coh=[]
    for lo,hi in spans:
        a=max(1,int(t*lo/rate));b=min(t//2+1,max(a+1,int(t*hi/rate)+1))
        ff=Z[...,a:b]
        C=(ff@ff.mH).real
        p=C.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-6)
        root=p.rsqrt()
        logs.append(p.log())
        coh.append(_upper(C*root[:,None,:]*root[:,:,None]))
        scale=p.mean(-1)[:,None,None]
        C=C/scale
        # Matrix log through the first two odd terms of the Cayley expansion.
        I=torch.eye(d,device=x.device)
        h=I-2*torch.linalg.inv_ex(C+I)[0]
        sig.append(_upper(h+(h@h@h)/3))
    lp=torch.stack(logs,-1)
    yield 1.3,_flat(lp)
    yield 1.4,_flat(_center(lp),lp-lp.mean(1,True))
    yield 1.2,_flat(*sig)
    yield .85,_flat(*coh)
    if dense:
        yield 1.,_flat(*sig[1:6])
        yield 1.,_flat(_center(lp[:,:,1:6]),lp[:,:,1:6]-lp[:,:,1:6].mean(1,True))
        # Muscle activity above 50 Hz and event-related attenuation.
        windows=v.unfold(2,max(20,t//4),max(1,t//8))
        amp=torch.fft.rfft(windows).abs().square()
        contrast=[]
        for l,r in [(5,12),(12,28),(30,46),(56,110)]:
            b=amp[...,int(l*t/4000):int(r*t/4000)+1].mean(-1).clamp_min(1.e-7).log()
            contrast.extend([b,_center(b),b-b.mean(1,True)])
        yield 1.2,_flat(*contrast)

def _pieces(x):
    n,d,t=x.shape
    z=_unit(x)
    v=F.pad(x.diff(dim=-1),(1,0))
    yield .96,_flat(_desc(x),_desc(v))
    if d<=5 and t>400:
        yield from _ecg(x)
    if d>=6 and (d<40 or t>1200):
        yield from _brain(x)
    if d<=12 or t<=600:
        yield .66,_flat(_bins(z,24),_bins(z.abs(),12))
        yield .92,_sketch(z)
        yield .88,_sketch(_unit(v))
        yield .66,_flat(_desc(_low(x,4)),_desc(_low(v,3)))
        ac=torch.fft.irfft(torch.fft.rfft(z).abs().square(),n=t)/t
        yield .84,_flat(_bins(ac[...,:t//2],40),_bins(torch.fft.rfft(z).abs().log1p(),48))
        if d<6:
            yield 1.25,_sketch(x)
            yield .62,_flat(_bins(x,12),_bins(x.abs(),12))
    else:
        yield .54,_flat(_desc(_low(v,6)),_desc(_low(v,16)))
    if d>=40 and t<1200:
        a=x.abs().mean(1,True)
        yield 1.,_flat(_sketch(_unit(a)),_desc(x.diff(dim=1)))
        yield .86,_flat(_desc(x-_low(x,7)),_desc(x-_low(x,40)))

def _block(a,params=None):
    a=torch.nan_to_num(a).double().clamp(-1.e8,1.e8)
    if params is None:
        mu=a.median(0).values
        sd=(a-mu).abs().mean(0)
        scale=(sd+.08*sd.mean()).clamp_min(1.e-7)
        params=mu,scale
    m,s=params
    z=((a-m)/s).clamp(-4.,4.)
    return F.normalize(z,dim=-1),params

def _maps(z,b):
    v=z@b.T
    return (v, (.3*v+(.7*torch.exp((v-1.)*1.85))))

def fit(x,y):
    n=len(x)
    T=F.one_hot(y).double()
    prior=T.mean(0)
    H=torch.eye(n,device=x.device,dtype=torch.float64)
    weights=[];out=[];refs=[]
    for strength,feature in _pieces(x):
        z,params=_block(feature)
        slopes=[]
        for K in _maps(z,z):
            for reg in [.17,1.3]:
                Q=torch.linalg.inv_ex(K+reg*H)[0]
                v=Q.sum(0)
                Q=Q-torch.outer(v,v)/v.sum()
                slope=Q@T
                intercept=(T-K@slope).mean(0)
                train=T-slope/Q.diag()[:,None]
                std=(train-prior).square().mean().sqrt().clamp_min(.035)
                pred=((train-prior)/std).clamp(-4,4)
                out.append(pred)
                slopes.append((slope,intercept,std))
                weights.append(strength)
        refs.append((z,params,slopes))
    # Penalize duplicate views and use prediction margins as evidence.
    target=T-prior
    L=torch.stack(out)
    A=L.flatten(1)
    cor=F.normalize(A,dim=1)@F.normalize(target.flatten(),dim=0)
    gram=A@A.T/A.shape[1]
    rho=A.new_tensor(weights)
    prob=(cor*min(10.,.91*math.sqrt(n))+rho.log()).softmax(0)
    # Positive coefficient search with shrinkage towards equal view weights.
    avg=prob.clone()
    for _ in range(12):
        penalty=gram@avg
        p=(prob.log()-penalty*1.25).softmax(0)
        avg=.7*avg+.3*p
    return refs,avg,prior

def _eval(x,state):
    refs,weights,prior=state
    scores=prior*.8
    i=0
    for (z,params,slopes),(_,feature) in zip(refs,_pieces(x)):
        q,_=_block(feature,params)
        for j,K in enumerate(_maps(q,z)):
            for slope,bias,std in slopes[j*2:j*2+2]:
                scores=scores+weights[i]*((K@slope+bias-prior)/std).clamp(-4.,4.)
                i+=1
    return scores

def predict(q,state):
    out=[]
    for a in q.split(24):
        out.append(_eval(F.pad(a,(0,0,0,0,0,24-len(a)),value=.0001),state)[:len(a)])
    return torch.cat(out)

