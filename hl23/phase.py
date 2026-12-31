"""Contrast a narrowband spatial relation against its own local spectral background.
The quadrature term retains directional delays that disappear from power. A second
family of signed temporal contrasts handles cues locked to the start of a trial.
"""
import torch
import math
import torch.nn.functional as F

def _white(c, amount):
    e, v = torch.linalg.eigh((c+c.T)*.5)
    e = e.clamp_min(1.e-10)
    return (v*(e+amount*e.mean()).rsqrt())@v.T

def _avg(x, size):
    return F.adaptive_avg_pool1d(x, size)

def _spectral(u, spans):
    result=[]
    for s in u.split(24):
        spec=torch.fft.rfft(s,dim=-1,norm='ortho')
        parts=[]
        for l,h in spans:
            v=spec[:,:,l:h]
            a,b=v.real.contiguous(),v.imag.contiguous()
            corr=a@a.mT+b@b.mT
            lag=b@a.mT-a@b.mT
            parts.append(torch.stack((corr,lag),1)/(h-l))
        result.append(torch.stack(parts,1))
    return torch.cat(result)

def _features(x, bank, train):
    n,d,t=x.shape
    x=((x-bank['center'])/bank['scale']).clamp(-9.,9.)
    m=x.mean(2,True)
    a=x-m
    energy=a.square().mean(2,True).clamp_min(1.e-7).sqrt()
    u=(a/energy).clamp(-6.,6.)
    aligned=(bank['spatial']@x)
    yield 'shape',_avg(aligned,min(t,21)),2.
    yield 'trace',_avg(x,min(t,14)),1.6
    yield 'short',_avg(bank['spatial']@a,min(t,35)),1.2
    yield 'slope',_avg(aligned,min(t,13)).diff(dim=2),1.
    yield 'level',torch.cat([m,energy.log()],2),1.3
    yield 'drift',torch.cat([_avg(a,6),_avg(x,6).diff(dim=-1)],2),1.3
    yield 'parts',_avg(u,min(t,11)),1.2
    yield 'variation',_avg(x.diff(dim=-1).square(),8).clamp_min(1.e-7).log(),.75
    yield 'tails',torch.quantile(x,x.new_tensor([.02,.1,.5,.9,.98]),dim=2).transpose(0,1),.7
    # Geometric octaves plus overlapping half-octaves with a minimum bandwidth.
    cuts=[1,3,6,10,16,24,34,48,68,96,140,205,300,450,675,1000,1500]
    cuts=[k for k in cuts if k<t//2]+[t//2+1]
    spans=[(l,h) for l,h in zip(cuts,cuts[1:]) if h-l>=2]
    cov=_spectral(a,spans)
    diag=cov[:,:,0].diagonal(dim1=-2,dim2=-1).clamp_min(1.e-8)
    yield 'color',diag.log(),1.
    yield 'color contrast',diag.log().diff(dim=1),.75
    # Whiten each band and compare immediate neighbors. Keep trace for
    # the unnormalized channels and remove trace for relative connectivity.
    all_re=[];all_im=[];chan=[];normal=[]
    for j,(l,h) in enumerate(spans):
        c=cov[:,j,0]
        denom=diag[:,j].mean(1,True).unsqueeze(2)
        c=c/denom
        if train:bank[j]=_white(c.mean(0),.075)
        w=bank[j]
        z=w@c@w
        shift=w@(cov[:,j,1]/denom)@w
        # Tangent map about isotropy with a rational logarithm approximation.
        eye=torch.eye(d,device=x.device)
        solved=torch.linalg.solve(z+.42*eye,z-eye)
        z=(solved+solved.mT)*.5
        all_re.append(z)
        all_im.append(shift/(1+shift.abs()))
        normal.append((w@c@w).diagonal(dim1=-2,dim2=-1).clamp_min(1.e-6).log())
        chan.append(diag[:,j].log())
    re=torch.stack(all_re,1);im=torch.stack(all_im,1)
    yield 'whitened power',torch.stack(normal,1),1.
    yield 'common geometry',re.mean(1),1.1
    yield 'common delay',im.mean(1),.5
    for j,(l,h) in enumerate(spans):
        if l>175 and d>=40:continue
        rel=1.4 if 10<=l<=68 else .55
        idx=[k for k in [j-1,j+1] if 0<=k<len(spans)]
        yield ('cov',j),re[:,j],rel
        yield ('lag',j),im[:,j],rel*.42
        yield ('difference',j),re[:,j]-re[:,idx].mean(1),rel*.6
        yield ('slope',j),torch.cat([chan[j],normal[j]],1),rel*.42

def _view(v,param=None):
    v=v.flatten(1)
    if param is None:
        center=v.mean(0)
        std=v.std(0,unbiased=False)
        param=(center,(std+.12*std.mean()+1.e-6).reciprocal())
    z=((v-param[0])*param[1]).clamp(-4.,4.)
    return z/(z.square().sum(1,True)+.08*z.shape[1]).sqrt(),param

def _kernel(a,b):
    s=a@b.T
    return .69*s+.31*(1.+s).square()/4.

def fit(x,y):
    n,d,t=x.shape
    center=x.mean((0,2),True)
    scale=x.std((0,2),keepdim=True).clamp_min(1.e-9)
    u=((x-center)/scale).clamp(-6,6)
    W=_white((u@u.mT).mean(0)/t,.11)
    del u
    bank={'center':center,'scale':scale,'spatial':W}
    models={}; kin=[]; priors=[]
    for key,v,wt in _features(x,bank,True):
        z,p=_view(v)
        models[key]=(z,p);priors.append(wt)
        kin.append(_kernel(z,z))
    K=torch.stack(kin).double()
    target=2*y.double()-1.
    regs=target.new_tensor([.025,.25,2.5])
    eye=torch.eye(n,device=x.device,dtype=torch.float64)
    inv=torch.linalg.inv(K[:,None,:,:]+regs[:,None,None]*eye)
    v=inv.sum(-1)
    inv=inv-v.unsqueeze(-1)*v.unsqueeze(-2)/v.sum(-1,True).unsqueeze(-1)
    alpha=inv@target
    oof=target-alpha/inv.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-12)
    offsets=(target-(K[:,None]@alpha.unsqueeze(-1)).squeeze(-1)).mean(-1)
    scale=oof.std(-1,unbiased=False).clamp_min(.075)
    # Evidence uses bounded centered correlation, discounted for redundant views.
    z=torch.tanh((oof-oof.mean(-1,True))/(1.55*scale.unsqueeze(-1))).flatten(0,1)
    z=F.normalize(z-z.mean(1,True))
    corr=z@F.normalize(target-target.mean(),dim=0)
    prior=(target.new_tensor(priors)[:,None]*target.new_tensor([.24,.44,.32])).flatten()
    corr=corr*math.sqrt(n)
    raw=(prior.log()+1.03*corr).softmax(0)
    vote=raw
    sim=(z@z.T).clamp_min(0.)
    for i in range(9):
        discord=sim@vote
        vote=.55*vote+.45*(raw.log()-discord*1.7).softmax(0)
    post=vote.view_as(scale)/scale
    coef=(post.unsqueeze(-1)*alpha).sum(1)
    b=((offsets-target.mean())*post).sum()+target.mean()*1.75
    return bank,models,coef.float(),b.float()

def predict(q,state):
    bank,models,coef,b=state
    result=[]
    for part in q.split(48):
        total=b.expand(len(part))
        for j,(key,v,_) in enumerate(_features(part,bank,False)):
            a,param=models[key]
            z,_=_view(v,param)
            total=total+_kernel(z,a)@coef[j]
        result.append(torch.stack([-total,total],1))
    return torch.cat(result)
