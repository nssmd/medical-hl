import torch
import math
import torch.nn.functional as F

# ASTRA: trial contrasts in space, time and rhythm.
# The most stable signal in two sessions needn't be the largest. Decompose into
# (i) aligned potentials in the pooled noise metric, (ii) levels and changes
# in band energy, (iii) relative spatial covariance, (iv) asynchronous
# envelope/texture. Each of these has a different bias towards sensor drift.
# Pool their binary discriminants with jackknife agreement estimates.
def _mat(x):
    return x @ x.transpose(-1,-2) / x.size(-1)

def _demean(x,dim=-1):
    return x-x.mean(dim,keepdim=True)

def _rms(x,dim=-1):
    return x.square().mean(dim,keepdim=True).clamp_min(1e-12).sqrt()

def _double(x):
    return _demean(_demean(x,-1),-2)

def _smooth(x,m):
    return F.adaptive_avg_pool1d(x,m)

def _sat(x):
    return x/(1+(x/4).square()).sqrt()

def _white(c,reg):
    e,w=torch.linalg.eigh(c.double())
    a=e.clamp_min(0) + reg*e.mean().clamp_min(1e-10)
    return ((w*a.rsqrt())@w.T).float()

def _unit(x,dims):
    return x/_rms(x,dims)

def _views(x,bank):
    n,d,t=x.shape
    high=(d>=16 and t>=1350)
    short=t<=192
    slim=d<16
    texture=(not short and not high and not slim)
    def keep(fn):
        return bank.keep(fn)
    def add(a,weight,rbf=0.24,stand=.8):
        bank.add(a,weight,rbf,stand)
    def white(a,reg):
        return keep(lambda:_white(_mat(a).mean(0),reg))
    def tr(z):
        return z.transpose(-1,-2)

    # A common location for all trials preserves trial-level DC potentials.
    # Clip extreme points first, and then limit whole-trial influence.
    mu=keep(lambda:x.mean((0,2),keepdim=True))
    x=x-mu
    sd=keep(lambda:_rms(x,(0,2)).clamp_min(1e-7))
    x=(x/sd).clamp(-10,10)
    x=x/(1+_rms(x,(1,2)).square()/10).sqrt()
    a=_demean(x)
    car=_demean(a,1)
    # Split slow changes into polynomial responses, smoothed potentials,
    # and innovations whitened also along the time axis.
    m=min(t,20 if short else 28)
    low=_smooth(x,m)
    z=_demean(low)
    u=torch.linspace(-1,1,m,device=x.device)
    w=white(a,0.026 if short else .055)
    p=white(z,.075)
    q=white(tr(z),.20)
    # Half-whitened potentials: concurrent common offsets can be informative.
    v=(p@low)*.65 + .35*low/_rms(low,(1,2)).clamp_min(.45)
    wlow=w@low
    ramp=u/u.square().mean()
    level=low.mean(-1)
    change=(z*ramp).mean(-1)
    early=low[:,:,:max(1,m//5)].mean(-1)
    late=low[:,:,-max(2,m//4):].mean(-1)
    # A low-dimensional set of movement-locked contrast functions.
    def atoms(y):
        return torch.stack([y.mean(-1), (y*ramp).mean(-1),
                    y[:,:,-m//4:].mean(-1),y[:,:,m//3:2*m//3].mean(-1),
                    y[:,:,-2:].mean(-1)-y[:,:,:3].mean(-1)],-1)
    scale=1.45 if short else (1.8 if slim else (.4 if high else .085))
    add(low,scale*.67,.18,.44)
    add(z,scale*.46,.2,.44)
    add(v,scale, .18, .34)
    add(wlow,scale*1.52,.15,.30)
    add(p@z@q,scale*.86,.17,.29)
    add(torch.cat([atoms(v),atoms(wlow)],2),scale*1.37,.18,.65)
    add(level,scale*.6,.22,.6)
    add(torch.cat([late-early,change],1),scale*.58,.25,.57)
    add(torch.cat([late,level,low[:,:,m//2:].mean(-1)],1),scale*.6,.30,.63)
    # Compare direction rather than amplitude in the smooth topographies.
    add(_unit(_demean(wlow),(1,2)),scale*.64,.19,.28)
    if short or slim:
        # Spatial referencing with a noise estimate from fast innovations.
        h=white(x.diff(dim=-1),.068)
        add(h@low,scale*.72,.16,.35)
        add(h@z@q,scale*.67,.16,.40)
        add(w@_smooth(x,min(t,m*2)),scale*.83,.20,.42)
        add(torch.cat([wlow[:, :, -m//3:],(p@z)[:,:, -m//3:]],-1),scale*.94,.18,.44)
        add(_demean(low,1),scale*.69,.26,.58)
        add(w@z@q,scale*.86,.16,.24)
        add(_smooth(x,6),scale*.6,.46,.67)
        if slim:
            # Channels can differ in units and signs; include individual
            # slow response shapes and a gain-free trial shape estimate.
            add(_unit(z,2),1.0,.45,.65)
            add(_unit(low,2),1.0,.4,.62)
            add(_smooth(x,3),1.25,.63,.78)
            add(F.avg_pool1d(z,4,2).diff(dim=2),.57,.38)
            add(torch.cat([_smooth(x,5),_smooth(_unit(z,2),5)],2),1.34,.57,.72)

    if not texture:
        # Whiten *separately* for each temporal contrast. The spatial
        # pattern of background activity can be different for a tonic
        # shift, a brief slope and a higher-frequency oscillation.
        # A pooled spatial reference underweights the quiet components.
        def contrast_white(f):
            def build():
                X=_demean(f,0).permute(2,1,0)
                C=_mat(X)
                e,V=torch.linalg.eigh(C.double())
                base=e.mean(1,keepdim=True).clamp_min(1e-9)
                shrink=(e.clamp_min(0)+base*.15).rsqrt()
                return ((V*shrink[:,None,:])@tr(V)).float()
            U=keep(build)
            return torch.bmm(f.permute(2,0,1),U).permute(1,2,0)
        basis=torch.arange(11,device=x.device,dtype=x.dtype)
        time=(torch.arange(t,device=x.device,dtype=x.dtype)+.5)/t
        cosines=torch.cos((time[:,None]*math.pi)*basis[None,:])
        modes=x@(cosines/t)
        joint=contrast_white(modes)
        decay=(1+(.34*basis).square()).rsqrt()
        add(joint*decay,1.3*scale,.14,.26)
        add(joint[:,:,:4],1.08*scale,.17,.28)
        add(joint[:,:,1:7],.91*scale,.17,.28)
        # Noise-normalized contrasts around the end of the trial.
        sizes=[max(1,t*k//20) for k in [1,2,4,7,10]]
        increments=[]
        for m0 in sizes:
            end=x[:,:,-m0:].mean(2)
            increments.extend([end,end-x[:,:,:m0].mean(2),
                            end-x[:,:,-2*m0:-m0].mean(2)])
        endvectors=contrast_white(torch.stack(increments,2))
        add(endvectors,1.22*scale,.15,.3)
        add(torch.cat([joint[:,:,:4],endvectors[:,:,3:9]],2),scale,.15,.3)
        if slim:
            # Compare occupancy, trend and expected direction across
            # neighbouring windows, reducing sensitivity to brief spikes.
            polar=_unit(z,2)
            success=torch.stack([torch.tanh((polar[:,:,r:]-polar[:,:,:-r])*2).mean(2)
                                for r in [2,5,9,15]],2)
            add(torch.cat([success,_smooth(torch.tanh(polar*1.7),5)],2),1.15,.47,.67)
            add(torch.cat([_smooth(z,5),success],2),.93,.41,.70)
    del v,wlow
    # Relative covariance: project through a regularized pooled inverse
    # square root; compress large eigenvalues with a rational approximation
    # to the logarithm. Avoid amplifying poorly estimated off-diagonals.
    idx=torch.triu_indices(d,d,device=x.device)
    eye=torch.eye(d,device=x.device)
    def covariance(c,reg=.08):
        g=c.diagonal(dim1=1,dim2=2)
        power=g.clamp_min(1e-10).log()
        c=c/g.mean(-1).clamp_min(1e-10)[:,None,None]
        b=keep(lambda:_white(c.mean(0),reg))
        cov=b@(c+reg*eye)@b
        # 2 (X-I)/(X+I), with a bit more weight for the larger eigenvalues.
        if d<=32 or bank.n<=470:
            out=torch.linalg.solve_ex(cov+1.32*eye,cov-eye)[0]
        else:
            out=cov/(1+cov.square().mean((1,2),keepdim=True)).sqrt()
        return power,out[:,idx[0],idx[1]]
    def block(a):
        return covariance(_mat(a))
    rawp,rawc=block(a)
    diffp,diffc=block(x.diff(dim=2))
    subp,subc=block(z)
    add(torch.cat([rawp,diffp,subp],1),.91,.51)
    add(torch.cat([rawc,diffc],1),.77,.36,.53)
    add(rawc,.85,.36,.42)
    add(subc,.7 if not texture else .2,.31,.48)
    add(torch.cat([subc,rawc,diffc],1),.65,.32,.51)
    # Frequencies represented in cycles per recording. For longer
    # recordings assume an event of a few seconds sampled at higher rates.
    if short:
        edges=[1,3,5,8,12,17,24,33,45,63,90]
    elif high:
        edges=[2,12,23,35,50,69,95,129,180,240,330,438,580,760,960,1260,1600]
    else:
        edges=[1,3,7,14,22,31,45,63,90,125,174,238,330,460,640,860,1200]
    edges=[k for k in edges if k<t//2]
    edges.append(t//2+1)
    def fourier(y):
        return torch.fft.rfft(y.contiguous(),dim=-1,norm='ortho')
    # For each band get robust power, spatial information, and a
    # contrast against both its neighbours. Trim narrow interference
    # lines at frequencies with abnormally high power across sensors.
    taper=torch.hann_window(t,periodic=False,device=x.device).sqrt()
    spec=fourier(a*taper)
    energy=spec.abs().square()
    if t>=256:
        def gain():
            avg=energy.mean((0,1))
            local=F.avg_pool1d(avg[None,None],17,1,8).flatten()
            return (2.6*local/avg.clamp_min(1e-10)).clamp(.07,1).sqrt()
        spec=spec*keep(gain)
    pc=[]
    pr=[]
    pw=[]
    cc=[]
    ranges=list(zip(edges[:-1],edges[1:]))
    for l,r in ranges:
        g=spec[:,:,l:r]
        if high:
            # Referencing suppresses changes in the common lead.
            raw=torch.view_as_real(g).flatten(2)
            c=_mat(_demean(raw,1))
            pa=raw.square().mean(2).clamp_min(1e-10).log()
        else:
            raw=torch.view_as_real(g).flatten(2)
            c=_mat(raw)
            pa=_demean(raw,1).square().mean(2).clamp_min(1e-10).log()
        trace,vector=covariance(c,.18 if r-l<d else .083)
        pc.append(trace)
        pr.append(pa)
        pw.append((w@c@w).diagonal(dim1=1,dim2=2).clamp_min(1e-10).log())
        cc.append(vector)
    del spec, energy, raw, g
    A,B,H=[torch.stack(arr,2) for arr in (pc,pr,pw)]
    def avgp(arr):
        return torch.logsumexp(arr,dim=2)
    def fields(arr):
        return torch.cat(arr,dim=1)
    k=len(ranges)
    rscale=1.42 if high else (.29 if short else (.55 if slim else .94))
    add(A,rscale,.36)
    add(_demean(A,1),rscale,.35)
    add(_double(A),rscale*.87,.28)
    add(_demean(A,2),rscale*.83,.35)
    add(torch.cat([A,B,H],1),rscale*.86,.31)
    add(_double(H),rscale*.58,.29)
    add(fields(cc),rscale,.32,.51)
    add(fields(cc[:max(k//2,1)]),rscale*.69,.32,.53)
    add(fields(cc[max(k//2,1):]),rscale*.68,.32,.53)
    if not high:
        del cc
    if not short:
        # Modulation spectrum after removing a local trend.
        fine=F.avg_pool1d(a,9,1,padding=4,count_include_pad=False)
        env=_smooth((a-fine).square(),10).clamp_min(1e-9).log()
        del fine
        add(env,.48,.43)
        add(_double(env),.44,.4)
    if high:
        # Group bins at different resolutions. Temporal contrasts and
        # spatial double-centering cancel session-specific electrode gains.
        for lo,hi in [(1,7),(6,12),(8,14)]:
            add(_demean(A[:,:,lo:hi],1),1.36,.24)
            add(_double(A[:,:,lo:hi]),1.1,.25)
            add(fields(cc[lo:hi]),1.13,.26,.51)
        del cc
        def broad(A):
            return torch.stack([avgp(A[:,:,l:r]) for l,r in
                       [(1,4),(4,6),(6,8),(8,12),(12,14)]],-1)
        for signals in [A,B,H]:
            coarse=broad(signals)
            add(_double(coarse),1.16,.19)
            # Contrast low beta and high gamma against nuisance bands.
            contrast=torch.stack([coarse[:,:,1]-coarse[:,:,3],
                        coarse[:,:,3]-coarse[:,:,4],
                        coarse[:,:,0]-coarse[:,:,3]],2)
            add(_demean(contrast,1),1.24,.2)
        # Short-time power. Relative changes from first to later times
        # isolate the spatial pattern of task-locked desynchronization.
        win=t//3
        bands=[(3,8),(8,14),(14,29),(29,45),(53,94),(103,145),(153,220),(221,360)]
        def frames(x):
            maps=[]
            for j in range(5):
                p=(t-win)*j//4
                segment=_demean(x[:,:,p:p+win])
                E=fourier(segment*torch.hann_window(win,device=x.device)).abs().square()
                maps.append(torch.stack([E[:,:,l:r].mean(-1) for l,r in bands],-1))
            return torch.stack(maps,2).clamp_min(1e-10).log()
        # Remove the stationary electrode response by projecting out
        # the linear part of log power against log frequency. Relative
        # flattening in the middle of the spectrum is then visible even
        # with a different gain and spectral slope in every electrode.
        def whiten_slope(y):
            freq=torch.tensor([math.log(.5*(l+r)) for l,r in ranges],device=x.device)
            centered=_demean(freq)
            ramp=(y*centered).sum(-1,keepdim=True)/centered.square().sum()
            return _double(y-ramp*centered)
        add(whiten_slope(A),1.51,.26)
        add(whiten_slope(B),1.07,.26)
        for b in [car,a]:
            f=frames(b)
            delta=f[:,:,2:,:].mean(2)-f[:,:,0,:]
            add(_demean(_demean(f,2),1),1.18,.22)
            add(_demean(delta,1),1.48,.22)
            add(_double(delta),1.13,.20)
            add(_demean(f.mean(2),1),1.07,.28)
            add(_double(f.mean(2)),1.53,.26)
            add(_double(f[:,:,2:,:].mean(2)),1.48,.23)
    if texture:
        # For sound-like matrices use orderless summaries. A periodic
        # transient and a stationary noise floor may have identical power,
        # but differ in conditional envelope shape and texture.
        def describe(y):
            vals=y.sort(dim=-1).values
            cutoff=[int(f*(t-2)) for f in [.02,.09,.25,.5,.75,.91,.98]]
            return torch.cat([vals[:,:,cutoff],_rms(y),_rms(y.diff(dim=2)),
                    _rms(_demean(y)),y.mean(2,keepdim=True)],2)
        add(describe(x),2.94,.54)
        add(describe(car),1.6,.5)
        add(describe(a),1.7,.46)
        add(torch.cat([level,rawp,diffp],1),2.37,.5)
        add(level,1.17,.56)
        add(_demean(level,1),1.13,.51)
        def gate(y,b):
            u=_unit(_demean(b),2)
            def mean(z,v):
                return (z*v.softmax(2)).sum(2)
            s=mean(y,u)
            quiet=mean(y,-u)
            on=mean(y,u*2)
            return torch.stack([s,quiet,on,s-quiet,on-s],2)
        for b in [a.mean(1,keepdim=True),_rms(a,1),_rms(car,1)]:
            add(gate(x,b),1.48,.48)
            add(gate(a,b),1.18,.51)
        # Lagged increments at several scales measure pulse width.
        lags=[1,2,4,7,11,16,23,33,48,69,102,140]
        offsets=torch.stack([_rms(a[:,:,l:]-a[:,:,:-l])[:,:,0] for l in lags],-1)
        add(offsets,1.4,.57)
        add(_demean(offsets.clamp_min(1e-7).log(),2),1.26,.48)
        add(_rms(x,2).squeeze(2),.9,.55)
        power={j:_mat((x[:,:,j:]-x[:,:,:-j])) for j in [1,6,23]}
        add(torch.cat([c[:,idx[0],idx[1]] for c in power.values()],1),1.27,.51,.68)

class _Bank:
    # Fixed statistics for the signal transforms are shared by train and
    # query. Saving only sufficient information for each dot product makes
    # it possible to discard the intermediate covariances.
    def __init__(self,params=None,heads=None,n=None):
        self.params=params
        self.heads=heads
        self.fitting=params is None
        self.i=0
        self.j=0
        self.n=n
        self.gram=[]
        self.weights=[]
        self.scores=[]
        if self.fitting:
            self.params=[]
            self.heads=[]

    def keep(self,compute):
        if self.fitting:
            self.params.append(compute())
        result=self.params[self.i]
        self.i+=1
        return result

    def add(self,v,weight,rbf,stand):
        n=v.shape[0]
        v=v.reshape(n,-1)
        # For larger splits cap the storage used by wide covariance
        # families by pooling neighbouring scales at measurement time.
        if self.n>460 and v.size(1)>5400:
            width=v.size(1)
            m=(width+5399)//5400
            v=F.pad(v,(0,(-width)%m)).view(n,m,-1).mean(1)
        if self.fitting:
            a=v.mean(0)
            variance=(v-a).square().mean(0)
            # Geometric interpolation between correlation and covariance.
            # The floor prevents an inactive electrode from dominating.
            base=variance.mean().clamp_min(1e-11)
            b=(base*(.01+variance/base).pow(stand)).rsqrt()
            z=_sat((v-a)*b)
            c=z.mean(0)
            scale=(z-c).square().sum(1).mean().clamp_min(.001).rsqrt()
            z=(z-c)*scale
            g=z@z.T
            norm=z.square().sum(1)
            k=(1-rbf)*g+rbf*(g-.5*(norm.unsqueeze(0)+norm.unsqueeze(1))).clamp_max(0).exp()
            offset=k.mean(0)
            k=k-offset[:,None]-offset[None,:]+offset.mean()
            self.heads.append((a,b,c,scale,z,norm,offset))
            self.gram.append(k)
            self.weights.append(weight)
        else:
            a,b,c,scale,z,norm,offset,alpha=self.heads[self.j]
            test=(_sat((v-a)*b)-c)*scale
            g=test@z.T
            d=test.square().sum(1)[:,None]+norm
            k=(1-rbf)*g+rbf*(g-.5*d).clamp_max(0).exp()
            margin=((k-offset)@alpha).flatten()
            # A view far outside the training cloud is downweighted.
            novelty=(test.square().sum(1)/(1e-6+norm.mean())).clamp_min(1)
            self.scores.append(4*torch.tanh(margin/4)/novelty.pow(.25))
        self.j+=1

def _loo(G,y,weights):
    # Compute exact leave-one-out residuals with a free intercept, using
    # the diagonal of the centered precision matrix. Mix two shrinkages
    # before estimating competence so that model selection has fewer
    # opportunities to fit accidental correlations.
    n=y.shape[0]
    eye=torch.eye(n,device=y.device)
    def compute(k,lam):
        A=torch.linalg.inv_ex(k+lam*eye)[0]-1/(lam*n)
        alpha=A@y
        p=y-alpha/A.diagonal(dim1=1,dim2=2).clamp_min(1e-8)
        p=_demean(p)
        sd=_rms(p).clamp_min(.032)
        return p/sd,alpha/sd
    logits=[]
    coeff=[]
    block=max(2,min(24,5500000//(n*n)))
    for i in range(0,len(G),block):
        k=torch.stack(G[i:i+block])
        pred1,a1=compute(k,.67)
        pred2,a2=compute(k,5.4)
        z=.47*pred1+.53*pred2
        norm=_rms(z).clamp_min(.10)
        logits.append(z/norm)
        coeff.append(_demean((.47*a1+.53*a2)/norm))
    S=torch.cat(logits)
    alpha=torch.cat(coeff)
    # Reduce excessive influence of single difficult trials on correlation.
    S=4*torch.tanh(S/4)
    S=_unit(_demean(S),1)
    R=S@S.T/n
    r=S@y/n
    prior=torch.tensor(weights,device=y.device)
    prior=prior/prior.sum()
    # Empirical shrinkage to the typical performance of other views with
    # similar predictions. Thus a lucky specialist faces extra skepticism.
    neighbors=R.clamp_min(0).square()*prior
    rloc=(neighbors@r)/neighbors.sum(1).clamp_min(1e-7)
    quality=.67*r+.33*rloc
    pi=prior*(quality*min(9.0,.49*math.sqrt(n))).exp()
    pi=pi/pi.sum()
    # Weighted ridge stacking. The diagonal penalty prevents a large clique
    # of correlated descriptions from outvoting all other information.
    positive=(quality+.055).clamp_min(.022)
    mix=torch.linalg.solve(R+.41*torch.diag(1/pi.clamp_min(1e-7)),positive)
    mix=mix.clamp_min(0)+.036*pi
    mix=mix/mix.sum()
    score=mix@S
    norm=_rms(score).clamp_min(.1)
    return alpha,mix/norm,score/norm

def fit(x,y):
    n,d,t=x.shape
    # Reserve headroom for the FFT work buffers on unusually large splits.
    # Average adjacent samples if necessary, preserving the recording span.
    cap=56000000 if n<=460 else 24500000
    t1=min(t,max(30,cap//(n*d)))
    if t1!=t:
        x=_smooth(x,t1)
    bank=_Bank(n=n)
    _views(x,bank)
    p=y.float().mean().clamp(.002,.998)
    target=(y.float()-p)/(p*(1-p)).sqrt()
    alpha,mix,train=_loo(bank.gram,target,bank.weights)
    heads=[h+(coef,) for h,coef in zip(bank.heads,alpha.unbind(0))]
    # Correct the threshold for unequal training frequencies by using a
    # shared-variance model of the pooled LOO discriminant. Subtract an
    # allowance for selecting the stronger views on finite data.
    gap=(train@target)/n/(p*(1-p)).sqrt()
    gap=(gap-.75/math.sqrt(n)).clamp(.10,2.3)
    noise=(1-p*(1-p)*gap.square()).clamp_min(.2)
    threshold=(.5-p)*gap+noise*((1-p)/p).log()/gap
    return bank.params,heads,mix,threshold,t1,n

def predict(q,state):
    params,heads,mix,threshold,t,n=state
    if t!=q.size(-1):
        q=_smooth(q,t)
    bank=_Bank(params,heads,n)
    _views(q,bank)
    score=mix@torch.stack(bank.scores)-threshold
    return torch.stack([-score,score],1)
