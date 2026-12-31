"""Penalized logistic fits of trajectories, temporal persistence and blood-gas contrasts."""
import torch
import math

def clean(z):
    return torch.nan_to_num(z,nan=0.,posinf=0.,neginf=0.)

def summary(x):
    a=x.nanmean(2)
    q=torch.nanquantile(x,x.new_tensor([.12,.5,.88]),dim=2)
    return torch.cat([a,q[0],q[1],q[2],q[2]-q[0],(x-a.unsqueeze(2)).square().nanmean(2).sqrt()],1)

def features(x):
    a,r,s,t=x[:,0],x[:,1],x[:,2],x[:,3]
    bp=torch.where(x[:,4].isfinite(),x[:,4],x[:,7])
    gap=(100-s).clamp(0,30)
    ext=torch.stack([gap,r*gap/10,r+a/5,a/r,bp/a,a/bp,r/s,(t-36.7).abs()],1)
    temp=[]
    for z in [r,s,a,t,r*gap]:
        short=z.reshape(len(z),12,6).nanmean(2)
        half=z.reshape(len(z),2,36).nanmean(2)
        temp.extend([short.diff(dim=1).abs().nanmean(1),short.nanmedian(1).values,half[:,1]-half[:,0],(short-short.nanmean(1,True)).abs().nanmean(1)])
    for z,cuts,sign in [(r,(17.,21.,25.,29.),1),(s,(91.,94.,96.,98.),-1),(t,(36.,37.,38.),1),(a,(85.,105.,125.),1)]:
        for c in cuts:
            m=torch.where(z.isfinite(),(sign*(z-c)>0).float(),float('nan'))
            temp.extend([m.nanmean(1),(m[:,:-1]*m[:,1:]).nanmean(1)])
    med=x.nanmedian(2).values
    fio=med[:,24].clamp(21,100)
    rr,spo,po,pc=med[:,1],med[:,2],med[:,23],med[:,22]
    temp.extend([po/fio,spo/fio,rr*fio/spo,pc/rr,pc*rr,med[:,0]/rr,med[:,17]/med[:,12],(med[:,10]-8.).abs(),(pc-40.).abs(),med[:,0]/(spo+1),rr*(100-spo)])
    v=x[:,:10];occ=x.isfinite().float();rate=occ.sum(-1)
    masks=torch.cat([rate.log1p(),(rate>0).float(),(rate>=2).float(),occ.reshape(len(x),27,3,24).amax(-1).flatten(1)],1)
    before=v[:,:,:24].nanmean(2);after=v[:,:,48:].nanmean(2)
    seq=torch.arange(72,device=x.device)
    msk=v.isfinite().float()
    times=(msk*seq).sum(-1)/msk.sum(-1).clamp_min(1)
    delta=(seq-times.unsqueeze(-1))*msk
    slope=(clean(v)*delta).sum(-1)/(delta.square().sum(-1)+100)
    dynamics=torch.cat([before,after,slope,v.diff(dim=2).abs().nanmean(2),after-before],1)
    return [summary(v),summary(ext),med,masks,dynamics,torch.stack(temp,1)]

def transform(x,stats=None):
    out=[];params=[]
    for i,v in enumerate(features(x)):
        if stats is None:
            a=clean(v.nanmedian(0).values)
            b=clean(torch.nanquantile(v,v.new_tensor([.17,.83]),dim=0))
            sd=clean((v-a).abs().nanmean(0))
            spread=((b[1]-b[0])*.45+.4*sd).clamp_min(.0001)
        else:a,spread,mu,mul=stats[i]
        z=clean((v-a)/spread).clamp(-4.,4.)
        if i!=3:z=torch.cat([z.clamp(-2,2),.52*z.abs().clamp_max(3),.35*torch.tanh(z*3)],1)
        if stats is None:mu=z.mean(0);mul=(z.std(0)+.35).reciprocal()
        out.append([1.,1.,1.7,.65,.55,1.2][i]*(z-mu)*mul)
        params.append((a,spread,mu,mul))
    return torch.cat(out,dim=1).double(),params

def fit(x,y):
    X,params=transform(x)
    h=X.square().sum(1).mean().clamp_min(1.)
    g=X@X.T/h
    d=g.diagonal()
    Y=y.double();eye=torch.eye(len(y),device=x.device,dtype=X.dtype)
    models=[]
    for gamma,lam,pi in [(0.,.14,1.),(.4,.075,2.),(0.,.042,1.)]:
        k=(1-gamma)*g+gamma*torch.exp(g-(d[:,None]+d)*.5)
        fit_w=1+(pi-1)*Y
        base=torch.log((pi*Y.sum()+1)/(len(y)-Y.sum()+1))
        f=base.expand_as(Y)
        for step in range(8):
            pr=f.sigmoid()
            H=(pr*(1-pr)*fit_w).clamp_min(.01)
            rhs=f+fit_w*(Y-pr)/H
            a=torch.linalg.solve(k+eye*(lam/H),torch.stack([rhs,torch.ones_like(rhs)],1))
            b=a[:,0].sum()/a[:,1].sum()
            w=a[:,0]-a[:,1]*b
            f=k@w+b
        models.append((gamma,w,b-math.log(pi)))
    return X,h,d,params,models

def predict(q,state):
    X,h,d,params,models=state
    z,_=transform(q,params)
    g=z@X.T/h
    radial=torch.exp(g-(d+z.square().sum(1,True)/h)*.5)
    return torch.stack([((1-r)*g+r*radial)@w+b for r,w,b in models]).mean(0)
