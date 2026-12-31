# A receptive field is useful for repeated short recordings when its
# distribution stays similar even after the recording is cut in two.
# This algorithm learns a distribution over temporal scales, using only
# paired subsequences of the *training* records. It never matches endpoints.
import torch,math
import torch.nn.functional as F

def _norm(z):
    return (z-z.mean(-1,True))/z.std(-1,keepdim=True).clamp_min(1.e-6)

def _kernels(dev):
    rng=torch.Generator(device=dev).manual_seed(8021)
    w=torch.randn(2,64,8,9,device=dev,generator=rng)
    w=w-w.mean(-1,True)
    return (w/w.abs().sum(-1,True)).reshape(-1,1,9).contiguous()

def _signatures(x,w,d):
    out=[]
    for a in x.split(8):
        v=F.conv1d(a,w,padding=4*d,groups=2,dilation=d)
        v=v.view(len(a),2*64,8,-1)
        mx,ix=v.max(2);im=v.argmin(2)
        def hist(b,i):return b.new_zeros((len(a),128,8)).scatter_add_(2,i,b)/mx.shape[2]
        ones=torch.ones_like(mx)
        # Joint response frequency and positive energy, with separate
        # statistics for maxima and minima within each filter group.
        feature=torch.cat([hist(ones,ix),hist(ones,im),hist(mx.clamp_min(0),ix)],2)
        out.append(feature.clamp_min(0).sqrt().flatten(1))
    return torch.cat(out)

def _traces(x):
    u=_norm(x)
    return torch.cat([u,_norm(F.pad(u.diff(dim=-1),(0,1)))],1)

def _representations(x,w):
    z=_traces(x)
    return [_signatures(z,w,2**i) for i in range(int(math.log2((x.shape[2]-1)/8))+1)]

def _geometry(s):
    # Centered occupancy geometry with a partial scale correction. The
    # second component captures rare but reproducible filter transitions.
    m=s.mean(0)
    sd=s.std(0)
    scale=(sd+.22*sd.mean()+1.e-6).sqrt()
    a=F.normalize(s,dim=1)
    z=F.normalize((s-m)/scale,dim=1)
    return torch.cat([a,z*.22],1),m,scale

def _match(x,m,s):
    return torch.cat([F.normalize(x,dim=1),F.normalize((x-m)/s,dim=1)*.22],1)

def _reliability(a,b):
    n=len(a)
    z,_,_=_geometry(torch.cat([a,b]))
    sim=z[:n]@z[n:].T
    diag=sim.diag()
    # Fraction of correct retrieval directions with a smooth top-k reward.
    left=(sim>diag[:,None]).sum(1)
    right=(sim>diag[None,:]).sum(0)
    return .5*((1.+left).rsqrt().mean()+(1.+right).rsqrt().mean())

def fit(x,y):
    w=_kernels(x.device)
    p=x.shape[2]//2
    a=_representations(x[:,:,:p],w)
    b=_representations(x[:,:,-p:],w)
    parts=_representations(x,w)
    weights=torch.stack([_reliability(l,r) for l,r in zip(a,b)])
    if len(parts)>len(a):
        weights=torch.cat([weights,weights[-1:].expand(len(parts)-len(a))])
    weights=.2/len(parts)+.8*(4.5*weights).softmax(0)
    saved=[]
    K=0.
    for t,gamma in zip(parts,weights):
        z,m,s=_geometry(t)
        mu=z.mean(0,True)
        z=(z-mu).double()
        norm=z.square().sum(1).mean().clamp_min(1.e-6)
        saved.append((z,m,s,mu,gamma/norm))
        K=K+(gamma/norm)*(z@z.T)
    # Linear and nonlinear neighbourhoods use precisely the same views.
    lab=F.one_hot(y).double()
    prior=lab.mean(0)
    eye=torch.eye(len(y),device=x.device,dtype=K.dtype)
    dist=(K.diag()[:,None]+K.diag()[None,:]-2*K).clamp_min(0)
    rbf=(-dist*1.12).exp()
    alpha=torch.linalg.solve(K+.02*eye,lab-prior)
    beta=torch.linalg.solve(rbf+.025*eye,lab-prior)
    return w,saved,alpha,beta,prior,K.diag()

def predict(q,state):
    w,saved,alpha,beta,prior,v=state
    out=[]
    for a in q.split(8):
        n=len(a)
        a=F.pad(a,(0,0,0,0,0,8-n))
        G=0.;d=0.
        for t,(z,m,s,mu,weight) in zip(_representations(a,w),saved):
            r=(_match(t,m,s)-mu).double()
            G=G+weight*(r@z.T)
            d=d+weight*r.square().sum(1)
        dist=(d[:,None]+v[None,:]-2*G).clamp_min(0)
        out.append((prior+.7*(G@alpha)+.3*((-1.12*dist).exp()@beta))[:n])
    return torch.cat(out)
