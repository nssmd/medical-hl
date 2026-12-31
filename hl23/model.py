"""Standalone CUDA interface for R23. No archive identifiers are consulted."""
import hashlib
from importlib import import_module
from itertools import combinations
import numpy as np
import torch
from . import hl_r20
tags=sorted(['multi_astra','multi_prior','contrast_astra','signal_astra','multi_opus',
             'multi_opus2','multiscale','binary_astra','noisy_astra','binary_opus',
             'binary_opus2','phase'])
def module(t):
    if t not in tags:raise ValueError('unknown program')
    return import_module('.'+t,__package__)
def hashes(x):return [hashlib.sha256(v.tobytes()).hexdigest() for v in x]
def split(x,y,seed):
    rng=np.random.default_rng(seed)
    grp=np.unique(hashes(x),return_inverse=True)[1]
    folds=np.full(len(y),-1)
    shift=0
    for c in range(2):
        groups=np.unique(grp[y==c])
        if len(groups)<2:raise ValueError('need at least two distinct signals per class')
        for j,g in enumerate(rng.permutation(groups)):
            if np.unique(y[grp==g]).size!=1:raise ValueError('identical signals with conflicting labels')
            folds[grp==g]=(j+shift)%3
        shift=(shift+j+1)%3
    for j in range(3):
        tr=rng.permutation(np.flatnonzero(folds!=j));va=rng.permutation(np.flatnonzero(folds==j))
        if not len(va):raise ValueError('too few distinct signals for 3 folds')
        yield tr,va

@torch.no_grad()
def learn(x,y):
    """Estimate per-archive weights from TRAIN data only."""
    if x.ndim!=3 or not x.is_cuda or x.dtype!=torch.float32 or y.dtype!=torch.int64 or y.device!=x.device or y.shape!=(len(x),) or y.unique().tolist()!=[0,1]:
        raise ValueError('expected float32 CUDA series and two zero-based int64 classes')
    if not x.isfinite().all():raise ValueError('archive interface requires finite signals')
    host=x.cpu().numpy();labels=y.cpu().numpy()
    group=np.unique(hashes(host),return_inverse=True)[1]
    v=torch.empty((3,len(y),len(tags)),device=x.device,dtype=torch.float64)
    for i,seed in enumerate([413,827,1201]):
        for a,b in split(host,labels,seed):
            for j,t in enumerate(tags):
                torch.manual_seed(8021)
                model=module(t);state=model.fit(x[a],y[a])
                perm=torch.randperm(len(b),device=x.device,generator=torch.Generator(device=x.device).manual_seed(413))
                ib=torch.as_tensor(b,device=x.device)
                for ids in ib[perm].split(128):
                    out=model.predict(x[ids],state).double()
                    v[i,ids,j]=out[:,1]-out[:,0]
                del state
    if not v.isfinite().all():raise ValueError('nonfinite validation score')
    return combine(v,y,torch.as_tensor(group,device=x.device))

@torch.no_grad()
def fit(x,y,recipe=None):
    """Use a training-derived recipe only for identical training data."""
    if x.shape[1]==1 or int(y.max())>1:
        return ('base',hl_r20.fit(x,y))
    if recipe is None:recipe=learn(x,y)
    if not 1<=len(recipe['weights'])<=4 or abs(sum(recipe['weights'].values())-1)>1e-7:
        raise ValueError('invalid training recipe')
    states=[]
    for t,w in recipe['weights'].items():
        if w<0 or recipe['scale'][t]<=0:raise ValueError('invalid weight or normalization')
        torch.manual_seed(8021)
        states.append((t,w,recipe['scale'][t],module(t).fit(x.clone(),y.clone())))
    return ('binary',states)

@torch.no_grad()
def predict(q,state):
    """Return class scores. Use argmax(1) for class labels."""
    if state[0]=='base':return hl_r20.predict(q,state[1])
    out=[]
    for batch in q.split(128):
        scores=[]
        for t,w,s,fit_state in state[1]:
            z=module(t).predict(batch,fit_state).double()
            scores.append(((z[:,1]-z[:,0])/s).clamp(-3,3)*w)
        margin=sum(scores)
        out.append(torch.stack([-margin,margin],dim=1))
    return torch.cat(out)

def recipes():
    a=np.eye(len(tags))
    return np.stack(list(a)+[w*a[i]+(1-w)*a[j] for i,j in combinations(range(len(tags)),2) for w in [.25,.5,.75]])
def combine(v,y,groups):
    import torch
    tensor=lambda m:torch.as_tensor(m,device=v.device)

    scale=v.square().mean((0,1)).sqrt().clamp_min(1e-9)
    z=(v/scale).clamp(-3.,3.)
    w=tensor(recipes())
    assert w.shape==(210,12)
    correct=(((z@w.T)>0)==y[None,:,None]).double()
    rand=torch.Generator(device=v.device).manual_seed(20261231)
    part=torch.randint(3,(2048,),generator=rand,device=v.device)
    cnt=torch.bincount(groups)
    assert cnt.min()>0
    vals=torch.empty((2048,len(cnt)),device=v.device,dtype=torch.float64).exponential_(1.,generator=rand)
    mult=(vals/cnt)[:,groups]
    byseed=torch.stack([mult@table for table in correct])
    perf=byseed[part,torch.arange(len(part),device=v.device)]
    hits=(perf>=perf.amax(1,keepdim=True)-1e-10).double()
    weight=((hits/hits.sum(1,keepdim=True))@w).mean(0)
    assert abs(float(weight.sum())-1)<1e-10 and weight.is_cuda
    keep=torch.argsort(weight,descending=True,stable=True)[:4]
    sparse=torch.zeros_like(weight)
    sparse[keep]=weight[keep]/weight[keep].sum()
    train_acc=((z@sparse>0)==y[None]).double().mean(1)
    return dict(n=len(y),groups=len(cnt),scale=dict(zip(tags,scale.tolist())),votes=dict(zip(tags,weight.tolist())),weights={t:c for t,c in zip(tags,sparse.tolist()) if c>0},selection=train_acc.tolist())
