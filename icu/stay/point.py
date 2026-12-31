"""Astra. Excursion accounting with a Gaussian-process probit readout."""

import torch
import math


def _first_and_last(x, mask):
    t = torch.arange(x.shape[1], device=x.device)
    i = torch.where(mask, t, x.shape[1]).amin(1, keepdim=True).clamp_max(x.shape[1]-1)
    j = torch.where(mask, t, 0).amax(1, keepdim=True)
    return x.gather(1, i)[:, 0], x.gather(1, j)[:, 0]


def _nearest(x, mask, default):
    t = torch.arange(x.shape[1], device=x.device)
    i = torch.where(mask, t, -100).cummax(1).values
    j = torch.where(mask, t, 200).flip(1).cummin(1).values.flip(1)
    k = torch.where(t-i <= j-t, i, j)
    return torch.where((k-t).abs() <= 8, x.gather(1, k.clamp(0,x.shape[1]-1)), default)


def _normalize(x, d=1):
    return x / x.sum(d, keepdim=True).clamp_min(1.e-7)


def _clocks(mask):
    # A softened Voronoi quadrature on recorded hours. Dense charting of one
    # excursion does not multiply the amount of elapsed time attributed to it.
    t = torch.arange(mask.shape[1], device=mask.device)
    prev = torch.where(mask, t, -1).cummax(1).values
    nxt = torch.where(mask, t, len(t)).flip(1).cummin(1).values.flip(1)
    gaps = torch.cat((nxt[:, :1]+1, nxt[:, 1:] - prev[:, :-1], len(t)-prev[:, -1:]), 1)
    g = gaps.float().clamp(1,12).sqrt()
    w = mask * (g[:, :-1]+g[:, 1:])
    u = torch.exp(-t.float()/8.0)
    return _normalize(w), _normalize(w*u), _normalize(w*u.flip(0))


def _account(a, mask, w, recent):
    # At every height h cut the observed track where a < h. The excursion
    # containing an observed hour can touch both endpoints, left, right, or
    # neither. Integrating those four indicators over h gives these four
    # nonnegative accounts. Their sum is exactly the original signal.
    track = a.masked_fill(~mask, 1.)
    left = track.cummin(1).values*mask
    right = track.flip(1).cummin(1).values.flip(1)*mask
    floor = torch.minimum(left,right)
    clearing = left - floor
    acquired = right - floor
    transient = a - torch.maximum(left,right)
    def area(z):
        return (z*w).sum(1)
    start, end = _first_and_last(a,mask)
    return torch.stack((area(floor),area(clearing),area(acquired),area(transient),
                        start,end,area(a),(recent*a).sum(1),a.amax(1),
                        (recent*acquired).sum(1),end-start),1)


# Index, plausible support, reference and unit, sensitivities to low and high
# excursions, and relative variance budget for a channel. All are design priors.
_CHANNELS = (
    (0,  2,4000,  90,  80, 0,1,.010),
    (1,  0,40000, 40,  90, 0,1,.008),
    (2,  0,40000, 42, 100, 0,1,.016),
    (4, .3,7,    3.4, .7,  1,0,.042),
    (5, .1,400,  15,  16,  0,1,.122),
    (6,  0,100,  .8, 1.8,  0,1,.038),
    (7,  5,800, 150,  55,  1,0,.004),
    (8,.05,40,    1,   1,  0,1,.042),
    (9, 10,180,  62,  13,  1,0,.020),
    (10,.19,1.1, .35,.20,  0,1,.042),
    (11, 3,15,   15,   4,  1,0,.375),
    (13, 5,1600,130,  70,1.5,1,.015),
    (14, 3,70,   24,   5,1,.55,.045),
    (15, 5,75,   34,   7,1,.6,.015),
    (16, 5,275,  81,  22,.9,1,.059),
    (19, 1,12,  4.1, .75,.8,1,.018),
    (20,.1,48,  1.5, 1.8,  0,1,.070),
    (21,10,240,  80,  15,1,.25,.038),
    (23,.1,14,  2.0, .55,.6,1,.009),
    (27,95,190, 139,   6,.8,1,.027),
    (28, 5,200,  40,  12,1,.8,.022),
    (29,10,800, 100,  35,1,.15,.020),
    (30, 1,2500,180,  85,1,.2,.040),
    (31, 1,90,   18, 6.5,.7,1,.046),
    (32,30,100,  97,   5,  1,0,.012),
    (33,20,300, 120,  22,1,.2,.042),
    (34,24,45, 36.9, 1.1,1,.72,.054),
    (35, 0,700, .15, 1.2,  0,1,.005),
    (36, 0,100, .05, .35,  0,1,.009),
    (38,.1,220,  10,   8,1.8,1,.034),
    (40,6.4,8, 7.40,.095,1,.6,.043),
    # Matched oxygenation, pulse-to-pressure ratio, urine flow, azotemia.
    (41,10,800, 320, 115,  1,0,.037),
    (42,.1,4,   .68, .25,  0,1,.018),
    (43, 0,2000, 85,  48,  1,0,.080),
    (44, 1,230,  16,   9,  0,1,.024),
)


def _basis(x, reference=None):
    blocks,params=[],[]
    # Normalization uses training moments only, with a floor so very rare
    # measurements don't dictate likelihood ratios. Store one record per block.
    def add(role, z, budget, floor=.15, shares=None):
        if isinstance(z, (tuple,list)):
            z = torch.stack(z,1)
        z = z.float()
        if z.ndim==1:
            z = z[:,None]
        if reference is None:
            v,center = torch.var_mean(z,0,unbiased=False)
            widths = torch.as_tensor(floor,device=x.device)
            sd = (v+widths.square()).sqrt().clamp_min(1.e-4)
            if shares is None:
                amp = math.sqrt(budget/z.shape[1])
            else:
                amp = (budget*_normalize(z.new_tensor(shares),0)).sqrt()
            scale = amp/sd
            limit = 4.5*amp
            record = (center,scale,limit,role,z.shape[1])
        else:
            record = reference[len(blocks)]
            center,scale,limit,_,_ = record
        params.append(record)
        blocks.append(((z-center)*scale).clamp(-limit,limit))

    t = torch.arange(48,device=x.device)
    count = x[:,:,:,0].nan_to_num(0.)
    obs = count>0
    value = x[:,:,:,1].nan_to_num(0.)
    def valid_read(i,lo,hi):
        return obs[:,i] & (value[:,i]>=lo) & (value[:,i]<=hi)

    def static(i, lo, hi, default):
        m = valid_read(i,lo,hi)
        z = _first_and_last(value[:,i],m)[0]
        return torch.where(m.any(1),z,default)

    age = static(3,14,110,65.)
    sex = static(12,0,1,.5)
    height = static(17,100,228,0.)
    height = torch.where(height>0,height,161.+13*sex)
    wt = static(39,20,350,0.)
    wt = torch.where(wt>0,wt,26*(height/100).square())
    bmi = wt/(height/100).square()
    kind = static(18,1,4,0.)
    units = (kind[:,None]==torch.arange(1,5,device=x.device)).float()
    add(0,(age,(age-55).clamp(0,32),(age-65).clamp(0,20),(age-75).clamp(0,15)),
        .175,4.,(7,1,1,1))
    add(0,sex,.011,.15)
    add(0,units,.107,.17)
    add(0,(wt,height,bmi,(26-bmi).clamp(0,15),(bmi-35).clamp(0,20)),
        .040,[9.,6.,3.,2.,3.],[3,1,2,4,1])
    add(0,valid_read(39,20,350).any(1),.012,.15)

    vent = obs[:,22] & (value[:,22]>.1)
    v_any = vent.any(1).float()
    v_early = vent[:,:24].any(1).float()
    v_late = vent[:,24:].any(1).float()
    v_tail = vent[:,36:].any(1).float()
    add(0,(v_any,v_early,v_late,v_tail,v_late-v_early,vent.float().sum(1).log1p()),
        .057,.17,[2,1,3,2,2,1])
    fi = torch.where(value[:,10]>1.1,value[:,10]*.01,value[:,10])
    fi_obs = obs[:,10] & (fi>=.19) & (fi<=1.1)
    fio = _nearest(fi,fi_obs,.21+.18*vent.float())

    # Merge invasive and cuff readings before the excursion analysis.
    def read(i,lo,hi):
        if i == 10:
            return fi,fi_obs,fi,fi
        if i == 34:
            def deg(a):
                return torch.where(a>76,(a-32)/1.8,a)
            q = deg(value[:,i])
            m = obs[:,i] & (q>=lo) & (q<=hi)
            return q,m,deg(x[:,i,:,2]),deg(x[:,i,:,3])
        if i in (9,21,33):
            j = {9:24,21:25,33:26}[i]
            m = valid_read(i,lo,hi)
            b = valid_read(j,lo,hi)
            z = torch.where(m[:,:,None],x[:,i,:,1:4],x[:,j,:,1:4]).nan_to_num(0.)
            return z[:,:,0],m|b,z[:,:,1],z[:,:,2]
        return value[:,i],valid_read(i,lo,hi),x[:,i,:,2],x[:,i,:,3]

    systolic,sm,_,_ = read(33,20,300)
    creat_m = valid_read(8,.1,35)
    creat = _nearest(value[:,8],creat_m,1.)
    ur_m = valid_read(37,0,3500)
    urine = (value[:,37]*count[:,37]*ur_m).clamp(0,2500)
    u6 = urine.reshape(len(x),8,6).sum(2)/6.
    u6_m = ur_m.reshape(len(x),8,6).any(2)
    u6_m = u6_m | (ur_m.sum(1,keepdim=True)>=12)
    derived={
        41: (value[:,29]/fio.clamp_min(.19),valid_read(29,10,800)),
        42: (value[:,16]/systolic.clamp_min(20.),valid_read(16,5,275)&sm),
        43: (u6,u6_m),
        44: (value[:,5]/creat.clamp(.45,12),valid_read(5,1,350)&creat_m)
    }

    atlas = {}
    for i,lo,hi,center,unit,below,above,budget in _CHANNELS:
        if i in derived:
            z,m = derived[i]
            low,high=z,z
        else:
            z,m,low,high=read(i,lo,hi)
        w,early,late=_clocks(m)
        has=m.any(1)
        # The signed component retains information where the severity map folds.
        def signed(a):
            return ((a-center)/unit).asinh().clamp(-2.8,2.8).masked_fill(~m,0.)
        raw = signed(z)
        low = signed(torch.where((low>=lo)&(low<=hi),low,z)).masked_fill(~m,3.).amin(1)*has
        high = signed(torch.where((high>=lo)&(high<=hi),high,z)).masked_fill(~m,-3.).amax(1)*has
        first,last = _first_and_last(raw,m)
        mid=(raw*w).sum(1)
        old=(raw*early).sum(1)
        new=(raw*late).sum(1)
        dispersion = (((raw-mid[:,None]).square()*w).sum(1)+.001).sqrt()
        if i==11:
            shares=[1,9,6,2,6,1,7,2,1,1]
        else:
            shares=[2,4,6,3,3,1,5,3,1,1]
        add(1,(first,last,mid,low,high,old,new,new-old,dispersion,high-low),
            budget*.42,.31,shares)
        r=(z-center)/unit
        if below==0:
            h=above*r
        elif above==0:
            h=-below*r
        else:
            h=torch.maximum(-below*r,above*r)
        # Two overlapping soft bands. The second band follows rare, large
        # disturbances while the first is sensitive to incomplete recovery.
        a=((h+.3)/1.95).clamp(0,1)*m
        b=((h-1.1)/2.35).clamp(0,1)*m
        soft=.56*a+.44*b
        track = _account(soft,m,w,late)
        tail = _account(b,m,w,late)
        weights=[4,1,5,1,1,5,5,7,3,4,1]
        if i==11:
            weights=[6,1,6,1,1,10,5,8,1,3,2]
        add(1,track,budget*.45,.11,weights)
        add(1,tail,budget*.13,.15,weights)
        atlas[i] = track

    # Projection shared by related signals. Consistent directional change
    # receives more prior mass than an isolated fluctuation of one marker.
    sets=(
        ((5,1.),(8,.33),(43,1.),(44,.32)),
        ((6,.85),(4,1.),(2,.5),(0,.3),(1,.18)),
        ((10,.7),(41,.8),(31,.9),(32,.4),(28,.38)),
        ((14,.85),(40,.78),(20,1.25)),
        ((21,.6),(33,.6),(16,.8),(42,.5),(9,.25)),
        ((34,1.),(38,.7),(30,.8)),
        ((13,.55),(19,.52),(27,.88),(15,.4)),
        ((11,1.),)
    )
    organ=[]
    for members in sets:
        pattern = sum(atlas[i]*w for i,w in members) / sum(w for _,w in members)
        organ.append(pattern)
        add(3,pattern,.020,.10,[2,1,3,1,1,2,3,4,2,2,1])
    body = sum(organ[:7])/7.
    add(3,body,.220,.045,[2,1,4,1,1,2,5,7,4,3,1])
    spread = torch.stack(organ,2)
    add(3,spread.amax(2),.027,.12)
    add(3,(spread.square().mean(2)+.001).sqrt(),.032,.07)

    # Sedation and the type of unit modulate interpretation of consciousness.
    neuro = atlas[11]
    awake = 1-neuro[:,7]
    surgery = units[:,1]
    add(3,(neuro[:,7]*(1-surgery),neuro[:,0]*(1-surgery),
           neuro[:,5]*(1-v_late),neuro[:,7]*v_late,awake*v_late,
           neuro[:,5]*surgery,neuro[:,2]*(1-surgery)),.060,.14,[4,3,2,1,1,2,2])

    # Clock and care process, including a separate comparison of the recent
    # measurement rate against that patient's own preceding day.
    core=[i for i in range(41) if i not in (3,12,17,18)]
    m=obs[:,core]
    n=count[:,core].clamp(0,30)
    day1=n[:,:,:24].sum(2).log1p()
    day2=n[:,:,24:].sum(2).log1p()
    total=n.sum(2).log1p()
    recency=(torch.where(m,t,-1).amax(2)+1).float()/48.
    add(2,total,.073,.48)
    add(2,day2,.043,.40)
    add(2,day2-day1,.038,.43)
    add(2,recency,.029,.24)
    add(2,(total>0),.024,.22)
    add(2,n[:,:,36:].sum(2).log1p(),.018,.49)
    add(2,(n[:,:,36:].sum(2)>0).float()-(n[:,:,:12].sum(2)>0).float(),.017,.33)
    for sel,mass in ((core,.041),([16,11,34,37,21,25],.029),
                     ([29,28,40,10,20,22,32],.035),([8,5,38,30,14,15,13,27],.027)):
        series=count[:,sel].sum(1)
        latest=torch.where(series>0,t,-1).amax(1)
        c6=series.reshape(len(x),8,6).sum(2).log1p()
        add(2,c6,mass*.35,.5)
        add(2,(series.sum(1).log1p(),(48-latest).float().log1p(),
               c6[:,-1]-c6[:,:6].mean(1),c6[:,4:].mean(1)-c6[:,:4].mean(1),
               series[:,36:].sum(1).log1p(),(series>0).sum(1).float()),
            mass*.65,.37,[2,3,2,2,2,1])

    recorded=ur_m.any(1)
    u24=urine[:,24:].sum(1)
    u48=urine.sum(1)
    perkg=u24/wt/24.
    add(1,((u24/800.).asinh()*recorded,(u48/1400.).asinh()*recorded,
           (1.-perkg).clamp(0,1)*recorded,
           ((u48-u24)/800.).asinh()-(u24/800.).asinh(),
           (u6[:,-1]/65.).asinh(),(u6[:,4:].amax(1)/75.).asinh()),
        .051,.24,[3,3,4,2,1,1])
    return torch.cat(blocks,1),params


def _kernel(q, train, base):
    # Additive paths plus interactions. The bounded quadratic kernel and
    # context-by-physiology product keep far-out profiles from exploding.
    def parts(z):
        c = z[:,:base].square().sum(1)
        s = z[:,base:].square().sum(1)
        return c,s,c+s
    c,s,d=parts(q)
    ct,st,dt=parts(train)
    context=q[:,:base] @ train[:,:base].T
    signal=q[:,base:] @ train[:,base:].T
    total=signal+context
    pair=(total/(.8+d)[:,None])*(total/(.8+dt)[None,:])
    interaction=(context/(.30+c)[:,None].sqrt()/(.30+ct)[None,:].sqrt())*(
                  signal/(.65+s)[:,None].sqrt()/(.65+st)[None,:].sqrt())
    kernel=.45+total+.34*pair+.23*interaction
    diag=.45+d+.34*(d/(.8+d)).square()+.23*c*s/(.30+c)/(.65+s)
    return kernel,diag



MODE=2
# Append to the stateless trajectory extractor. Only the training slice determines the basis.
def predict(x,y,q):
    z,design=_basis(x)
    u,_=_basis(q,design)
    base=sum(r[4] for r in design if r[3]==0)
    n=len(x)
    z,u=z.double(),u.double()
    k,_=_kernel(z,z,base)
    g,_=_kernel(u,z,base)
    # Center both matrices using only the training distribution, fit an unpenalized intercept.
    col=k.mean(0,keepdim=True)
    def center(h):
        return h-h.mean(1,keepdim=True)-col+col.mean()
    k=center(k)
    g=center(g)
    ev,v=torch.linalg.eigh(k)
    ev=ev.clamp_min(0)
    yy=y.double()
    t=torch.arange(64,device=x.device,dtype=yy.dtype)
    response=torch.cat([yy.log1p()[:,None],(yy[:,None]<=t).double()],dim=1)
    avg=response.mean(0)
    project=v.T@(response-avg)
    cross=g@v
    # Invert the fitted CDF after monotone rearrangement. Interpolate within one day.
    def med(c):
        if MODE==0:return c[:,0].clamp(0,5).expm1()
        p=c[:,1:].sort(1).values.clamp(0,1)
        i=(p<.5).sum(1,keepdim=True).clamp(1,p.shape[1]-1)
        low=p.gather(1,i-1)
        high=p.gather(1,i)
        value=i.double()-.5+((.5-low)/(high-low).clamp_min(1.e-7)).clamp(0,1)
        return torch.where(p[:,:1]>=.5,torch.zeros_like(value),value)[:,0]
    # Search shrinkage with a training-only deletion approximation at fixed basis.
    # Offset the prediction by the median signed training residual.
    fits=[]
    for lam in (.6,1.8,5.,14.,40.,112.):
        coef=project/(ev+lam)[:,None]
        diag=(v.square()@(ev/(ev+lam))+1./n).clamp_max(.99999)
        estimate=v@(ev[:,None]*coef)+avg
        held=response+(estimate-response)/(1-diag[:,None])
        query=cross@coef+avg
        point=held[:,0].clamp(0,5).expm1()
        prob=med(held)
        out=query[:,0].clamp(0,5).expm1()
        forecast=med(query)
        for a in ((0.,) if MODE==0 else ((1.,) if MODE==1 else (0.,.25,.50,.75,1.))):
            pred=point*(1-a)+prob*a
            qs=out*(1-a)+forecast*a
            b=(yy-pred).median()
            err=(yy-(pred+b).clamp_min(0)).abs().mean()
            fits.append((err,(qs+b).clamp_min(0)))
    if MODE==2:
        # Average near-optimal fits. Soft weighting is computed solely from training residuals.
        w=torch.softmax(-torch.stack([p[0] for p in fits])/.022,0)
        return (w[:,None]*torch.stack([p[1] for p in fits])).sum(0)
    return min(fits,key=lambda r:float(r[0]))[1]
