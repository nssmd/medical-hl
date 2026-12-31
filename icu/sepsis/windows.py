"""The scorer sees only a trailing 48-hour window ending at the query hour."""
import torch
def windows(x,age,i):
    assert i.ndim==1
    lag=torch.arange(47,-1,-1,device=x.device)
    rows=i[:,None]-lag
    a=x[rows.clamp_min(0)]
    return a.masked_fill_((lag>age[i,None]).unsqueeze(-1),torch.nan)
