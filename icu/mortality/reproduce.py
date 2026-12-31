"""Rebuild the public development folds in memory. Never load either evaluation cohort."""
import argparse,hashlib,tarfile,csv,os
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
import torch
from local import LocalScorer
VARIABLES='ALP ALT AST Age Albumin BUN Bilirubin Cholesterol Creatinine DiasABP FiO2 GCS Gender Glucose HCO3 HCT HR Height ICUType K Lactate MAP MechVent Mg NIDiasABP NIMAP NISysABP Na PaCO2 PaO2 Platelets RespRate SaO2 SysABP Temp TroponinI TroponinT Urine WBC Weight pH'.split()
COLUMNS={c:i for i,c in enumerate(VARIABLES)}
def read_a(folder):
    history=folder/'set-a.tar.gz'
    outcome=folder/'Outcomes-a.txt'
    assert hashlib.sha256(history.read_bytes()).hexdigest()=='8cb250f179cd0952b4b9ebcf8954b63d70383131670fac1cfee13deaa13ca920'
    assert hashlib.sha256(outcome.read_bytes()).hexdigest()=='2613ea60ccda29f87571a7d6b09ad130858a8ccd66325bd073365925026883c2'
    with outcome.open() as src:
        labels={int(r['RecordID']):int(r['In-hospital_death']) for r in csv.DictReader(src)}
    lookup={k:i for i,k in enumerate(sorted(labels))}
    y=np.array([labels[k] for k in sorted(labels)],dtype=np.int64)
    assert len(y)==4000 and y.sum()==554
    x=np.full((4000,41,48,5),np.nan,np.float32);x[:,:,:,0]=0
    seen=set()
    with tarfile.open(history,'r:gz') as src:
        for item in src:
            if not item.isfile() or not item.name.endswith('.txt'):continue
            lines=src.extractfile(item).read().decode().splitlines()
            rid=int(lines[1].split(',')[2]);assert rid not in seen
            seen.add(rid);row=lookup[rid];buckets={}
            for line in lines[2:]:
                ts,c,v=line.split(',');v=float(v);t=int(ts[:2])*60+int(ts[3:])
                if not c or v<0 or not 0<=t<=2880:continue
                assert c in COLUMNS and np.isfinite(v)
                buckets.setdefault((COLUMNS[c],min(t//60,47)),[]).append((t,v))
            for (c,h),a in buckets.items():
                a.sort(key=lambda z:z[0]);v=[b for _,b in a]
                x[row,c,h]=[len(v),sum(v)/len(v),min(v),max(v),v[-1]]
    assert seen==set(labels)
    return x,y

def folds(x,y):
    h=[hashlib.sha256(v.tobytes()).digest() for v in x]
    rng=np.random.default_rng(413);assert len(set(h))==4000
    group=np.unique(h,return_inverse=True)[1]
    split=np.full(len(y),-1)
    for c in (0,1):
        order=rng.permutation(np.unique(group[y==c]))
        for j,k in enumerate(order):split[group==k]=j%3
    assert (split>=0).all()
    for j in range(3):
        train=rng.permutation(np.flatnonzero(split!=j))
        query=rng.permutation(np.flatnonzero(split==j))
        assert not set(group[train])&set(group[query])
        yield train,query

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path,help='Directory containing the two original PhysioNet A files')
    args=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(8021)
    x,y=read_a(args.data)
    scores=[];ys=[]
    for i,(tr,va) in enumerate(folds(x,y)):
        model=LocalScorer(torch.as_tensor(x[tr],device='cuda'),torch.as_tensor(y[tr],device='cuda'))
        print('Trajectory kernel weight', model.state[9],flush=True)
        q=torch.as_tensor(x[va],device='cuda')
        out=model.score(q)
        for j in (0,len(va)//2,len(va)-1):
            torch.testing.assert_close(model.score(q[j:j+1]),out[j:j+1],rtol=1e-4,atol=2e-5)
        pred=out.cpu().numpy()
        print('Fold',i+1,'n',len(va),'AP',round(float(average_precision_score(y[va],pred)),6),flush=True)
        ys.append(y[va]);scores.append(pred)
        del model,q,out
    actual=np.concatenate(ys);pr=np.concatenate(scores)
    alert=pr>=0.33125811805910016
    event1=actual[alert].sum()/max(alert.sum(),actual.sum())
    print('N',len(pr),'AP',average_precision_score(actual,pr),'AUROC',roc_auc_score(actual,pr),'Event 1',event1,flush=True)
    np.testing.assert_allclose([average_precision_score(actual,pr),roc_auc_score(actual,pr),event1],[0.5438217533305645,0.8732098744738315,0.51985559566787],rtol=0,atol=1e-4)
if __name__=='__main__':main()
