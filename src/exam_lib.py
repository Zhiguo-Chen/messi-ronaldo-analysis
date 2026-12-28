import numpy as np,hashlib
from sklearn.linear_model import LogisticRegression
def is_train(k): return int(hashlib.md5(str(k).encode()).hexdigest(),16)%100<60
def boot(i,j,ok,n,reps=600,seed=1):
    """ok: (n_pairs,) 或 (n_pairs,m) 命中；按球员整群重抽样"""
    rng=np.random.default_rng(seed); o=[]; ok=np.asarray(ok,float).reshape(len(i),-1)
    for _ in range(reps): w=np.bincount(rng.integers(0,n,n),minlength=n); q=w[i]*w[j]; o.append((q@ok)/max(q.sum(),1))
    return np.array(o)
def calib(dtr,rng):
    s=rng.choice([-1,1],len(dtr)); return LogisticRegression(C=1e6).fit((dtr*s)[:,None],s>0)
def bins(m,d,rng):
    p=m.predict_proba(np.abs(d)[:,None])[:,1]; h=d>0; b=np.digitize(p,[.6,.7,.8,.9,.97]); return [(round(float(p[b==k].mean()),3),round(float(h[b==k].mean()),3),int((b==k).sum())) for k in range(6) if (b==k).sum()>=50]
