"""正对照：往其他球员的数据里植入已知大小的真实影响力差异，同一套代码应当能找回来。找得回来，说明 V1 失败不是程序错误。"""
import sys,json,numpy as np,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from joint_lib import *
d=load('week'); s=select(d,['Attack'],60)&~np.isin(d['ids'],FOCAL); Y0,E,Z=d['Y'][:,s],d['E'][:,s],design(d,['Attack'])[s]; n=s.sum(); O={}
def job(a):
    sd,seed=a; rng=np.random.default_rng(seed); z=rng.standard_normal(n); Y=Y0.copy(); Y[:,:,0]+=sd*z; Y[:,:,1]+=.5*sd*z; Y[:,:,2]+=.35*sd*z; f=rng.integers(0,5,n); q=[]
    for h in(0,1):
        for k in range(5): te=f==k; P=fit(Y[:,~te],E[:,~te],Z[~te],list(range(6)),60); y,e,W=comb(Y[:,te],E[:,te],(h,)); t,_=post(y,W,Z[te],P); q.append(np.c_[t[:,0],Y[1-h][te,0],E[1-h][te,0]])
    q=np.vstack(q); q=q[np.isfinite(q[:,1])&(q[:,2]>.5)]; w=1/(2.75/q[:,2]+.02); x=q[:,0]-np.average(q[:,0],weights=w); yy=q[:,1]-np.average(q[:,1],weights=w); return sd,(w*x*yy).sum()/(w*x*x).sum(),(w*x*yy).sum()/np.sqrt((w*x*x).sum()*(w*yy*yy).sum())
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: r=p.map(job,[(sd,k) for sd in(0,.1,.2,.3) for k in range(8)])
    for sd in(0,.1,.2,.3): v=np.array([x[1:] for x in r if x[0]==sd]); O[sd]=dict(slope=v[:,0].mean(),slope_sd=v[:,0].std(),r=v[:,1].mean(),pass_=float(((v[:,0]>=.7)&(v[:,0]<=1.3)).mean())); print('植入SD',sd,{k:round(x,2) for k,x in O[sd].items()})
    json.dump(O,open('output/positive_control.json','w'))
