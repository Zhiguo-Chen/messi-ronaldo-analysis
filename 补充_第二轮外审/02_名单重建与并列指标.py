"""用现在的姓名匹配名单重建能力模型，并把“相关 0.8 以上只留一项”里数值并列的 4 组指标换遍 16 种选法。
先在一份隔离的项目副本里按 36b → 61 的顺序重建 data/br_*.pkl，再在副本根目录运行；会写 out/tie.json"""
import os,sys; os.environ['AUD']='out'; sys.path.insert(0,'src'); import numpy as np,pandas as pd,time,itertools,json
from importlib import import_module; A=import_module('93_audit_fit'); from bridge_lib import *; from scipy.stats import norm
t0=time.time(); tr=list(range(2014,2025)); MF=import_module('67_bridge_focal'); fi=[IX[p] for p in FOC]; J=A.Base(tr); G=A.Base(tr,nofoc=False); FT={t:feats(t,tr,'D') for t in tr}; FI={t:MF.feats_in(t,tr,'D') for t in tr}; Ms,info=A.basis(tr); W=MF.MIN[FOC].values; ND=A.ND; D=A.D; rot=A.rot; c0=.5; ks=[int(np.where(G.kp==j)[0][0]) for j in fi]; E=np.zeros((len(G.kp),3)); E[ks,range(3)]=1; IG=cho_solve(G.c,E)[ks]
def run(M):
    o=J.fit({t:rot(FT[t],M) for t in tr}); g=G.fit({t:rot(FT[t],M) for t in tr}); r=np.zeros(len(PID)); r[G.kp]=G.kb-cho_solve(G.c,g['GrF']@o['f']); nz=o['nz']; Vb=o['s2']*cho_solve(o['cf'],np.eye(nz+4)[:,:nz])[:nz]; Zb=np.array([(W[:,j]/W[:,j].sum())@np.array([rot(FI[t],M)[fi[j]] for t in tr]) for j in range(3)]); m=c0*(Zb@o['beta']+r[fi]); V=c0**2*(Zb@Vb@Zb.T+o['s2']*IG); V=V+.04*np.outer(m,m); d=m[0]-m[1]+MF.FN[0]-MF.FN[1]; sd=np.sqrt(V[0,0]+V[1,1]-2*V[0,1]+MF.FS[0]**2+MF.FS[1]**2); return float(d),float(sd),float(norm.cdf(d/sd/1.8)),float(norm.cdf(d/sd/1.55))
R={n:run(M) for n,M in Ms.items()}; [print(n,np.round(v,4)) for n,v in R.items()]; print(info['k'],info['keep'],info['groups'])
big=[g for g in info['groups'] if len(g)==2]; base=[k for k in info['keep'] if not any(k in g for g in big)]; T={}
for c in itertools.product(*big): T['+'.join(c)]=run(np.eye(ND)[:,sorted(D.index(x) for x in base+list(c))])
R['并列组合']=T; v=np.array(list(T.values())); print(len(T),'种 差',v[:,0].min().round(4),v[:,0].max().round(4),'把握',v[:,2].min().round(3),v[:,3].max().round(3),round(time.time()-t0)); json.dump(R,open('out/tie.json','w'),ensure_ascii=False,indent=1)
