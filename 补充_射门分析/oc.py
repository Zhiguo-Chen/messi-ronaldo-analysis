import pandas as pd,numpy as np; from numpy.linalg import solve
e=pd.concat([pd.read_pickle(f'ev_{l}.pkl') for l in('England','France','Germany','Italy','Spain')],ignore_index=True); e=e[e.per.isin(['1H','2H'])].sort_values(['m','per','sec'],kind='stable').reset_index(drop=True)
e['d']=np.hypot((100-e.x)*1.05,(e.y-50)*.68); e['ay']=abs(e.y-50)*.68
sh=(e.ev=='Shot').values; fks=(e['sub']=='Free kick shot').values; pk=(e['sub']=='Penalty').values; ss=sh|fks|pk
q=e[sh]; a=lambda q:np.arctan2(7.32*(100-q.x)*1.05,((100-q.x)*1.05)**2+(q.ay**2)-3.66**2)%np.pi
def X(q): return np.c_[np.ones(len(q)),q.d,np.log(q.d+1),a(q),q['head'],q['head']*q.d]
A=X(q); y=q.goal.values*1.; b=np.zeros(A.shape[1])
for _ in range(30): p=1/(1+np.exp(-A@b)); b+=solve((A*(p*(1-p))[:,None]).T@A+1e-6*np.eye(len(b)),A.T@(y-p))
e['xg']=0.; e.loc[sh,'xg']=1/(1+np.exp(-A@b)); e.loc[fks,'xg']=e.goal[fks].mean(); e.loc[pk,'xg']=e.goal[pk].mean()
bn=pd.cut(q.d,[0,6,11,16,20,25,30,40]); print('射门',sh.sum(),'xG校验',pd.DataFrame(dict(b=bn,x=e.xg[sh],g=y)).groupby('b').agg(['mean','size']).round(3).iloc[:,[0,2,3]].to_string())
# 未来窗口：本队 xG − 对手 xG
key=(e.m.astype(str)+e.per).astype('category').cat.codes.values; t=key*1e5+e.sec.values; S=np.flatnonzero(ss); ts=t[S]; tm=e.team.values[S]; xs=e.xg.values[S]; gs=e.goal.values[S]*1.
def fut(I,w):
    lo=np.searchsorted(ts,t[I]-1e-9); hi=np.searchsorted(ts,t[I]+w); own=np.zeros(len(I)); opp=np.zeros(len(I)); go=np.zeros(len(I)); T=e.team.values[I]
    for k in range(int((hi-lo).max())):
        j=lo+k; ok=j<hi; u=j[ok]; m=tm[u]==T[ok]; own[ok]+=xs[u]*m; opp[ok]+=xs[u]*~m; go[ok]+=gs[u]*np.where(m,1,-1)
    return own,opp,go
act=((e.ev=='Pass')&~e['head'])|(sh&~e['head'].values); zone=(e.d.between(20,36))&(e.ay<16); I=np.flatnonzero(act&zone&(e.x>50)); z=e.iloc[I]; s=sh[I]; db=pd.cut(z.d,[20,22,24,26,28,30,32,34,36]); yb=pd.cut(z.ay,[-1,5,10,16]); g=pd.Series(db.astype(str).values+'|'+yb.astype(str).values)
P=(100-z.x)*1.05
for w in (15,30,45):
    own,opp,go=fut(I,w); v=own-opp; f=pd.DataFrame(dict(d=db.values,s=s,own=own,opp=opp,v=v,go=go,m=z.m.values,g=g.values)); r=f.groupby(['d','s']).agg(n=('v','size'),本队=('own','mean'),对手=('opp','mean'),净=('v','mean'),净进球=('go','mean')).round(4)
    if w==30: print(r.unstack().to_string())
    # 同格比较（按射门所在格子的分布加权），按比赛聚类重抽样
    def eff(f,c):
        h=f.groupby(['g','s'])[c].agg(['sum','size']).unstack(fill_value=0); n1=h['size'][True]; k=(n1>0)&(h['size'][False]>0); return ((h['sum'][True]/n1-h['sum'][False]/h['size'][False])[k]*n1[k]).sum()/n1[k].sum()
    far=f[z.d.values>25]; rng=np.random.default_rng(3); u,ix=np.unique(far.m,return_inverse=True); gc=far.g.astype('category').cat.codes.values; G=gc.max()+1; c=gc*2+far.s.values; C=np.zeros((len(u),G*2)); V=np.zeros((len(u),G*2)); np.add.at(C,(ix,c),1); np.add.at(V,(ix,c),far.v.values); B=[]
    for _ in range(500):
        W=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)); n=W@C; vv=W@V; n1,n0=n[1::2],n[0::2]; k=(n1>0)&(n0>0); B.append(((vv[1::2]/np.maximum(n1,1)-vv[0::2]/np.maximum(n0,1))[k]*n1[k]).sum()/n1[k].sum())
    print(w,'秒 25–36米 射−传（净xG）',round(eff(far,'v'),4),'误差',round(np.std(B),4),'射',round(far.v[far.s].mean(),4),'传',round(far.v[~far.s].mean(),4),'净进球 射−传',round(eff(far,'go'),4),'n',int(far.s.sum()),int((~far.s).sum()))
own,opp,go=fut(I,30); f=z.assign(s=s,v=own-opp)
for n,p in (('梅西',3359),('C罗',3322)):
    k=(f.pl==p)&(f.d>25); print(n,'25米外 射',int((k&f.s).sum()),'传',int((k&~f.s).sum()),'射占比',round((k&f.s).sum()/k.sum(),3),'传后30秒净xG',round(f.v[k&~f.s].mean(),4),'射后',round(f.v[k&f.s].mean(),4))
k=f.d>25; print('全体 射占比',round(f.s[k].mean(),3))
