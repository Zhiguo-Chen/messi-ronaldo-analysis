"""账本在各种记法下谁领先：助攻份额 × 点球 × 奖杯权重 × 时间窗，全部列出；并输出页面用的分季数据"""
import sys,os,json,numpy as np,pandas as pd; OUT=os.environ.get('AUD','data/audit'); rng=np.random.default_rng(107); L=pd.read_pickle(f'{OUT}/ledger2.pkl'); x=L['x']; r=pd.read_pickle(f'{OUT}/match_fix.pkl'); CG=['联赛','欧冠','世界杯','洲际']; x['ty']=np.where(x.kind!='goal',3,np.where(x.pen.astype(bool),2,1)); x['asd']=x.g*x.pa; bd=dict(messi=pd.Timestamp('1987-06-24'),ronaldo=pd.Timestamp('1985-02-05')); x['age']=[(d-bd[w]).days/365.25 for d,w in zip(x.date,x.who)]
SS={w:np.sort(r[r.who==w].season.unique()) for w in bd}; T={}
for w in bd:
    for i,c in enumerate(CG):
        q=x[(x.who==w)&(x.cg==c)]; f=lambda v,m:v[m].groupby(q.season[m]).sum().reindex(SS[w]).fillna(0).values
        T[w,i]=np.stack([f(q.g,q.ty==1),f(q.asd,q.ty==1),f(q.g,q.ty==2),f(q.g,q.ty==3)])   # 非点球进球、其中有人助攻部分、点球、助攻
P={f'{w}':[[[round(float(v),5) for v in T[w,i][k]] for k in range(4)] for i in range(4)] for w in bd}; json.dump(dict(ss={w:[int(s) for s in SS[w]] for w in SS},t=P),open(f'{OUT}/ledger_page.json','w'))
IDX={w:rng.integers(0,len(SS[w]),(6000,len(SS[w]))) for w in bd}; WT={'每座一样重':(1,1,1,1),'欧冠2 世界杯3':(1,2,3,1),'欧冠2.5 世界杯3 洲际2.5':(1,2.5,3,2.5),'只算俱乐部':(1,1,0,0),'不算世界杯':(1,1,0,1),'欧冠3 其余1':(1,3,1,1)}; R=[]
for a in(0,.1,.2,.25,.33,.4,.5):
    for p in(1,.5,.22,0):
        for n,wt in WT.items():
            v={w:sum(k*(T[w,i][0]-a*T[w,i][1]+p*T[w,i][2]+a*T[w,i][3]) for i,k in enumerate(wt)) for w in bd}; m,c=[v[w][IDX[w]].sum(1) for w in('messi','ronaldo')]; R.append((a,p,n,v['messi'].sum(),v['ronaldo'].sum(),(m>c).mean()))
R=pd.DataFrame(R,columns='a p w m r P'.split()); print('记法总数',len(R),'梅西点估计领先',int((R.m>R.r).sum()),'梅西把握≥95%',int((R.P>=.95).sum()),'C罗把握≥95%',int((R.P<=.05).sum()),'把握范围',R.P.min().round(2),R.P.max().round(2)); print(R.groupby('w').P.agg(['min','median','max']).round(2).to_string()); print(R.groupby('a').P.agg(['min','median','max']).round(2).to_string())
