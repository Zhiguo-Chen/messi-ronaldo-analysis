"""射术逐脚检验：先估“普通人在这个机会下的进球率”（不含三位主角），再给每名射手一个总偏差和一个按射门类型的偏差（都向 0 收缩）。
2017–2019 挑收缩强度，2020–2024 逐季只考一次；最后让梅西和C罗踢同一批机会。想法来自外部审查 research，程序独立重写。
在项目根目录运行：python3 补充_第二轮外审/03_射术逐脚.py"""
import glob,json,os,numpy as np,pandas as pd,pyreadr; from scipy.special import expit,logit; from sklearn.linear_model import LogisticRegression
H=os.path.dirname(os.path.abspath(__file__)); c=['league','season','player_id','match_id','X','Y','xG','result','situation','shotType','lastAction','player_assisted','h_a','home_away','minute']
d=pd.concat([pyreadr.read_r(f)[None][c] for f in sorted(glob.glob('data/raw/ust/*.rds'))]); d['season']=d.season.astype(int); d=d[(d.result!='OwnGoal')&(d.situation!='Penalty')&(d.season<=2024)].reset_index(drop=True)
y=(d.result=='Goal').values*1.; pid,pp=np.unique(d.player_id.astype(int),return_inverse=True); M,C,N=2097,2371,2099; star=np.isin(d.player_id.astype(int),[M,C,N]); yr=d.season.values
ty=np.select([d.situation=='DirectFreekick',d.shotType=='Head',d.shotType=='LeftFoot',d.shotType=='RightFoot'],[0,1,2,3],4); l=logit(d.xG.astype(float).clip(.0005,.99)); x=105*(1-d.X.astype(float)); w=68*(d.Y.astype(float)-.5).abs(); dist=np.hypot(x,w); ang=np.arctan2(7.32*x,x*x+w*w-3.66**2)
F=np.c_[l,l.clip(-3,1),dist/20,np.log1p(dist),ang,d.h_a.fillna(d.home_away)=='h',d.player_assisted.notna(),pd.get_dummies(d[['league','shotType','situation','lastAction']]).values].astype(float)
def base(tr): return LogisticRegression(C=.3,solver='newton-cholesky',max_iter=60).fit(F[tr&~star],y[tr&~star])
def mod(off,i,t,g,la,lt,n,it=25):   # 射手偏差 a ~ N(0,1/la)，类型偏差 v ~ N(0,1/lt)，交替牛顿
    a=np.zeros(n); v=np.zeros((n,5)); k=i*5+t
    for _ in range(it):
        p=expit(off+a[i]+v.ravel()[k]); a+=(np.bincount(i,g-p,n)-la*a)/(np.bincount(i,p*(1-p),n)+la); p=expit(off+a[i]+v.ravel()[k]); v+=(np.bincount(k,g-p,n*5).reshape(n,5)-lt*v)/(np.bincount(k,p*(1-p),n*5).reshape(n,5)+lt)
    return a,v
ll=lambda g,p:-(g*np.log(p)+(1-g)*np.log1p(-p)); n=len(pid); G=[(a,t) for a in(20,45,90,180) for t in(40,120,1e9)]; dev={g:0 for g in G}; T=[]
for s in range(2017,2025):
    tr,te=yr<s,yr==s; m=base(tr); o1,o2=m.decision_function(F[tr]),m.decision_function(F[te]); best=min(dev,key=dev.get) if s>=2020 else None
    for g in ([best] if best else G):
        a,v=mod(o1,pp[tr],ty[tr],y[tr],*g,n); p=expit(o2+a[pp[te]]+v[pp[te],ty[te]]); q=ll(y[te],expit(o2))-ll(y[te],p); k=~star[te]
        if best: T.append(pd.DataFrame(dict(s=s,lg=d.league.values[te][k],p=pp[te][k],gain=q[k],b=ll(y[te],expit(o2))[k])))
        else: dev[g]-=q[k].sum()
T=pd.concat(T); rng=np.random.default_rng(3)
def boot(key): z=T.groupby(key).gain.agg(['sum','size']).values; B=rng.integers(0,len(z),(10000,len(z))); u=z[B].sum(1); return np.percentile(u[:,0]/u[:,1],[2.5,97.5])
R=dict(收缩=best,脚数=len(T),基准损失=T.b.mean(),改善=T.gain.mean(),区间_联赛季=boot(['s','lg']).tolist(),区间_球员=boot('p').tolist(),逐季=T.groupby('s').gain.mean().to_dict()); print(R)
# 两人踢同一批机会
def pool(lo,hi,sel=lambda t:t>=0):
    tr=(yr>=lo)&(yr<=hi); off=base(tr).decision_function(F); j=tr&np.isin(d.player_id.astype(int),[M,C]); mk=j&sel(ty); Z=np.c_[np.ones(mk.sum()),np.eye(5)[ty[mk]]]; o={}
    for nm,q in(('梅西',M),('C罗',C)):
        k=tr&(d.player_id.astype(int)==q).values; X=np.c_[np.ones(k.sum()),np.eye(5)[ty[k]]]; P=np.diag([best[0]]+[best[1]]*5); b=np.zeros(6)
        for _ in range(30): p=expit(off[k]+X@b); A=P+(X.T*(p*(1-p)))@X; b+=np.linalg.solve(A,X.T@(y[k]-p)-P@b)
        S=rng.multivariate_normal(b,np.linalg.inv(A),6000); o[nm]=np.array([expit(off[mk]+Z@s).mean()*100 for s in S]); o[nm+'点']=float(expit(off[mk]+Z@b).mean()*100); o[nm+'脚']=int(k.sum()); o[nm+'球']=int(y[k].sum())
    u=o['梅西']-o['C罗']; return dict(脚数=int(mk.sum()),梅西=o['梅西点'],C罗=o['C罗点'],差=o['梅西点']-o['C罗点'],区间=np.percentile(u,[2.5,97.5]).tolist(),把握=float((u>0).mean()),实际={k:o[k] for k in o if k[-1] in '脚球'})
for nm,a in(('全部机会 2014–2022',(2014,2022)),('同在西甲 2014–2017',(2014,2017)),('只用头球机会',(2014,2022,lambda t:t==1)),('只用脚踢机会（不含任意球）',(2014,2022,lambda t:(t==2)|(t==3))),('只用直接任意球',(2014,2022,lambda t:t==0))): R[nm]=pool(*a); print(nm,R[nm])
json.dump(R,open(f'{H}/结果/03_射术逐脚.json','w'),ensure_ascii=False,indent=1,default=float)
