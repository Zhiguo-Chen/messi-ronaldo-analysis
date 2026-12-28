"""联赛比赛分量，只用开球当天已知的信息：其余赛程用“截至当天的赔率 + 上季实力”推算，不再用后来场次的收盘赔率。用法 110 份 总份数"""
import sys,os,numpy as np,pandas as pd; OUT=os.environ.get('AUD','data/audit'); m=pd.read_pickle('data/matches.pkl'); m['sup']=m.xh-m.xa; m['tot']=m.xh+m.xa; L=pd.read_pickle('data/lev_league.pkl'); J=[tuple(x) for x in L.drop_duplicates(['league','club','season'])[['league','club','season']].values]; N=3000
def rate(d,T,prior,lam,day=None):   # 市场隐含净胜球 = 主场 + 主队 − 客队；向先验收缩
    ix={t:i for i,t in enumerate(T)}; k=d.sup.notna().values; H=d.home.map(ix).values[k]; A=d.away.map(ix).values[k]; y=d.sup.values[k]; w=np.ones(k.sum()) if day is None else .5**((day-d.date.values[k]).astype('timedelta64[D]').astype(float)/90); n=len(T); X=np.zeros((len(y),n+1)); r=np.arange(len(y)); X[r,H]=1; X[r,A]=-1; X[:,-1]=1; W=X*w[:,None]; G=W.T@X+np.diag(np.r_[np.full(n,lam),1.]); b=np.linalg.solve(G,W.T@y+np.r_[lam*prior,.35]); return b[:-1],b[-1]
def one(lg,cl,ss):
    d=m[(m.league==lg)&(m.season==ss)].sort_values('date').reset_index(drop=True); p=m[(m.league==lg)&(m.season==ss-1)]; T=sorted(set(d.home)|set(d.away)); ix={t:i for i,t in enumerate(T)}; n=len(T); me=ix[cl]
    if len(p): Tp=sorted(set(p.home)|set(p.away)); b,_=rate(p,Tp,np.zeros(len(Tp)),.5); q=dict(zip(Tp,b)); lo=np.mean(sorted(b)[:3]); pr=np.array([.85*q[t] if t in q else .85*lo for t in T])
    else: pr=np.zeros(n)
    pr-=pr.mean(); H=d.home.map(ix).values; A=d.away.map(ix).values; DT=d.date.values; hg,ag=d.hg.values,d.ag.values; pt1=np.where(hg>ag,3,np.where(hg==ag,1,0)); pt2=np.where(ag>hg,3,np.where(hg==ag,1,0)); h2=lg in('ES1','IT1'); rng=np.random.default_rng(ss*31+me); oth=np.delete(np.arange(n),me); out=[]
    for i in np.where((H==me)|(A==me))[0]:
        day=DT[i]; pre=np.where(DT<day)[0]; b,h=rate(d.iloc[np.where(DT<=day)[0]],T,pr,3.,day); fut=np.array([j for j in np.where(DT>=day)[0] if j!=i],int); C=np.zeros(n); CG=np.zeros(n); np.add.at(C,H[pre],pt1[pre]); np.add.at(C,A[pre],pt2[pre]); np.add.at(CG,H[pre],hg[pre]-ag[pre]); np.add.at(CG,A[pre],ag[pre]-hg[pre]); P=np.tile(C,(N,1)); GD=np.tile(CG,(N,1))
        if len(fut):
            su=h+b[H[fut]]-b[A[fut]]; same=DT[fut]==day; s0=d.sup.values[fut]; su=np.where(same&np.isfinite(s0),s0,su); tt=np.nanmean(d.tot.values[DT<=day]) if np.isfinite(d.tot.values[DT<=day]).any() else 2.6; D=(rng.poisson(np.maximum((tt+su)/2,.15),(N,len(fut)))-rng.poisson(np.maximum((tt-su)/2,.15),(N,len(fut)))).astype(float); Mh=np.zeros((len(fut),n)); Ma=np.zeros((len(fut),n)); r=np.arange(len(fut)); Mh[r,H[fut]]=1; Ma[r,A[fut]]=1; P+=(3.*(D>0)+(D==0))@Mh+(3.*(D<0)+(D==0))@Ma; GD+=D@(Mh-Ma)
        hh=np.zeros(n)
        for q in pre:
            if H[q]==me: hh[A[q]]+=pt1[q]-pt2[q]+.01*(hg[q]-ag[q])
            elif A[q]==me: hh[H[q]]+=pt2[q]-pt1[q]+.01*(ag[q]-hg[q])
        op=A[i] if H[i]==me else H[i]; v=[]
        for x,y,g in((3,0,1.6),(1,1,0),(0,3,-1.6)):
            Q=P.copy(); E=GD.copy(); Q[:,me]+=x; Q[:,op]+=y; E[:,me]+=g; E[:,op]-=g; df=Q[:,[me]]-Q[:,oth]
            if h2: hx=hh.copy(); hx[op]+=x-y+.01*g; tb=np.where(hx[oth]>0,1.,np.where(hx[oth]<0,0.,.5))[None]
            else: z=E[:,[me]]-E[:,oth]; tb=np.where(z>0,1.,np.where(z<0,0.,.5))
            v.append(np.where(df>0,1.,np.where(df<0,0.,tb)).prod(1).mean())
        out.append((lg,cl,ss,d.date[i],*v))
    return out
a,n=int(sys.argv[1]),int(sys.argv[2]); pd.DataFrame([y for j in J[a::n] for y in one(*j)],columns='league club season date nw nd nl'.split()).to_pickle(f'{OUT}/nl_{a}.pkl')
