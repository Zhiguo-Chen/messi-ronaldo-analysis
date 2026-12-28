"""D3 联赛：逐场相加 vs 从第一轮起整季拿掉（换成现行影响力）。同一批随机数，只重抽他出场的比赛。用法 99 份 总份数"""
import sys,os,numpy as np,pandas as pd; from scipy.stats import poisson; OUT=os.environ.get('AUD','data/audit'); m=pd.read_pickle('data/matches.pkl').reset_index(drop=True); r=pd.read_pickle('data/cwpa_bridge.pkl'); r=r[(r.cg=='联赛')&r.who.isin(['messi','ronaldo'])]; L=pd.read_pickle('data/lev_league.pkl').drop_duplicates(['club','season'])[['league','club','season']]; N=16000
def one(lg,cl,ss,who):
    d=m[(m.league==lg)&(m.season==ss)].reset_index(drop=True); T=sorted(set(d.home)); ix={t:i for i,t in enumerate(T)}; H=d.home.map(ix).values; A=d.away.map(ix).values; lh=d.xh.fillna(1.45).values; la=d.xa.fillna(1.1).values; q=r[(r.who==who)&(r.season==ss)]; me=ix[cl]; D=np.zeros(len(d))
    for x in q.itertuples():
        k=np.where(((d.home==cl)|(d.away==cl))&((d.date-x.date).abs()<=pd.Timedelta(days=1)))[0]
        if len(k): D[k[0]]=x.dl*min(x.mins,90)/90
    g=np.random.default_rng(ss*13+me); P=np.zeros((N,len(T)),np.float32); Q=np.zeros((N,len(T)),np.float32)
    for i in range(len(d)):
        def add(M,a,b,u,v): z=(poisson.ppf(u,a)-poisson.ppf(v,b)).astype(np.float32); M[:,H[i]]+=3*(z>0)+(z==0)+z*1e-3; M[:,A[i]]+=3*(z<0)+(z==0)-z*1e-3
        if D[i]==0: z=(g.poisson(lh[i],N)-g.poisson(la[i],N)).astype(np.float32); h=3*(z>0)+(z==0)+z*1e-3; a=3*(z<0)+(z==0)-z*1e-3; P[:,H[i]]+=h;Q[:,H[i]]+=h;P[:,A[i]]+=a;Q[:,A[i]]+=a
        else: sg=1 if H[i]==me else -1; u,v=g.random(N),g.random(N); add(P,lh[i],la[i],u,v); add(Q,max(lh[i]-.5*D[i]*sg,.05),max(la[i]+.5*D[i]*sg,.05),u,v)
    b,c=(P.argmax(1)==me).mean(),(Q.argmax(1)==me).mean(); return who,cl,ss,b,b-c,float((q.A1*q.dl).sum())
J=[(x.league,x.club,x.season,'messi' if x.club in('Barcelona','Paris SG') else 'ronaldo') for x in L.itertuples()]; J=[j for j in J if not(j[1]=='Man United' and j[2]==2022)]; a,n=int(sys.argv[1]),int(sys.argv[2]); pd.DataFrame([one(*j) for j in J[a::n]],columns='who club s base direct permatch'.split()).to_pickle(f'{OUT}/lgd_{a}.pkl')
