"""联赛：每季从第一轮起整季拿掉他，夺冠概率少多少（一组影响力取值）。同一批随机数。用法 112l 份 总份数"""
import sys,os,numpy as np,pandas as pd; from scipy.stats import poisson; OUT=os.environ.get('AUD','data/audit'); m=pd.read_pickle('data/matches.pkl').reset_index(drop=True); r=pd.read_pickle('data/cwpa_bridge.pkl'); r=r[r.cg=='联赛']; L=pd.read_pickle('data/lev_league.pkl').drop_duplicates(['club','season'])[['league','club','season']]; N=16000; GRID=(0.,.1,.2,.3,.45,.6)
def one(lg,cl,ss,who):
    d=m[(m.league==lg)&(m.season==ss)].reset_index(drop=True); T=sorted(set(d.home)); ix={t:i for i,t in enumerate(T)}; H=d.home.map(ix).values; A=d.away.map(ix).values; lh=d.xh.fillna(1.45).values; la=d.xa.fillna(1.1).values; q=r[(r.who==who)&(r.season==ss)]; me=ix[cl]; D=np.zeros(len(d))
    for x in q.itertuples():
        k=np.where(((d.home==cl)|(d.away==cl))&((d.date-x.date).abs()<=pd.Timedelta(days=1)))[0]
        if len(k): D[k[0]]=min(x.mins,90)/90
    g=np.random.default_rng(ss*13+me); B=np.zeros((N,len(T)),np.float32); Q=[np.zeros((N,len(T)),np.float32) for _ in GRID]
    def add(M,i,z): z=z.astype(np.float32); M[:,H[i]]+=3*(z>0)+(z==0)+z*1e-3; M[:,A[i]]+=3*(z<0)+(z==0)-z*1e-3
    for i in range(len(d)):
        if D[i]==0: add(B,i,g.poisson(lh[i],N)-g.poisson(la[i],N))
        else:
            sg=1 if H[i]==me else -1; u,v=g.random(N),g.random(N)
            for M,e in zip(Q,GRID): add(M,i,poisson.ppf(u,max(lh[i]-.5*e*D[i]*sg,.05))-poisson.ppf(v,max(la[i]+.5*e*D[i]*sg,.05)))
    return (who,f'{cl} {ss}','联赛',ss,float(q.dl.mean()),float(D.sum()/38),len(q),*[float(((B+M).argmax(1)==me).mean()) for M in Q])
J=[(x.league,x.club,x.season,'messi' if x.club in('Barcelona','Paris SG') else 'ronaldo') for x in L.itertuples()]; J=[j for j in J if not(j[1]=='Man United' and j[2]==2022)]+[('ES1','Barcelona',s,'neymar') for s in range(2013,2017)]+[('FR1','Paris SG',s,'neymar') for s in range(2017,2023)]; a,n=int(sys.argv[1]),int(sys.argv[2]); pd.DataFrame([one(*j) for j in J[a::n]],columns=['who','camp','comp','yr','dl','share','n',*[f'p{i}' for i in range(6)]]).to_pickle(f'{OUT}/lgr_{a}.pkl')
