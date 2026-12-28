"""独立核验：逐场贡献之和 vs 从赛季第一天起整季拿掉他(λ 按 δ×出场时间调低)重新模拟的夺冠概率差（联赛，全部赛季）"""
import pandas as pd,numpy as np,json
from concurrent.futures import ProcessPoolExecutor
m=pd.read_pickle('data/matches.pkl').reset_index(drop=True); r=pd.read_pickle('data/cwpa_final2.pkl'); r=r[r.cg=='联赛'].rename(columns={'shape':'shp'}); lv=json.load(open('output/cwpa.json'))['lv']; L=pd.read_pickle('data/lev_league.pkl').drop_duplicates(['club','season'])[['league','club','season']]; N=40000
def one(a):
    lg,cl,ss,who=a; d=m[(m.league==lg)&(m.season==ss)].reset_index(drop=True); T=sorted(set(d.home)); ix={t:i for i,t in enumerate(T)}; H=d.home.map(ix).values;A=d.away.map(ix).values; lh=d.xh.fillna(1.45).values.copy();la=d.xa.fillna(1.1).values.copy(); q=r[(r.who==who)&(r.season==ss)]; me=ix[cl]; D=np.zeros(len(d))
    for x in q.itertuples():
        k=np.where(((d.home==cl)|(d.away==cl))&((d.date-x.date).abs()<=pd.Timedelta(days=1)))[0]
        if len(k): D[k[0]]=x.shp*lv[who]*min(x.mins,90)/90
    def p(D,seed):
        g=np.random.default_rng(seed); sg=np.where(H==me,1,np.where(A==me,-1,0)); G1=g.poisson(np.maximum(lh-.5*D*sg,.05),(N,len(d)));G2=g.poisson(np.maximum(la+.5*D*sg,.05),(N,len(d))); P=np.zeros((N,len(T)))
        for i in range(len(d)): z=G1[:,i]-G2[:,i]; P[:,H[i]]+=3*(z>0)+(z==0)+z*1e-3; P[:,A[i]]+=3*(z<0)+(z==0)-z*1e-3
        return (P.argmax(1)==me).mean()
    b,c=p(D*0,1),p(D,1); return who,cl,ss,b,c,b-c,q.A.sum()
J=[(x.league,x.club,x.season,'messi' if x.club in('Barcelona','Paris SG') else 'ronaldo') for x in L.itertuples()]; J=[j for j in J if not(j[1]=='Man United' and j[2]==2022)]
if __name__=='__main__':
    with ProcessPoolExecutor(5) as ex: R=pd.DataFrame(list(ex.map(one,J)),columns='who club s base without direct permatch'.split())
    print(R.groupby('who')[['direct','permatch']].sum().round(3)); print(R.groupby('club')[['base','without','direct','permatch']].mean().round(3)); print('逐季相关',round(R.direct.corr(R.permatch),3))
