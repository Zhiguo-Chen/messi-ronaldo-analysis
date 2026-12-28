"""联赛每一场的夺冠杠杆：在该场开球时刻，用实际积分榜 + 模拟剩余赛程，得到 胜/平/负 三种结果下的夺冠概率"""
import pandas as pd,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
m=pd.read_pickle('data/matches.pkl').reset_index(drop=True); N=6000
def season(a):
    lg,ss,cl=a; d=m[(m.league==lg)&(m.season==ss)].sort_values('date').reset_index(drop=True); T=sorted(set(d.home)|set(d.away)); ix={t:i for i,t in enumerate(T)}; H=d.home.map(ix).values;A=d.away.map(ix).values; n=len(T); rng=np.random.default_rng(ss*7+len(lg)); me=ix[cl]
    lh=d.xh.fillna(1.45).values;la=d.xa.fillna(1.1).values; G1=rng.poisson(lh,(N,len(d)));G2=rng.poisson(la,(N,len(d))); p1=np.where(G1>G2,3,np.where(G1==G2,1,0));p2=np.where(G2>G1,3,np.where(G1==G2,1,0)); gd=(G1-G2)
    # 按比赛日分组：同日其他场次一律视为未知（用模拟值），避免偷看结果
    h2=lg in('ES1','IT1')   # 西甲、意甲同分先看相互战绩；英超、法甲看净胜球
    hg,ag=d.hg.values,d.ag.values; ap1=np.where(hg>ag,3,np.where(hg==ag,1,0));ap2=np.where(ag>hg,3,np.where(hg==ag,1,0))
    out=[]; DT=d.date.values; days=np.unique(DT); S=np.zeros((N,n)); SG=np.zeros((N,n)); oth=np.delete(np.arange(n),me)
    for day in days[::-1]:
        I=np.where(DT==day)[0]; pre=np.where(DT<day)[0]; C=np.zeros(n);CG=np.zeros(n); np.add.at(C,H[pre],ap1[pre]);np.add.at(C,A[pre],ap2[pre]);np.add.at(CG,H[pre],hg[pre]-ag[pre]);np.add.at(CG,A[pre],ag[pre]-hg[pre])
        mine=[i for i in I if me in(H[i],A[i])]
        for i in I:
            if i in mine: continue
            S[:,H[i]]+=p1[:,i];S[:,A[i]]+=p2[:,i];SG[:,H[i]]+=gd[:,i];SG[:,A[i]]-=gd[:,i]
        for i in mine:
            sd=1 if H[i]==me else -1; op=A[i] if sd==1 else H[i]; r=[]
            hh=np.zeros(n)   # 截至该日之前的相互战绩（积分差，再净胜球差）；只踢过一场时本场结果也会改变它
            for q in pre:
                if H[q]==me: hh[A[q]]+=ap1[q]-ap2[q]+.01*(hg[q]-ag[q])
                elif A[q]==me: hh[H[q]]+=ap2[q]-ap1[q]+.01*(ag[q]-hg[q])
            for pm,po,dg in ((3,0,1.6),(1,1,0),(0,3,-1.6)):
                P=S+C; G=SG+CG; P[:,me]+=pm;P[:,op]+=po;G[:,me]+=dg;G[:,op]-=dg; df=P[:,[me]]-P[:,oth]
                if h2: hx=hh.copy(); hx[op]+=pm-po+.01*dg; tb=np.where(hx[oth]>0,1.,np.where(hx[oth]<0,0.,.5))[None,:]
                else: g_=G[:,[me]]-G[:,oth]; tb=np.where(g_>0,1.,np.where(g_<0,0.,.5))
                w=np.where(df>0,1.,np.where(df<0,0.,tb)); r.append(w.prod(1).mean())
            out.append((lg,ss,cl,d.date[i],T[op],sd,lh[i] if sd==1 else la[i],la[i] if sd==1 else lh[i],hg[i] if sd==1 else ag[i],ag[i] if sd==1 else hg[i],*r))
            S[:,H[i]]+=p1[:,i];S[:,A[i]]+=p2[:,i];SG[:,H[i]]+=gd[:,i];SG[:,A[i]]-=gd[:,i]
    return out[::-1]
J=[('ES1',s,'Barcelona') for s in range(2004,2021)]+[('FR1',s,'Paris SG') for s in (2021,2022)]+[('GB1',s,'Man United') for s in (*range(2003,2009),2021,2022)]+[('ES1',s,'Real Madrid') for s in range(2009,2018)]+[('IT1',s,'Juventus') for s in range(2018,2022)]
if __name__=='__main__':
    with ProcessPoolExecutor(5) as ex: R=[y for x in ex.map(season,J) for y in x]
    r=pd.DataFrame(R,columns='league season club date opp side lf la gf ga vw vd vl'.split()); r['lev']=r.vw-r.vl; r.to_pickle('data/lev_league.pkl')
    f=r.sort_values('date').groupby(['club','season']); z=f.agg(p0=('vw','first'),last=('vw','last'),lev=('lev','mean')).round(3); e=f.tail(1); e=e.assign(end=np.select([e.gf>e.ga,e.gf==e.ga],[e.vw,e.vd],e.vl)); print(z.join(e.set_index(['club','season']).end.round(2)).to_string()); print(r.nlargest(8,'lev')[['club','date','opp','gf','ga','vw','vd','vl']])
