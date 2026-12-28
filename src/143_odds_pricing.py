"""赔率怎样给两人计价：分球队的跌幅、折成胜率、同季同对手档次的实例"""
import json,numpy as np,pandas as pd; from scipy.stats import skellam,norm; O={}
def eff(z,y='y_ms'):
    g=[z.season,z.club]; dm=lambda c:c-c.groupby(g).transform('mean'); X=np.c_[dm(z.s.astype(float)),dm(z.t)]; R=dm(z[y]).values; I=np.linalg.inv(X.T@X); b=I@X.T@R; e=R-X@b; V=I@(X.T*e**2)@X@I*len(z)/(len(z)-2-z.groupby(g).ngroups); return float(b[0]),float(V[0,0]**.5)
nm=dict(messi='梅西',ronaldo='C罗')
for w in nm:
    d=pd.read_pickle(f'data/wowy_{w}.pkl'); d=d[(d.s==1)|(d.mins==0)].copy(); k0,_=eff(d); F=d[d.s==1]; me=np.where(F.h==1,F.xh,F.xa); op=np.where(F.h==1,F.xa,F.xh); T=me+op; S=me-op
    def pr(sh): s=S-sh; a,b=np.maximum((T+s)/2,.05),np.maximum((T-s)/2,.05); return [(1-skellam.cdf(0,a,b)).mean(),skellam.pmf(0,a,b).mean(),skellam.cdf(-1,a,b).mean()]
    p1,p0=pr(0),pr(k0); O[w]=dict(drop=k0,with_=p1,without=p0); print(nm[w],'平均跌幅',round(k0,3),'首发时 胜/平/负',np.round(p1,3).tolist(),'缺阵时',np.round(p0,3).tolist(),'每场积分',round(3*p1[0]+p1[1]-3*p0[0]-p0[1],3),'首发时平均让球',round(S.mean(),2))
    for (c,lab,lo,hi) in ((('Barcelona','巴萨 2004–2012',2004,2012),('Barcelona','巴萨 2013–2020',2013,2020),('Paris SG','巴黎',2021,2022)) if w=='messi' else (('Man United','曼联前期',2003,2008),('Real Madrid','皇马',2009,2017),('Juventus','尤文',2018,2021),('Man United','曼联后期',2021,2022))):
        z=d[(d.club==c)&d.season.between(lo,hi)]
        if len(z) and (z.s==0).sum()>3: r=eff(z); g=eff(z,'y_gd'); print('   ',lab,'缺阵',int((z.s==0).sum()),'赔率跌幅',np.round(r,3).tolist(),'真实',np.round(g,2).tolist())
        else: print('   ',lab,'场次不够',z.club.unique(),(z.s==0).sum() if len(z) else 0)
    # 实例：同季、同主客场、对手强度最接近的一对，跌幅最接近他的平均跌幅
    r=[]
    for (s,c,h),q in d.groupby(['season','club','h']):
        for x in q[q.s==0].itertuples():
            for y in q[q.s==1].itertuples():
                if abs(x.os-y.os)<.04 and abs((x.date-y.date).days)<60: r.append((abs((y.ms-x.ms)-k0),y.date.date(),x.date.date(),y.opp,x.opp,h,*[round(float(v),3) for v in((y.pH if h else y.pA),(x.pH if h else x.pA),y.ms,x.ms,y.os,x.os)]))
    r=sorted(r)[:6]; print('  实例（在场日期, 缺阵日期, 对手, 对手, 主场, 胜率在/缺, 预期净胜球在/缺, 对手强度）'); [print('   ',*q[1:]) for q in r]; print('   可配对数',len(r))
json.dump(O,open('data/audit/odds_pricing.json','w'))
