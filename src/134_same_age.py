"""第二份外部审查 N1、N3、N4：同龄 29–35 岁两把尺子；只看已拿到的冠军；内马尔按赛季重抽"""
import json,sys; import numpy as np,pandas as pd; from scipy.stats import norm; rng=np.random.default_rng(134); O={}
age=json.load(open('data/audit/age_same.json')); a=next(v for k,v in age.items() if k.startswith('同龄')); t=.044*2**.5; O['同龄模型']=[a[0],a[1],a[2],a[3],float(norm.cdf(a[2]/a[3])),float(norm.cdf(a[2]/np.hypot(a[3],t)))]; print('同龄 模型 梅/罗/差/sd/把握/加结构误差',np.round(O['同龄模型'],3).tolist())
W={w:pd.read_pickle(f'data/wowy_{w}.pkl') for w in('messi','ronaldo')}; YR=dict(messi=(2016,2022),ronaldo=(2014,2020))
def eff(z,y):
    g=[z.season,z.club]; dm=lambda c:c-c.groupby(g).transform('mean'); X=np.c_[dm(z.s.astype(float)),dm(z.t)]; R=dm(z[y]).values; I=np.linalg.inv(X.T@X); b=I@X.T@R; e=R-X@b; V=I@(X.T*e**2)@X@I*len(z)/(len(z)-2-z.groupby(g).ngroups); return float(b[0]),float(V[0,0]**.5)
for lab,f in (('整场没上',lambda d:(d.s==1)|(d.mins==0)),('没有首发',lambda d:d.s>=0)):
    r={w:(lambda z:(int((z.s==0).sum()),*eff(z,'y_ms'),*eff(z,'y_gd')))(d[f(d)&d.season.between(*YR[w])]) for w,d in W.items()}; x,y=r['messi'],r['ronaldo']; d,s=x[1]-y[1],np.hypot(x[2],y[2]); O['同龄赔率|'+lab]=[*map(float,(x[1],x[2],y[1],y[2],d,s,norm.cdf(d/s))),x[0],y[0]]; print('同龄 赔率',lab,'梅',np.round(x,3).tolist(),'罗',np.round(y,3).tolist(),'差',round(d,3),'±',round(s,3),'把握',round(norm.cdf(d/s),3))
# N3：固定真实赛果，只看已夺冠的联赛赛季
m=pd.read_pickle('data/matches.pkl'); LG={'messi':{2004:'ES1',2005:'ES1',2008:'ES1',2009:'ES1',2010:'ES1',2012:'ES1',2014:'ES1',2015:'ES1',2017:'ES1',2018:'ES1',2021:'FR1',2022:'FR1'},'ronaldo':{2006:'GB1',2007:'GB1',2008:'GB1',2011:'ES1',2016:'ES1',2018:'IT1',2019:'IT1'}}; pt=lambda g:(g==0)*1+(g>0)*3
def post(w,loss,n=20000):
    s=0; lo=0
    for y,l in LG[w].items():
        d=W[w]; d=d[(d.season==y)&(d.league==l)]; c=d.club.iloc[0]; q=m[(m.league==l)&(m.season==y)]; P=pd.concat([pd.Series(pt((q.hg-q.ag).values),index=q.home),pd.Series(pt((q.ag-q.hg).values),index=q.away)]).groupby(level=0).sum(); op=P.drop(c); full=q[(q.home==c)|(q.away==c)]; gd=np.where(full.home==c,full.hg-full.ag,full.ag-full.hg); o=np.where(full.home==c,full.away,full.home); mn=d.set_index('opp'); mins=[float(d[(d.opp==u)&(d.h==(h==c))].mins.sum()) for u,h in zip(o,full.home)]; ix=op.index.get_indexer(o); assert (ix>=0).all() and len(gd) in(34,38)
        k=rng.poisson(loss*np.array(mins)/90,size=(n,len(gd))); g=gd-k; me=pt(g).sum(1); M=np.eye(len(op))[ix]; ot=op.values+(pt(-g)-pt(-gd))@M; top=ot.max(1); s+=(top>me).mean()+.5*(top==me).mean()
    return float(s)
for lab,a_,b_ in (('模型',.217,.056),('赔率',.279,.215),('两人相同 .30',.30,.30),('两人相同 .20',.20,.20)): O['事后冠军|'+lab]=[post('messi',a_),post('ronaldo',b_)]; print('只看已拿到的联赛冠军（12 / 7）',lab,np.round(O['事后冠军|'+lab],2).tolist())
# N4
a=pd.read_pickle('data/c_ap.pkl'); a=a[a.player_id.isin([28003,68290])&a.season.isin([2014,2015,2016,2021,2022])].assign(ga=lambda q:q.npg+q.ast); k=a.groupby(['season','player_id'])[['ga','minutes_played']].sum().unstack(); i=np.array(np.meshgrid(*[range(5)]*5)).reshape(5,-1).T; v=k.values[i].sum(1); r=v[:,0]/v[:,2]-v[:,1]/v[:,3]; O['内马尔按季']=[float((r>0).mean()),*map(float,np.percentile(r*90,[2.5,97.5]))]; print('梅西对内马尔 同队五季 按季重抽',np.round(O['内马尔按季'],3).tolist(),k.round(0).to_string())
json.dump(O,open('data/audit/ext2.json','w'),ensure_ascii=False)
