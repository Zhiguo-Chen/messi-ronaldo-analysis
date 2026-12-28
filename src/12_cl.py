"""欧冠归因：用赔率隐含强度+联赛修正，按真实对阵模拟；把他换成替补(强度-δ)再模拟"""
import pandas as pd,numpy as np,json
from scipy.stats import skellam
c=pd.read_pickle('data/club_matches.pkl'); S=c.groupby(['league','season','club']).y_ms.mean(); cid=c.dropna(subset=['cid']).drop_duplicates('cid').set_index('cid'); s_id=c.dropna(subset=['cid']).groupby(['cid','season']).y_ms.mean()
g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','competition_id','season','round','home_club_id','away_club_id','home_club_goals','away_club_goals','date']); q=g[g.competition_id.isin(['CL','EL'])].copy()
q['sh']=[s_id.get((a,b)) for a,b in zip(q.home_club_id,q.season)]; q['sa']=[s_id.get((a,b)) for a,b in zip(q.away_club_id,q.season)]; q=q.dropna(subset=['sh','sa']); LG=['ES1','GB1','IT1','FR1','L1']; lh=q.home_club_id.map(cid.league); la=q.away_club_id.map(cid.league)
y=(q.home_club_goals-q.away_club_goals).clip(-5,5); X=np.c_[(q['round']!='Final').astype(float),q.sh-q.sa,*[(lh==k).astype(float)-(la==k).astype(float) for k in LG[1:]]]; b,*_=np.linalg.lstsq(X.astype(float),y.values.astype(float),rcond=None); off=dict(zip(LG,[0,*b[2:]])); print('欧战样本',len(q),'主场',b[0].round(2),'强度系数',b[1].round(2),'联赛修正(相对西甲)',{k:round(v,2) for k,v in off.items()})
H,k=b[0],b[1]; TG=2.8
def r(l,s,t): return k*S[l,s,t]+off[l]
def pg(sup): a=max((TG+sup)/2,.15); return a,max(TG-a,.15)
def tie(d,final=False):
    if final: a,b_=pg(d); return 1-skellam.cdf(0,a,b_)+skellam.pmf(0,a,b_)*.5*(1+np.tanh(d*.35))
    a1,b1=pg(d-H);a2,b2=pg(d+H); a,b_=a1+a2,b1+b2; return 1-skellam.cdf(0,a,b_)+skellam.pmf(0,a,b_)*.5*(1+np.tanh(d*.35))
P={('Ronaldo','曼联 2008','GB1',2007,'Man United'):[('FR1','Lyon'),('IT1','Roma'),('ES1','Barcelona'),('GB1','Chelsea')],
('Ronaldo','皇马 2014','ES1',2013,'Real Madrid'):[('L1','Schalke 04'),('L1','Dortmund'),('L1','Bayern Munich'),('ES1','Ath Madrid')],
('Ronaldo','皇马 2016','ES1',2015,'Real Madrid'):[('IT1','Roma'),('L1','Wolfsburg'),('GB1','Man City'),('ES1','Ath Madrid')],
('Ronaldo','皇马 2017','ES1',2016,'Real Madrid'):[('IT1','Napoli'),('L1','Bayern Munich'),('ES1','Ath Madrid'),('IT1','Juventus')],
('Ronaldo','皇马 2018','ES1',2017,'Real Madrid'):[('FR1','Paris SG'),('IT1','Juventus'),('L1','Bayern Munich'),('GB1','Liverpool')],
('Messi','巴萨 2009','ES1',2008,'Barcelona'):[('FR1','Lyon'),('L1','Bayern Munich'),('GB1','Chelsea'),('GB1','Man United')],
('Messi','巴萨 2011','ES1',2010,'Barcelona'):[('GB1','Arsenal'),None,('ES1','Real Madrid'),('GB1','Man United')],
('Messi','巴萨 2015','ES1',2014,'Barcelona'):[('GB1','Man City'),('FR1','Paris SG'),('L1','Bayern Munich'),('IT1','Juventus')],
('Post','皇马 2022','ES1',2021,'Real Madrid'):[('FR1','Paris SG'),('GB1','Chelsea'),('GB1','Man City'),('GB1','Liverpool')],
('Post','皇马 2024','ES1',2023,'Real Madrid'):[('L1','RB Leipzig'),('GB1','Man City'),('L1','Bayern Munich'),('L1','Dortmund')]}
O=[]
for (w,t,l,s,cl),op in P.items():
    me=r(l,s,cl); o=[(r(x[0],s,x[1]) if x else -.1) for x in op]; f=lambda dl:np.prod([tie(me-dl-z,i==3) for i,z in enumerate(o)]); p={d:f(d) for d in (0,.1,.2,.3,.4,.5,.6,.7)}; O.append(dict(who=w,t=t,str=me,opp=o,p={str(a):float(b_) for a,b_ in p.items()})); print(f'{w:8s}{t} 强度 {me:.2f} 对手 {np.round(o,2).tolist()} P(夺冠|真实赛程)={p[0]:.3f}  换成替补: δ=.2 {p[.2]:.3f} δ=.4 {p[.4]:.3f} δ=.6 {p[.6]:.3f}  归因比例 {1-p[.2]/p[0]:.2f}/{1-p[.4]/p[0]:.2f}/{1-p[.6]/p[0]:.2f}')
A={w:{str(d):float(sum(1-x['p'][str(d)]/x['p']['0'] for x in O if x['who']==w)) for d in (.1,.2,.3,.4,.5,.6,.7)} for w in ('Ronaldo','Messi')}; print('归因冠军数',{a:{d:round(v,2) for d,v in b_.items()} for a,b_ in A.items()})
st={cl:{int(s):round(float(k*v+off['ES1']),3) for (l,s,c_),v in S.items() if c_==cl and l=='ES1'} for cl in ('Real Madrid','Barcelona')}; print(st)
gd=c[c.club.isin(['Real Madrid','Barcelona'])].groupby(['club','season']).gd.mean().round(2).unstack(0); print(gd.T.to_string())
json.dump(dict(rows=O,attr=A,strength=st,gd={a:{int(i):float(x) for i,x in gd[a].items()} for a in gd}),open('output/cl.json','w'),ensure_ascii=False)
