"""临场赔率给两人的定价，再扣掉“同一场其他首发也变弱了”的影响。其他 10 名首发的实力 = 季前身价（取对数）的平均，在同队同季内比较。
想法来自外部审查 v2，程序独立重写；口径沿用 src/144_closing_odds.py（整场没上，2012 年以后的联赛）。"""
import json,os,numpy as np,pandas as pd; from scipy.stats import norm
H=os.path.dirname(os.path.abspath(__file__)); src=open('src/144_closing_odds.py').read(); exec(src[:src.index('def eff(')])
v=pd.read_csv('data/raw/tm/player_valuations.csv.gz',usecols=['player_id','date','market_value_in_eur']); v['date']=pd.to_datetime(v.date); v=v.sort_values('date'); MV={t:v[(v.date<f'{t}-09-01')&(v.date>=f'{t-2}-07-01')].drop_duplicates('player_id',keep='last').set_index('player_id').market_value_in_eur for t in range(2012,2023)}
L=pd.read_pickle('data/lineups.pkl'); L=L[L.type=='starting_lineup']
def fit(z,cols):
    g=[z.season,z.club]; dm=lambda c:c-c.groupby(g).transform('mean'); X=np.column_stack([dm(z[c].astype(float)) for c in cols]); R=dm(z.yc).values; I=np.linalg.inv(X.T@X); b=I@X.T@R; e=R-X@b; V=I@(X.T*e**2)@X@I*len(z)/(len(z)-len(cols)-z.groupby(g).ngroups); return float(b[0]),float(V[0,0]**.5)
O={}
for w,p in(('messi',28003),('ronaldo',8198)):
    d=pd.read_pickle(f'data/wowy_{w}.pkl').merge(o,on=['league','season','date','home'],how='inner').dropna(subset=['clo']); d['yc']=np.where(d.h==1,1,-1)*d.clo+d.y_ms-d.ms; d=d[(d.s==1)|(d.mins==0)]
    q=[]
    for g,c,t in zip(d.game_id,d.cid,d.season):
        z=L[(L.game_id==g)&(L.club_id==c)&(L.player_id!=p)].player_id; m=np.log(MV[t].reindex(z).fillna(2e5).clip(lower=2e5)); q.append(m.mean() if len(z)>=10 else np.nan)
    d['q']=q; O[w]={'原口径':[int((d.s==0).sum()),*fit(d,['s','t'])]}; d=d.dropna(subset=['q']); O[w]['有名单的场次，不控制']=[int((d.s==0).sum()),*fit(d,['s','t'])]; O[w]['有名单的场次，控制其他首发']=[int((d.s==0).sum()),*fit(d,['s','t','q'])]
for k in O['messi']: a,b=O['messi'][k],O['ronaldo'][k]; x,s=a[1]-b[1],float(np.hypot(a[2],b[2])); O[k]=[x,s,float(norm.cdf(x/s))]; print(k,'梅西',np.round(a,3),'C罗',np.round(b,3),'差',np.round(O[k],3))
json.dump(O,open(f'{H}/结果/05_赔率_控制队友.json','w'),ensure_ascii=False,indent=1)
