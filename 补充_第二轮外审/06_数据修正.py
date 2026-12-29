"""两处数据修正的影响：(1) 梅西 2018/19 西甲缺的 5 场；(2) 2020 年 7 月的延期联赛归回 2019/20。outside review: research"""
import glob,json,os,numpy as np,pandas as pd,pyreadr; H=os.path.dirname(os.path.abspath(__file__)); R={}
Z=pd.read_pickle('data/br_Z.pkl'); q=Z[Z.npxg.notna()]; FAC=q.groupby('season').apply(lambda z:z.npg.sum()/z.npxg.sum(),include_groups=False)
def fin(g,x,m): return ((g+120)/(x+120)-1)*x/m*90
d=pyreadr.read_r('data/raw/ust/la_liga.rds')[None]; have=set(pd.read_pickle('data/shots.pkl').match_id); z=d[(d.season.astype(int)==2018)&~d.match_id.isin(have)]; R['缺首发名单的西甲场次']=int(z.match_id.nunique()); z=z[(z.player_id.astype(int)==2097)&(z.situation!='Penalty')]; c=pd.read_csv('data/career_messi.csv'); dt=set(z.date.astype(str).str[:10]); mn=c[c.date.isin(dt)&(c.comp=='La Liga')].mins.sum(); V={}
for w,p in(('梅西',28003),('C罗',8198)):
    a=q[(q.tm==p)&q.season.between(2014,2022)]; g,x,m=a.npg.sum(),(a.npxg*a.season.map(FAC)).sum(),a.umin.sum(); V[w]=[fin(g,x,m)]; k=(z.result=='Goal').sum() if p==28003 else 0; xx=z.xG.astype(float).sum()*FAC[2018] if p==28003 else 0; V[w].append(fin(g+k,x+xx,m+(mn if p==28003 else 0)))
R['补回']=dict(场=len(dt),分钟=int(mn),球=int((z.result=='Goal').sum()),xg=float(z.xG.astype(float).sum())); R['把握机会']=V; R['差']=[V['梅西'][i]-V['C罗'][i] for i in(0,1)]
# 账本：按进球当天算的分不变，只有“整季重抽”的分组会变
L=pd.read_pickle('data/audit/ledger2.pkl')['x'].copy(); r=pd.read_pickle('data/audit/match_fix.pkl'); L['v']=np.where(L.kind=='goal',L.g*(1-.25*L.pa),L.g*.25); L=L[L.cg.isin(['联赛','欧冠','世界杯','洲际'])]; dd=pd.to_datetime(L.date); mv=(L.cg=='联赛')&(dd>='2020-07-01')&(dd<'2020-08-03')&(L.season.astype(int)==2020); L['s2']=np.where(mv,2019,L.season.astype(int)); R['改归属的进球助攻']=mv.groupby(L.who).sum().to_dict(); R['改归属的分']=L[mv].groupby('who').v.sum().to_dict()
for nm,k in(('原',L.season.astype(int)),('改后',L.s2)):
    rng=np.random.default_rng(1); t={}
    for w in('messi','ronaldo'): S=sorted(r[r.who==w].season.astype(int).unique()); a=L[L.who==w].groupby(k[L.who==w]).v.sum().reindex(S).fillna(0).values; t[w]=(a.sum(),a[rng.integers(0,len(a),(40000,len(a)))].sum(1))
    R['账本'+nm]=[float(t['messi'][0]),float(t['ronaldo'][0]),float((t['messi'][1]>t['ronaldo'][1]).mean())]
print(json.dumps(R,ensure_ascii=False,indent=0,default=float)); json.dump(R,open(f'{H}/结果/06_数据修正.json','w'),ensure_ascii=False,indent=1,default=float)
