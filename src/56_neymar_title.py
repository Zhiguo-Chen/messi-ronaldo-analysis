"""夺冠贡献：杠杆(20/21) + 逐场(22) + 年龄形状(23)，只为内马尔补算；梅西沿用原结果"""
import importlib,sys,re,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); from concurrent.futures import ProcessPoolExecutor; sys.path.insert(0,'src'); L=importlib.import_module('20_league_leverage')
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex: R=[y for x in ex.map(L.season,[('FR1',s,'Paris SG') for s in range(2017,2021)]) for y in x]
    r=pd.DataFrame(R,columns='league season club date opp side lf la gf ga vw vd vl'.split()); r['lev']=r.vw-r.vl; lg0=pd.concat([pd.read_pickle('data/lev_league.pkl'),r],ignore_index=True); lg0.to_pickle('data/ny_lev_league.pkl')
    s=open('src/21_cup_leverage.py').read(); a,b=s.split("for s in range(2004,2021): club('messi'")[0],'# ---------------- 国家队大赛'+s.split('# ---------------- 国家队大赛')[1].split("for y in(2006,2010")[0]; n={}; exec(a+b,n)
    for y in range(2013,2017): n['club']('neymar','Barcelona',y,0,0)
    for y in range(2017,2023): n['club']('neymar','Paris SG',y,0,0)
    for y in(2014,2018,2022,2026): n['nat']('neymar','Brazil','FIFA World Cup',y)
    for y in(2011,2015,2021): n['nat']('neymar','Brazil','Copa América',y)
    cu=pd.DataFrame(n['out'],columns='who date comp stage opp sup lf la V gf ga'.split()); cu.to_pickle('data/ny_lev_cup.pkl'); print(cu.groupby(['comp','stage']).size().to_dict())
    c=pd.read_csv('data/career_neymar.csv',parse_dates=['date']); k=pd.read_csv('data/ny_caps.csv',parse_dates=['date']); k=k[k.comp.isin(['World Cup','Copa America'])]; k=pd.DataFrame(dict(date=k.date,comp=k.comp,ha='N',home='Brazil',away='x',goals=k.goals,assists=0,mins=90,start=True,pens=0,pens_missed=0)); pd.concat([c,k]).assign(date=lambda d:d.date.dt.strftime('%Y-%m-%d')).to_csv('data/career_neymarall.csv',index=False)
    g=pd.read_csv('data/raw/intl/goalscorers.csv',parse_dates=['date']); g=g[(g.scorer=='Neymar')&(g.own_goal!=True)]; q=k[k.goals>0].date; o=[(('goal'),x,int(t),bool(p)) for x in q for d_,t,p in zip(g.date,g.minute,g.penalty) if abs((d_-x).days)<=1]; print('大赛进球 对上',len(o),'/',int(k.goals.sum())); pd.concat([pd.read_csv('data/ga_neymar.csv',parse_dates=['date']),pd.DataFrame(o,columns=['kind','date','min','pen'])]).assign(date=lambda d:d.date.dt.strftime('%Y-%m-%d')).to_csv('data/ga_neymarall.csv',index=False)
    t=open('src/22_cwpa.py').read()
    for u,v in(("LV=('messi','ronaldo'); bd=dict(messi=pd.Timestamp('1987-06-24'),ronaldo=pd.Timestamp('1985-02-05'))","LV=('neymarall',); bd=dict(neymarall=pd.Timestamp('1992-02-05'))"),("'data/lev_league.pkl'","'data/ny_lev_league.pkl'"),("cu=pd.read_pickle('data/lev_cup.pkl')","cu=pd.read_pickle('data/ny_lev_cup.pkl'); cu['who']='neymarall'"),("GT=dict(messi='Argentina',ronaldo='Portugal')","GT=dict(neymarall='Brazil')"),("r.to_pickle('data/cwpa.pkl')","r.to_pickle('data/ny_cwpa.pkl')")): assert u in t,u; t=t.replace(u,v)
    exec(t,{'__name__':'x'})
