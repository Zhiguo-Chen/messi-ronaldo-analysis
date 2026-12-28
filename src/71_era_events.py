"""European Soccer Database（2008/09–2015/16）：逐场事件 -> 逐人逐场计数；首发名单；球员对照到 TM"""
import sqlite3,re,sys,os,unicodedata,numpy as np,pandas as pd,xml.etree.ElementTree as ET
from multiprocessing import Pool
DB=os.environ.get('ESD','data/raw/esd/database.sqlite'); LG={'Spain LIGA BBVA':'ES1','England Premier League':'GB1','Italy Serie A':'IT1','Germany 1. Bundesliga':'L1','France Ligue 1':'FR1'}
def ev(x):
    if not isinstance(x,str) or len(x)<60: return []
    try: r=ET.fromstring(x)
    except ET.ParseError: return []
    return [({c.tag:(c.text or '') for c in v if c.tag!='stats'},[s.tag for s in (v.find('stats') if v.find('stats') is not None else [])]) for v in r.findall('value')]
def one(a):
    i,g,son,sof,fo,cr,cd=a; O=[]
    def add(p,k):
        if p and p.isdigit(): O.append((i,int(p),k))
    for d,s in ev(g):
        t=d.get('comment',d.get('goal_type',''))
        if t in('n','p') and d.get('del')!='1': add(d.get('player1'),'goals' if t=='n' else 'pens'); 
        if t=='n': add(d.get('player2'),'assists')
        if t in('npm','psm'): add(d.get('player1'),'penmiss')
    for d,s in ev(son): add(d.get('player1'),'blocked' if 'blocked' in s or 'block' in d.get('subtype','') else 'son'); (d.get('subtype')=='header') and add(d.get('player1'),'head')
    for d,s in ev(sof): add(d.get('player1'),'soff'); (d.get('subtype')=='header') and add(d.get('player1'),'head')
    for d,s in ev(fo): add(d.get('player1'),'fls'); add(d.get('player2'),'fld')
    for d,s in ev(cr): add(d.get('player1'),'corner' if 'corners' in s or d.get('subtype')=='corner' else 'crs')
    for d,s in ev(cd): add(d.get('player1'),'card')
    return O
if __name__=='__main__':
    c=sqlite3.connect(f'file:{DB}?mode=ro',uri=True); L=pd.read_sql('select id,name from League',c).set_index('id').name.map(LG).dropna(); q=','.join(map(str,L.index)); P=[f'{s}_player_{k}' for s in('home','away') for k in range(1,12)]
    M=pd.read_sql(f"select id,league_id,season,stage,date,home_team_api_id h,away_team_api_id a,home_team_goal hg,away_team_goal ag,goal,shoton,shotoff,foulcommit,[cross] cr,card,{','.join(P)} from Match where league_id in ({q})",c); M['lg']=M.league_id.map(L); M['s']=M.season.str[:4].astype(int); M['ev']=M.shoton.str.len().fillna(0)>60; M['gev']=(M.goal.str.len().fillna(0)>60)|((M.hg+M.ag)==0)
    with Pool(6) as p: R=p.map(one,list(zip(M.id,M.goal,M.shoton,M.shotoff,M.foulcommit,M.cr,M.card)),chunksize=200)
    E=pd.DataFrame([x for r in R for x in r],columns=['mid','pid','k']); E=E.groupby(['mid','pid','k']).size().unstack(fill_value=0).reset_index(); tm=pd.read_sql('select team_api_id t,team_long_name n from Team',c).set_index('t').n; M['hn'],M['an']=M.h.map(tm),M.a.map(tm)
    pl=pd.read_sql('select player_api_id pid,player_name nm,substr(birthday,1,10) dob from Player',c).drop_duplicates('pid'); T=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','name','date_of_birth','position','sub_position']); T['dob']=T.date_of_birth.astype(str).str[:10]
    nz=lambda s:re.sub('[^a-z ]','',unicodedata.normalize('NFKD',str(s).replace('ø','o').replace('ı','i').replace('ß','ss')).encode('ascii','ignore').decode().lower()); T['ws']=T.name.map(lambda s:set(nz(s).split())); by={k:g for k,g in T.groupby('dob')}
    def lk(r):
        g=by.get(r.dob); w=set(nz(r.nm).split())
        if g is None: return np.nan
        k=[(len(w&x),i) for x,i in zip(g.ws,g.player_id)]; k=[z for z in k if z[0]>0]; return max(k)[1] if k else np.nan
    pl['tm']=[lk(r) for r in pl.itertuples()]; pl.to_pickle('data/era_players.pkl')
    X=M.melt(id_vars=['id','lg','s','h','a'],value_vars=P,value_name='pid').dropna(subset=['pid']); X['pid']=X.pid.astype(int); X['home']=X.variable.str.startswith('home'); X['tm']=X.pid.map(pl.set_index('pid').tm); print('首发人次',len(X),'对上 TM',round(X.tm.notna().mean(),3))
    X.drop(columns='variable').to_pickle('data/era_xi.pkl'); M.drop(columns=P+['goal','shoton','shotoff','foulcommit','cr','card']).to_pickle('data/era_m.pkl'); E.to_pickle('data/era_ev.pkl'); print('事件',E.drop(columns=['mid','pid']).sum().to_dict())
