"""StatsBomb 公开事件数据 -> 紧凑动作表（不落地原始 JSON）"""
import json,urllib.request,sys,gzip,pandas as pd,numpy as np
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
B='https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/'
KEEP={'Pass','Carry','Shot','Dribble','Interception','Clearance','Block','Ball Recovery','Duel','Foul Won','Foul Committed','Miscontrol','Dispossessed','Goal Keeper','Own Goal Against','Dribbled Past'}
def one(a):
    mid,comp,ss=a
    for k in range(4):
        try:
            r=urllib.request.Request(f'{B}{mid}.json',headers={'Accept-Encoding':'gzip'}); q=urllib.request.urlopen(r,timeout=40); d=q.read(); d=gzip.decompress(d) if q.headers.get('Content-Encoding')=='gzip' else d; E=json.loads(d); break
        except Exception as x: E=None
    if E is None: return None
    out=[];lu={};end=max(e['minute']+e['second']/60 for e in E if e['period']<5)
    for e in E:
        t=e['type']['name'];p=e.get('player',{}); mi=e['minute']+e['second']/60
        if t=='Starting XI':
            for z in e['tactics']['lineup']: lu[z['player']['id']]=[z['player']['name'],e['team']['name'],0.,end,z['position']['name']]
        elif t=='Substitution':
            if p.get('id') in lu: lu[p['id']][3]=mi
            r=e['substitution']['replacement']; lu[r['id']]=[r['name'],e['team']['name'],mi,end,'Sub']
        elif t in('Foul Committed','Bad Behaviour'):
            c=(e.get('foul_committed') or e.get('bad_behaviour') or {}).get('card',{}).get('name','')
            if c in('Red Card','Second Yellow') and p.get('id') in lu: lu[p['id']][3]=mi
        if t in KEEP and e['period']<5 and 'location' in e:
            x,y=e['location'][:2]; ex,ey,ok,xg,go,sp=x,y,1,np.nan,0,0
            if t=='Pass': q=e['pass']; ex,ey=q['end_location'][:2]; ok=int('outcome' not in q); sp=int(q.get('type',{}).get('name','') in('Corner','Free Kick','Throw-in','Goal Kick','Kick Off'))
            elif t=='Carry': ex,ey=e['carry']['end_location'][:2]
            elif t=='Shot': q=e['shot']; ex,ey=q['end_location'][:2]; xg=q.get('statsbomb_xg',np.nan); go=int(q['outcome']['name']=='Goal'); sp={'Penalty':2,'Free Kick':1}.get(q['type']['name'],0)
            elif t=='Dribble': ok=int(e['dribble']['outcome']['name']=='Complete')
            elif t=='Duel': ok=int(e['duel'].get('outcome',{}).get('name','Won') not in('Lost In Play','Lost Out','Lost'))
            elif t=='Interception': ok=int(e['interception']['outcome']['name'] not in('Lost In Play','Lost Out','Lost'))
            elif t=='Ball Recovery': ok=int(not e.get('ball_recovery',{}).get('recovery_failure',False))
            elif t in('Miscontrol','Dispossessed','Foul Committed','Dribbled Past'): ok=0
            out.append((mid,e['period'],mi,e['possession'],e['team']['name'],p.get('id',-1),t,x,y,ex,ey,ok,xg,go,sp))
    L=[(mid,comp,ss,i,*v) for i,v in lu.items()]; return out,L
if __name__=='__main__':
    R=json.load(open('data/raw/sb/sb_matches.json')); want=sys.argv[1]; J=[]
    for x,m in R:
        c,s=x['competition_name'],x['season_name']
        grp='hist' if c in('FIFA World Cup','UEFA Euro','Copa America','Champions League','FIFA U20 World Cup','Serie A','Copa del Rey') and not(c=='Serie A' and s=='2015/2016') else 'liga15' if c=='La Liga' and s=='2015/2016' else 'liga' if c in('La Liga','Ligue 1') and s!='2015/2016' else None
        if grp==want: J+=[(g['match_id'],c,s) for g in m]
    A=[];L=[];bad=0
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(one,J,chunksize=2):
            if r is None: bad+=1; continue
            A+=r[0];L+=r[1]
    a=pd.DataFrame(A,columns='mid period t poss team pid type x y ex ey ok xg goal sp'.split()); a['type']=a.type.astype('category'); a['team']=a.team.astype('category'); a.to_pickle(f'data/sb_{want}.pkl'); l=pd.DataFrame(L,columns='mid comp season pid name team on off pos'.split()); l.to_pickle(f'data/sb_{want}_lu.pkl'); print(want,'场',len(J),'失败',bad,'动作',len(a),'出场',len(l))
