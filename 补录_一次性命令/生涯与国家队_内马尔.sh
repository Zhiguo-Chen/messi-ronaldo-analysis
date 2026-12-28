# 当时直接在终端里运行的原命令（仅抹去本机路径），只作记录
cd .; S=<tmp>
cat > src/53_neymar_prep.py <<'E'
"""内马尔：整理成与 career_messi / ga_messi / wowy_messi 相同的格式（来源 Transfermarkt 数据集）。梅西同法再做一份，用来核对来源差异"""
import pandas as pd,numpy as np
CM={'ES1':'La Liga','FR1':'Ligue 1','CL':'Champs League'}; NM={131:'Barcelona',583:'Paris Saint-Germain'}; US={'ES1':'Barcelona','FR1':'Paris SG'}
g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','competition_id','season','round','date','home_club_id','away_club_id','home_club_goals','away_club_goals','home_club_name','away_club_name'],parse_dates=['date']); g=g[g.competition_id.isin(CM)]
a=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','player_club_id','goals','assists','minutes_played']); a=a[a.player_id.isin([68290,28003])&a.player_club_id.isin(NM)].merge(g,on='game_id'); ev=pd.read_pickle('data/events.pkl'); ev=ev[ev.type=='Goals']; l=pd.read_pickle('data/lineups.pkl'); st=l[l.type=='starting_lineup']; cm=pd.read_pickle('data/club_matches.pkl')
sh=pd.read_pickle('data/c_s.pkl'); pk=sh[sh.pen]
for w,p,nm in(('neymar',68290,'neymar'),('messitm',28003,'lionel messi')):
    q=a[a.player_id==p].drop_duplicates('game_id').sort_values('date').copy(); q=q[q.season<=2022]; e=ev[(ev.player_id==p)&ev.game_id.isin(q.game_id)&~ev.description.astype(str).str.contains('Own-goal|Own goal')]; q['pens']=q.game_id.map(e[e.description.astype(str).str.contains('Penalty')].groupby('game_id').size()).fillna(0).astype(int); miss=pk[(pk.nm==nm)&(pk.goal==0)].groupby('game_id').size(); q['pens_missed']=q.game_id.map(miss).fillna(0).astype(int); S=set(st[st.player_id==p].game_id); h=q.home_club_id==q.player_club_id
    c=pd.DataFrame(dict(date=q.date,opp=np.where(h,q.away_club_name,q.home_club_name),comp=q.competition_id.map(CM),rest=np.where(q['round'].astype(str).str.contains('Group'),'Group','KO'),ha=np.where(h,'H','A'),home=np.where(h,q.player_club_id.map(NM),q.home_club_name),away=np.where(h,q.away_club_name,q.player_club_id.map(NM)),hg=q.home_club_goals,ag=q.away_club_goals,goals=q.goals,assists=q.assists,mins=q.minutes_played,start=q.game_id.isin(S),pens=q.pens,pens_missed=q.pens_missed)); c.to_csv(f'data/career_{w}.csv',index=False)
    r=ev[ev.game_id.isin(q.game_id)&((ev.player_id==p)|(ev.player_assist_id==p))]; r=r[~r.description.astype(str).str.contains('Own-goal|Own goal')]; dt=q.set_index('game_id').date; pd.DataFrame(dict(kind=np.where(r.player_id==p,'goal','ast'),date=r.game_id.map(dt),min=r.minute,pen=(r.player_id==p)&r.description.astype(str).str.contains('Penalty'))).to_csv(f'data/ga_{w}.csv',index=False)
    P=[]; lq=q[q.competition_id!='CL']; L=l[(l.player_id==p)]
    for cl,qq in lq.groupby('competition_id'):
        d=cm[(cm.club==US[cl])&(cm.league==cl)&cm.date.between(qq.date.min(),qq.date.max())].copy(); mm=dict(zip(qq.game_id,qq.minutes_played)); d['s']=d.game_id.isin(S).astype(int); d['mins']=d.game_id.map(mm).fillna(0); d['spell']=US[cl]; P.append(d)
    d=pd.concat(P); d.to_pickle(f'data/wowy_{w}.pkl'); print(w,'场',len(c),'首发',c.start.sum(),'进球',c.goals.sum(),'点球',c.pens.sum(),'助攻',c.assists.sum(),'| ga 表 进球/助攻',(pd.read_csv(f'data/ga_{w}.csv').kind.value_counts().to_dict()),'联赛 首发/未首发',d.s.sum(),(1-d.s).sum())
m=pd.read_csv('data/career_messi.csv',parse_dates=['date']); t=pd.read_csv('data/career_messitm.csv',parse_dates=['date']); m=m[m.comp.isin(CM.values())&m.date.between(t.date.min(),t.date.max())]
for n,x in(('messivsronaldo',m),('Transfermarkt',t)): print(n,x.groupby('comp')[['goals','assists','pens','mins']].sum().to_dict('index'))
E
python3 src/53_neymar_prep.py; python3 -c "
import re,html;t=html.unescape(re.sub('<[^>]+>','',open('$S/ny_neymar-intlg.html',encoding='cp1252',errors='replace').read()));print(t[:1500]);print('...');print(t[-1900:])"
