"""把每场比赛按换人/红牌切成时段；记录场上22人、净胜球、比分状态、红牌差；另挂 Understat xG"""
import pandas as pd,numpy as np,pyreadr,warnings,glob; warnings.filterwarnings('ignore')
from scipy import sparse
EX={'FIWC','EURO','COPA','AFCN','AFAC','NLSC'}
g=pd.read_csv('data/raw/tm/games.csv.gz',parse_dates=['date'],usecols=['game_id','competition_id','season','date','home_club_id','away_club_id','home_club_goals','away_club_goals','round'])
g=g[(g.season>=2013)&~g.competition_id.isin(EX)].dropna(subset=['home_club_goals','away_club_goals'])
l=pd.read_pickle('data/lineups.pkl'); l=l[l.type=='starting_lineup'].drop_duplicates(['game_id','player_id'])
l=l.merge(g[['game_id','home_club_id','away_club_id']],on='game_id'); l['side']=np.select([l.club_id==l.home_club_id,l.club_id==l.away_club_id],[1,-1],0)
n=l.groupby(['game_id','side']).size().unstack(fill_value=0); good=n.index[(n.get(1,0)==11)&(n.get(-1,0)==11)]
g=g[g.game_id.isin(good)].set_index('game_id'); S={k:dict(zip(q.player_id,q.side)) for k,q in l[l.game_id.isin(good)].groupby('game_id')}
e=pd.read_pickle('data/events.pkl'); e=e[e.game_id.isin(good)&e.type.isin(['Goals','Substitutions','Cards'])]
e=e[(e.type!='Cards')|e.description.str.contains('Red card|Second yellow',na=False)]
bad=set(e[(e.minute<0)].game_id); e['k']=e.type.map({'Goals':0,'Cards':1,'Substitutions':2}); e=e.sort_values(['game_id','minute','k'])
E={k:list(zip(q.minute,q.k,q.club_id,q.player_id,q.player_in_id)) for k,q in e.groupby('game_id')}
# xG 射门
sh=[]
for f in glob.glob('data/raw/ust/*.rds'):
    d=pyreadr.read_r(f)[None]; d['h_a']=d.h_a.fillna(d.home_away); assert d.h_a.isin(['h','a']).all()   # 2022/23 起字段改名为 home_away
    d=d[['league','match_id','season','date','home_team','away_team','home_goals','away_goals','h_a','minute','xG','result','situation','player','player_assisted']]; sh.append(d)
sh=pd.concat(sh); sh['date']=pd.to_datetime(sh.date).dt.normalize(); sh['season']=sh.season.astype(int); sh['xG']=sh.xG.astype(float)
LM={x:y for x,y in zip(sorted(sh.league.unique()),sorted(sh.league.unique()))}; print(LM.keys())
C={'EPL':'GB1','La_liga':'ES1','La liga':'ES1','Bundesliga':'L1','Serie_A':'IT1','Serie A':'IT1','Ligue_1':'FR1','Ligue 1':'FR1'}
sh['lg']=sh.league.map(C); assert sh.lg.notna().all()
mm=sh.drop_duplicates('match_id')[['lg','match_id','season','date','home_team','away_team','home_goals','away_goals']]
gg=g.reset_index(); x=mm.merge(gg,left_on=['lg','season','date','home_goals','away_goals'],right_on=['competition_id','season','date','home_club_goals','away_club_goals'])
mp=pd.concat([x[['home_team','home_club_id']].set_axis(['n','i'],axis=1),x[['away_team','away_club_id']].set_axis(['n','i'],axis=1)]).value_counts().reset_index().drop_duplicates('n').set_index('n').i
mm['h']=mm.home_team.map(mp); mm['a']=mm.away_team.map(mp); y=mm.merge(gg,left_on=['lg','season','h','a'],right_on=['competition_id','season','home_club_id','away_club_id']); y=y[(y.home_goals==y.home_club_goals)&(y.away_goals==y.away_club_goals)]
print('understat matches',len(mm),'linked',len(y)); y[['match_id','game_id']].to_pickle('data/us_link.pkl'); sh=sh.merge(y[['match_id','game_id']],on='match_id'); sh.to_pickle('data/shots.pkl')
z=sh[(sh.result!='OwnGoal')]; X={k:list(zip(q.minute.astype(float),np.where(q.h_a=='h',1,-1),q.xG,(q.situation=='Penalty'))) for k,q in z.groupby('game_id')}
rows=[];ri=[];ci=[];vi=[];pid={};drop=0
for gid,G in g.iterrows():
    if gid in bad: drop+=1; continue
    ev=E.get(gid,[]); H,A=G.home_club_id,G.away_club_id
    hs=sum(1 for v in ev if v[1]==0 and v[2]==H); as_=sum(1 for v in ev if v[1]==0 and v[2]==A)
    if hs!=G.home_club_goals or as_!=G.away_club_goals: drop+=1; continue
    end=120 if any(v[0]>90 for v in ev) else 90; on=dict(S[gid]); red=0; sc=0; t=0; gdsum=0; segs=[]
    for mi,k,c,p,pi in ev:
        sd=1 if c==H else -1
        if k==0: gdsum+=sd; continue
        cut=45 if (k==2 and mi==46) else min(mi,end)
        if cut>t: segs.append([t,cut,dict(on),gdsum,red,sc]); sc+=gdsum; gdsum=0; t=cut
        if k==1: on.pop(p,None); red+=sd   # red: 主队红牌 +1，客队 -1
        else:
            on.pop(p,None)
            if pi==pi: on[int(pi)]=sd
    if end>t: segs.append([t,end,dict(on),gdsum,red,sc])
    elif segs: segs[-1][3]+=gdsum
    xs=X.get(gid)
    for a,b,o,gd,rd,s0 in segs:
        r=len(rows)
        if xs is not None:
            last=b>=end; q=[v for v in xs if (a<v[0]<=b or (a==0 and v[0]<=0) or (last and v[0]>b))]; xg=sum(v[1]*v[2] for v in q); npx=sum(v[1]*v[2] for v in q if not v[3])
        else: xg=npx=np.nan
        rows.append((gid,G.season,G.competition_id,a,b-a,gd,xg,npx,rd,s0))
        for p,sd in o.items(): ri.append(r); ci.append(pid.setdefault(p,len(pid))); vi.append(sd)
R=pd.DataFrame(rows,columns=['game_id','season','comp','t0','mins','gd','xgd','npxgd','red','lead']); M=sparse.csr_matrix((vi,(ri,ci)),shape=(len(R),len(pid)),dtype=np.float32)
sparse.save_npz('data/seg_X.npz',M); R.to_pickle('data/seg.pkl'); pd.Series(pid).to_pickle('data/seg_pid.pkl')
print('games used',R.game_id.nunique(),'dropped',drop,'segments',len(R),'players',len(pid),'xG segs',R.xgd.notna().sum(),'avg on pitch',abs(M).sum()/len(R))
