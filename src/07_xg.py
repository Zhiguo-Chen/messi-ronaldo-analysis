"""射门级：终结能力(进球-xG)、机会创造(xA)，对全部五大联赛球员求百分位 (2014/15-2024/25)"""
import pandas as pd,numpy as np,json
s=pd.read_pickle('data/shots.pkl'); s=s[s.result!='OwnGoal']; s['goal']=(s.result=='Goal').astype(int); np_=s[s.situation!='Penalty']
g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','season']); ap=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','minutes_played','player_name']); ap=ap[ap.game_id.isin(s.game_id)]
mn=ap.groupby('player_name').minutes_played.sum()
sh=np_.groupby('player').agg(n=('xG','size'),xg=('xG','sum'),g=('goal','sum'),v=('xG',lambda x:(x*(1-x)).sum())); a=np_.dropna(subset=['player_assisted']).groupby('player_assisted').agg(kp=('xG','size'),xa=('xG','sum'),ast=('goal','sum'))
d=sh.join(a,how='left').join(mn.rename('mins')).fillna(0); d=d[d.mins>=5000]; d['np90']=90*d.xg/d.mins; d['xa90']=90*d.xa/d.mins; d['ov']=d.g-d.xg; d['z']=d.ov/np.sqrt(d.v); d['ovps']=d.ov/d.n; d['tot90']=d.np90+d.xa90; d['g90']=90*d.g/d.mins; d['a90']=90*d.ast/d.mins
f=d[d.n>=200].copy(); tau2=max(((f.ovps**2).mean()-(f.v/f.n**2).mean()),1e-7); f['eb']=f.ovps/(1+(f.v/f.n**2)/tau2); f['ratio']=f.g/f.xg
out={'n_players':len(d)}
for p in ['Lionel Messi','Cristiano Ronaldo']:
    r=d.loc[p]; e=f.loc[p]; out[p]={k:float(r[k]) for k in ['n','xg','g','kp','xa','ast','mins','np90','xa90','tot90','ov','z','g90','a90']}|{f'pct_{k}':float((d[k]<r[k]).mean()*100) for k in ['np90','xa90','tot90']}|dict(pct_fin=float((f.eb<e.eb).mean()*100),eb=float(e.eb),ratio=float(e.ratio),rank_ov=int((d.ov>r.ov).sum()+1)); print(p,{k:round(v,3) for k,v in out[p].items()})
print(d.nlargest(8,'ov')[['n','xg','g','ov','z']].round(2)); print(d.nlargest(8,'tot90')[['np90','xa90','tot90','mins']].round(3))
q=s[(s.league.isin(['La_liga','La liga']))&s.season.between(2014,2017)]
for p in ['Lionel Messi','Cristiano Ronaldo']:
    x=q[(q.player==p)]; n=x[x.situation!='Penalty']; y=q[(q.player_assisted==p)]; print('LaLiga14-17',p,'npxG',round(n.xG.sum(),1),'npG',n.goal.sum(),'xA',round(y.xG.sum(),1),'pens',(x.situation=='Penalty').sum(),x[x.situation=='Penalty'].goal.sum()); out['LL_'+p]=dict(npxg=float(n.xG.sum()),npg=int(n.goal.sum()),xa=float(y.xG.sum()))
fk=s[s.situation=='DirectFreekick'].groupby('player').agg(n=('xG','size'),g=('goal','sum'),x=('xG','sum')); print(fk.loc[['Lionel Messi','Cristiano Ronaldo']])
d.reset_index()[['player','np90','xa90','mins','ov']].to_csv('output/xg_players.csv',index=False); json.dump(out,open('output/xg.json','w'),ensure_ascii=False)
