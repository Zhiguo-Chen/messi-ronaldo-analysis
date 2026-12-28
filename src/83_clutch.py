"""关键战补充检查。decisive：输了就出局的比赛（单场淘汰、次回合、决赛）；absent：他缺阵的欧冠淘汰赛；repeat：其他球员“淘汰赛更强”能否重复"""
import sys,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); k=sys.argv[1]; rng=np.random.default_rng(83)
if k=='decisive':
    r=pd.read_pickle('data/ko_match.pkl'); e=pd.read_pickle('data/ko_ev.pkl'); g=e.groupby(['who','date']).g.sum(); r['g']=[g.get((a,b),0.) for a,b in zip(r.who,r.date)]; r['np']=r.goals-r.pens; r['m']=r.mins/90
    q=r[(r.stage!='')&~r.stage.isin(['小组赛','三四名'])].sort_values('date').copy(); q['yr']=(q.date-pd.Timedelta('200D')).dt.year; cl=q.comp=='欧冠'; q['leg']=q.groupby(['who','comp','yr','stage','opp']).cumcount(); n=q.groupby(['who','comp','yr','stage','opp']).leg.transform('max'); one=cl&(q.stage!='决赛')&(n==0); print('只踢了一回合的欧冠对阵（按日期人工判断）\n',q[one][['who','date','stage','opp','gf','ga']].to_string(index=False))
    q['dec']=~cl|(q.stage=='决赛')|(q.leg==1)|(one&q.date.dt.month.isin([3,4,5,8])&(q.date.dt.day>=0)); q.loc[one&q.date.isin(pd.to_datetime(['2008-04-01','2014-04-02','2013-04-23'])),'dec']=False   # 这三场是首回合，次回合他没踢
    q.to_pickle('data/ko_dec.pkl')
    for n_,f in(('全部决定性',q[q.dec]),('其中欧冠',q[q.dec&cl]),('其中国家队',q[q.dec&~cl]),('首回合',q[~q.dec])):
        print('\n',n_)
        for w in('messi','ronaldo'):
            v=f[f.who==w]; u=r[(r.who==w)]; print(f'  {w} 场{len(v)} 分钟{int(v.mins.sum())} 进球{v.goals.sum()} 点{v.pens.sum()} 助攻{v.ast.sum()} 每90进+助 {(v.goals+v.ast).sum()/v.m.sum():.2f} 占本队预期 {(v.goals+v.ast).sum()/(v.lf*v.m).sum():.2f}（全部比赛 {(u.goals+u.ast).sum()/(u.lf*u.m).sum():.2f}） 推高夺冠 {v.g.sum():.2f} 每场 {v.g.mean()*100:.1f} 点 有贡献场次 {((v.goals+v.ast)>0).mean():.2f}')
        a=[f[f.who==w].g.values for w in('messi','ronaldo')]; b=[x[rng.integers(0,len(x),(8000,len(x)))] for x in a]; print('  总量梅西更多的把握',round((b[0].sum(1)>b[1].sum(1)).mean(),2),'每场更多',round((b[0].mean(1)>b[1].mean(1)).mean(),2))
elif k=='absent':
    g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','competition_id','season','round','date','home_club_id','away_club_id','home_club_goals','away_club_goals','home_club_name','away_club_name']); g=g[(g.competition_id=='CL')&~g['round'].str.contains('Group|Qual|Play|league|Intermediate',case=False)]
    a=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id']); 
    for w,i,cl in(('messi',28003,[(131,2012,2020),(583,2021,2022)]),('ronaldo',8198,[(418,2012,2017),(506,2018,2020),(985,2021,2021)])):
        P=set(a[a.player_id==i].game_id)
        for c,s0,s1 in cl:
            q=g[g.season.between(s0,s1)&((g.home_club_id==c)|(g.away_club_id==c))]; q=q.assign(on=q.game_id.isin(P)); print(w,c,'淘汰赛',len(q),'出场',int(q.on.sum())); print(q[~q.on][['date','round','home_club_name','away_club_name','home_club_goals','away_club_goals']].to_string(index=False)) if (~q.on).any() else None
else:
    g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','competition_id','season','round']); LG=['ES1','GB1','IT1','L1','FR1']; g['kind']=np.select([g.competition_id.isin(LG),g.competition_id.isin(['CL','EL'])&g['round'].str.contains(r'last 16|Quarter|Semi|^Final|Round of 16|Last 16',na=False)],['L','K'],''); g=g[g.kind!='']; print(g[g.kind=='K']['round'].value_counts().to_dict())
    a=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','player_club_id','goals','assists','minutes_played']); P=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','position']).set_index('player_id').position; a=a[a.player_id.map(P).isin(['Attack','Midfield'])&~a.player_id.isin([28003,8198,68290])].merge(g,on='game_id'); a['y']=a.goals+a.assists
    c=pd.read_pickle('data/club_matches.pkl').dropna(subset=['cid']).groupby(['cid','season']).y_ms.mean(); t=a.groupby(['player_id','season','kind']).agg(y=('y','sum'),m=('minutes_played','sum'),cl=('player_club_id','first')).unstack('kind'); t=t[(t.m.L>=900)&(t.m.K>=60)]; d=pd.DataFrame(dict(O=t.y.K,E0=(t.y.L+2)/(t.m.L+900)*t.m.K,cl=t.cl.L)).reset_index(); d['st']=[c.get((x,s),np.nan) for x,s in zip(d.cl,d.season)]; d=d.dropna()
    d['b']=pd.qcut(d.st,8,labels=False); d['E']=d.E0*d.groupby('b').O.transform('sum')/d.groupby('b').E0.transform('sum'); d['h']=d.season%2; print('球员赛季',len(d),'淘汰赛产出/平时',round(d.O.sum()/d.E0.sum(),3))
    h=d.groupby(['player_id','h'])[['O','E']].sum().unstack('h').dropna(); 
    for mn in(1,2,3):
        z=h[(h.E[0]>=mn)&(h.E[1]>=mn)]; x,y=[(z.O[i]/z.E[i]).values for i in(0,1)]; bs=[np.corrcoef(x[j],y[j])[0,1] for j in rng.integers(0,len(x),(3000,len(x)))]; cv=np.mean((x-1)*(y-1)); sd=np.sqrt(np.mean(1/z.E.values)); print(f'期望≥{mn} 球员{len(z)} 单双季相关 {np.corrcoef(x,y)[0,1]:.3f} 区间 {np.percentile(bs,[2.5,97.5]).round(2)} 真实差异的方差估计 {cv:.3f} 对应标准差 {np.sqrt(max(cv,0)):.2f} 纯运气标准差约 {sd:.2f}')
