"""甲段：球队射门 -> 机会差（用 2014–2019 的 xG 定折算系数）；接到 ESD 比赛；首发矩阵"""
import sys,glob,re,csv,os,sqlite3,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
src=open('src/02_build_matches.py').read(); exec(src[src.index('def rdcsv'):src.index('out=[]')]); L={'SP1':'ES1','E0':'GB1','I1':'IT1','F1':'FR1','D1':'L1'}; O=[]
for f in sorted(glob.glob('data/raw/fd/*.csv')):
    lg,ss=re.search(r'(\w+)_(\d{4})\.csv',f).groups(); s=2000+int(ss[:2])
    if lg not in L or not 2008<=s<=2019: continue
    d=rdcsv(f).dropna(subset=['HomeTeam','AwayTeam','FTHG']); O.append(pd.DataFrame(dict(league=L[lg],season=s,date=pd.to_datetime(d.Date,dayfirst=True,format='mixed'),home=d.HomeTeam.str.strip(),away=d.AwayTeam.str.strip(),fg=d.FTHG.astype(int),fa=d.FTAG.astype(int),**{c:pd.to_numeric(d[c],errors='coerce') for c in('HS','AS','HST','AST')})))
F=pd.concat(O,ignore_index=True); m=pd.read_pickle('data/matches.pkl'); F=F.merge(m[['league','season','home','away','hid','aid','game_id']],on=['league','season','home','away'],how='left')
C=pd.read_pickle('data/br_C.pkl'); q=F[F.season>=2014].merge(C[['game_id','cid','xgd']],left_on=['game_id','hid'],right_on=['game_id','cid']).dropna(subset=['HS','xgd']); A=np.c_[q.HST-q.AST,(q.HS-q.HST)-(q.AS-q.AST),np.ones(len(q))]; b=np.linalg.lstsq(A,q.xgd.values,rcond=None)[0]; print('折算：射正',round(b[0],3),'其他射门',round(b[1],3),'场',len(q),'相关',round(np.corrcoef(A@b,q.xgd)[0,1],3),{int(s):round(np.corrcoef((A@b)[(q.season==s).values],q.xgd[q.season==s])[0,1],3) for s in q.season.unique()})
F['y']=b[0]*(F.HST-F.AST)+b[1]*((F.HS-F.HST)-(F.AS-F.AST))
M=pd.read_pickle('data/era_m.pkl'); M['d']=pd.to_datetime(M.date); mp={}
for (l,s),g in M.groupby(['lg','s']):
    f=F[(F.league==l)&(F.season==s)]; j=g.merge(f,left_on=['hg','ag'],right_on=['fg','fa']); j=j[(j.d-j.date_y).abs()<=pd.Timedelta('1D')]
    for t,o in(('h','home'),('a','away')):
        k=j.groupby([t,o]).size().reset_index(name='n').sort_values('n',ascending=False)
        for r in k.itertuples(): mp.setdefault((l,getattr(r,t)),{}).setdefault(getattr(r,o),0); mp[(l,getattr(r,t))][getattr(r,o)]+=r.n
best={k:max(v,key=v.get) for k,v in mp.items()}; M['home']=[best.get((l,h)) for l,h in zip(M.lg,M.h)]; M['away']=[best.get((l,a)) for l,a in zip(M.lg,M.a)]
M=M.merge(F[['league','season','home','away','y','fg','fa','HS','AS']],left_on=['lg','s','home','away'],right_on=['league','season','home','away'],how='left',suffixes=('','_f')); print('接上射门',round(M.y.notna().mean(),3),'比分一致',round(((M.hg==M.fg)&(M.ag==M.fa))[M.y.notna()].mean(),4)); M.loc[(M.hg!=M.fg)|(M.ag!=M.fa),'y']=np.nan
c=sqlite3.connect(f"file:{os.environ['ESD']}?mode=ro",uri=True); cs=[f'{h}_player_{k}{i}' for h in('home','away') for i in range(1,12) for k in('','X','Y')]; W=pd.read_sql(f"select id,{','.join(cs)} from Match",c); W=W[W.id.isin(M.id)]; P=pd.concat([W[['id',f'{h}_player_{i}',f'{h}_player_X{i}',f'{h}_player_Y{i}']].set_axis(['id','pid','x','yy'],axis=1) for h in('home','away') for i in range(1,12)]).dropna(); P=P.groupby('pid').agg(x=('x',lambda v:abs(v-5).mean()),yy=('yy','median')); pl=pd.read_pickle('data/era_players.pkl').set_index('pid'); T=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','position','sub_position']).set_index('player_id')
SP={'Goalkeeper':'GK','Centre-Back':'CB','Left-Back':'FB','Right-Back':'FB','Defensive Midfield':'CM','Central Midfield':'CM','Attacking Midfield':'AM','Left Winger':'AM','Right Winger':'AM','Left Midfield':'AM','Right Midfield':'AM','Second Striker':'CF','Centre-Forward':'CF'}
pl['g']=pl.tm.map(T.sub_position).map(SP); pl=pl.join(P); yg=np.select([pl.yy<=1,(pl.yy<=4)&(pl.x>=2.2),pl.yy<=4,pl.yy<=7,pl.yy<=8.5],['GK','FB','CB','CM','AM'],'CF'); ok=pl.g.notna()&pl.yy.notna(); print('位置：坐标推断与 TM 一致',round((yg==pl.g)[ok].mean(),2),'缺 TM',int((pl.g.isna()&pl.yy.notna()).sum())); pl['g']=pl.g.fillna(pd.Series(yg,index=pl.index)); pl.to_pickle('data/era_pl.pkl'); M.to_pickle('data/era_M.pkl'); print(M.groupby('s').y.agg(['size','count','std']).round(2).T.to_string())
