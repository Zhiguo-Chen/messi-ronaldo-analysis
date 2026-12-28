"""队友依赖：有/无关键队友首发时的个人产出（联赛+欧冠）；球队有/无各核心的净胜球"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(5); O={}
l=pd.read_pickle('data/lineups.pkl'); l=l[l.type=='starting_lineup']; g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','date','competition_id','season','home_club_id','away_club_id','home_club_goals','away_club_goals'])
nm=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','name']).set_index('player_id').name
def car(w):
    c=pd.read_csv(f'data/career_{w}.csv'); c['npga']=c.goals-c.pens+c.assists; c['npg']=c.goals-c.pens; c['season']=[int(d[:4])-(int(d[5:7])<7) for d in c.date]; return c[c.comp.isin(['La Liga','Premier League','Serie A','Ligue 1','Champs League'])]
def r90(d,B=3000):
    v,m=d.npga.values,d.mins.values; i=rng.integers(0,len(d),(B,len(d))); x=90*v[i].sum(1)/m[i].sum(1); return 90*v.sum()/m.sum(),x
def block(w,title,A,B):
    a,x=r90(A); b,y=r90(B); q=np.percentile(x-y,[2.5,97.5]); print(f'{w:8s}{title:34s} 有 {a:.2f} (n={len(A)}) 无 {b:.2f} (n={len(B)}) 差 {a-b:+.2f} [{q[0]:+.2f},{q[1]:+.2f}]'); O.setdefault(w,[]).append(dict(t=title,w=a,n1=len(A),wo=b,n0=len(B),d=a-b,ci=list(q)))
R,M=car('ronaldo'),car('messi'); rm=R[(R.season.between(2009,2017))]; ba=M[M.season.between(2008,2020)]
block('ronaldo','皇马: 莫德里奇到来后 vs 之前',rm[rm.season>=2012],rm[rm.season<2012]); block('ronaldo','皇马: 克罗斯到来后 vs 之前',rm[rm.season>=2014],rm[rm.season<2014])
block('messi','巴萨: 哈维在队 vs 离队后',ba[ba.season<=2014],ba[ba.season>2014]); block('messi','巴萨: 伊涅斯塔在队 vs 离队后',ba[ba.season<=2017],ba[ba.season>2017])
def wt(w,c,club,mates):
    q=l[(l.club_id==club)].merge(g[['game_id','date']],on='game_id',suffixes=('_l','')); by=q.groupby('date').player_id.apply(set)
    c=c[c.date.isin(by.index)&c.start]
    for p in mates:
        k=c.date.map(lambda d:p in by[d]); w0=[d for d in by.index if p in by[d]]; c2=c[c.date.between(min(w0),max(w0))]; k=k[c2.index]; block(w,f'同场首发: {nm[p]}',c2[k],c2[~k])
wt('ronaldo',R,418,[27992,31909,18922,25557]); wt('messi',M,131,[7600,65230 if 0 else 44352,68290,65230] if 0 else [7600,44352,68290])
# 皇马 / 巴萨 2013+ 各核心首发时的球队净胜球（联赛，控制对手），同一把尺子
a=pd.read_csv('output/wowy_all_players.csv').set_index('player_id')
json.dump(O,open('output/teammates.json','w'),ensure_ascii=False,default=float)
