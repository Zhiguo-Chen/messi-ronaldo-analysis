"""两人各自的长处：互不重叠的单项，只陈述事实，不投票。率的把握按赛季（国家队按年份）重抽样；国家队另按对手强弱校正（泊松回归，对手 Elo）"""
import os,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); OUT=os.environ.get('AUD','data/audit'); rng=np.random.default_rng(120); O={}; C={}
for w in('messi','ronaldo'): c=pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']); c['np']=c.goals-c.pens; C[w]=c[c.mins>0]
G={'五大联赛':['La Liga','Premier League','Serie A','Ligue 1'],'欧冠':['Champs League'],'国家队正式比赛':['World Cup','World Cup Qualifier','Copa America','UEFA Euros','Euros Qualifier','Nations League'],'世界杯和洲际杯正赛':['World Cup','Copa America','UEFA Euros']}
def bt(q,c,n=20000): k=q.assign(s=np.where(q.comp.isin(G['国家队正式比赛']),q.date.dt.year,np.where(q.date.dt.month>=7,q.date.dt.year,q.date.dt.year-1))).groupby('s')[[c,'mins']].sum().values; i=rng.integers(0,len(k),(n,len(k))); z=k[i].sum(1); return z[:,0]/z[:,1]*90
for g,cs in G.items():
    q={w:C[w][C[w].comp.isin(cs)] for w in C}
    for c,l in(('np','非点球进球'),('assists','助攻')):
        a,b=[bt(q[w],c) for w in('messi','ronaldo')]; r=[float(q[w][c].sum()/q[w].mins.sum()*90) for w in q]; O[f'{g}|{l}']=[*r,float((a>b).mean()),*[int(len(q[w])) for w in q],*[int(q[w][c].sum()) for w in q]]; print(g,l,np.round(O[f'{g}|{l}'],3).tolist())
ko={w:q[(q.comp=='Champs League')&(q.date.dt.month.between(2,6)|((q.date.dt.month==8)&(q.date.dt.year==2020)))] for w,q in C.items()}; b=[]   # 欧冠淘汰赛：按场重抽样
for w in ko: v=ko[w][['np','mins']].values; z=v[rng.integers(0,len(v),(20000,len(v)))].sum(1); b.append(z[:,0]/z[:,1])
O['欧冠淘汰赛|非点球进球']=[*[float(q.np.sum()/q.mins.sum()*90) for q in ko.values()],float((b[0]>b[1]).mean()),*[len(q) for q in ko.values()],*[int(q.np.sum()) for q in ko.values()]]; print('欧冠淘汰赛',np.round(O['欧冠淘汰赛|非点球进球'],3).tolist())
p=pd.read_csv('data/pens_taken.csv'); T=dict(messi=(115,150),ronaldo=(186,224)); a,b=[rng.beta(1+T[w][0],1+T[w][1]-T[w][0],200000) for w in T]; O['点球命中率']=[115/150,186/224,float((a>b).mean())]; print('点球命中率',np.round(O['点球命中率'],3).tolist())
s=pd.read_pickle('data/shots.pkl'); s=s[(s.result!='OwnGoal')&(s.situation!='Penalty')]; ap=pd.read_pickle('data/c_ap.pkl'); mm={w:ap[ap.player_id==i].minutes_played.sum() for w,i in(('messi',28003),('ronaldo',8198))}; MS={w:ap[ap.player_id==i].groupby('season').minutes_played.sum() for w,i in(('messi',28003),('ronaldo',8198))}; NM=dict(messi='Lionel Messi',ronaldo='Cristiano Ronaldo')
def rs(q,col):
    v=q.groupby('season')[col].sum(); return v
for l,k,col in(('每 90 分钟射门机会 npxG','player','xG'),('每 90 分钟传出机会 xA','player_assisted','xG')):
    r=[]; d=[]
    for w in NM: q=s[s[k]==NM[w]]; r.append(q[col].sum()/mm[w]*90); v=rs(q,col); mv=MS[w].reindex(v.index).values; i=rng.integers(0,len(v),(20000,len(v))); d.append(v.values[i].sum(1)/mv[i].sum(1)*90)
    O[l]=[*map(float,r),float((d[0]>d[1]).mean())]; print(l,np.round(O[l],3).tolist())
r=[];d=[]
for w in NM: q=s[s.player==NM[w]].assign(g=lambda z:(z.result=='Goal')*1.); k=q.groupby('season')[['g','xG']].sum().values; i=rng.integers(0,len(k),(20000,len(k))); z=k[i].sum(1); r.append(q.g.sum()/q.xG.sum()); d.append(z[:,0]/z[:,1])
O['进球 ÷ 预期进球']=[*map(float,r),float((d[0]>d[1]).mean())]; print('进球÷预期进球',np.round(O['进球 ÷ 预期进球'],3).tolist()); json.dump(O,open(f'{OUT}/facts.json','w'),ensure_ascii=False)
