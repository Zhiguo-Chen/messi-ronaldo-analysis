"""身价口径的冠军难度：阵容身价(剔除本人) -> 条件 logit -> 夺冠概率。五大联赛 2012/13-2024/25"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
from scipy.optimize import minimize_scalar
g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','competition_id','season','home_club_id','away_club_id','home_club_goals','away_club_goals','home_club_name','away_club_name']); BL=['ES1','GB1','IT1','FR1','L1']; ap=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','player_club_id']); v=pd.read_csv('data/raw/tm/player_valuations.csv.gz',usecols=['player_id','date','market_value_in_eur'],parse_dates=['date']).dropna().sort_values('date')
G=g[g.competition_id.isin(BL+['CL'])&g.season.between(2012,2024)]; S=ap.merge(G[['game_id','season']],on='game_id')[['season','player_club_id','player_id']].drop_duplicates().rename(columns={'player_club_id':'club'}); S['at']=pd.to_datetime(S.season.astype(str)+'-09-05'); S=pd.merge_asof(S.sort_values('at'),v.rename(columns={'date':'vd','market_value_in_eur':'val'}),left_on='at',right_on='vd',by='player_id',tolerance=pd.Timedelta(days=550)).fillna({'val':0})
def sq(q,ex=None): x=q[q.player_id!=ex].val.nlargest(18); return x.sum()/1e6
K={k:q for k,q in S.groupby(['season','club'])}; nm=pd.concat([g[['home_club_id','home_club_name']].set_axis(['i','n'],axis=1),g[['away_club_id','away_club_name']].set_axis(['i','n'],axis=1)]).dropna().drop_duplicates('i').set_index('i').n; T=[]
for (l,s),q in G[G.competition_id!='CL'].groupby(['competition_id','season']):
    a=pd.concat([q[['home_club_id','home_club_goals','away_club_goals']].set_axis(['c','f','a'],axis=1),q[['away_club_id','away_club_goals','home_club_goals']].set_axis(['c','f','a'],axis=1)]); a['p']=np.where(a.f>a.a,3,np.where(a.f==a.a,1,0))+(a.f-a.a)*1e-4; t=a.groupby('c').p.sum(); n=len(t)
    for c in t.index: T.append((l,s,c,sq(K[s,c]) if (s,c) in K else np.nan,int(t[c]==t.max()),n,len(q)))
T=pd.DataFrame(T,columns='l s c val ch n m'.split()).dropna(); full=T.groupby(['l','s']).m.first(); print('赛季数',len(full),'场次不足',full[full<300].to_dict()); T=T[T.val>0]; T['x']=np.log(T.val)
def fit(D,keys): return minimize_scalar(lambda b:-sum((lambda u:u[q.ch.values==1].sum()-np.log(np.exp(u-u.max()).sum())-u.max())(b*q.x.values) for _,q in D.groupby(keys)),bounds=(0,8),method='bounded').x
b=fit(T,['l','s']); 
def prob(D,keys,b,x='x'): e=np.exp(b*D[x]-(b*D[x]).groupby([D[k] for k in keys]).transform('max')); return e/e.groupby([D[k] for k in keys]).transform('sum')
T['p']=prob(T,['l','s'],b); T['b']=pd.cut(T.p,[-1,.01,.05,.15,.35,.6,1]); print('联赛 β(对数身价)',round(b,2)); print(T.groupby('b').agg(pred=('p','mean'),act=('ch','mean'),n=('p','size')).round(3))
# 欧冠：小组赛球队
W={2012:27,2013:418,2014:131,2015:418,2016:418,2017:418,2018:31,2019:27,2020:631,2021:418,2022:281,2023:418,2024:583}; C=[]
for s,q in G[G.competition_id=='CL'].groupby('season'):
    if s not in W: continue
    for c in set(q.home_club_id)&set(q.away_club_id):
        if (s,c) in K and ((q.home_club_id==c)|(q.away_club_id==c)).sum()>=6: C.append((s,c,sq(K[s,c]),int(W[s]==c)))
C=pd.DataFrame(C,columns='s c val ch'.split()); C=C[C.val>0]; C['x']=np.log(C.val); bc=fit(C,['s']); C['p']=prob(C,['s'],bc); print('欧冠 β',round(bc,2),'冠军在表内',C.groupby('s').ch.sum().to_dict())
def ex(l,s,c,pid):   # 剔除本人身价
    if l=='CL': D=C[C.s==s].copy(); B=bc
    else: D=T[(T.l==l)&(T.s==s)].copy(); B=b
    D.loc[D.c==c,'x']=np.log(sq(K[s,c],pid)); e=np.exp(B*(D.x-D.x.max())); return float((e/e.sum())[D.c==c].iloc[0]),float(D[D.c==c].p.iloc[0]),float(D[D.c==c].val.iloc[0])
O={'show':{},'rows':[]}
for n,l,s,c in (('莱斯特城 2015/16','GB1',2015,1003),('曼城 2017/18','GB1',2017,281),('曼城 2022/23','GB1',2022,281),('马竞 2013/14','ES1',2013,13),('皇马 2016/17','ES1',2016,418),('巴萨 2014/15','ES1',2014,131),('巴黎 2021/22','FR1',2021,583),('尤文 2018/19','IT1',2018,506),('拜仁 2017/18','L1',2017,27),('那不勒斯 2022/23','IT1',2022,6195),('勒沃库森 2023/24','L1',2023,15)):
    r=T[(T.l==l)&(T.s==s)&(T.c==c)].iloc[0]; k=T[(T.l==l)&(T.s==s)]; O['show'][n]=dict(p=float(r.p),val=float(r.val),rank=int((k.val>r.val).sum()+1),ch=int(r.ch)); print(n,O['show'][n])
for w,pid,L in (('梅西',28003,[('ES1',131,2012,2020),('FR1',583,2021,2022)]),('C罗',8198,[('ES1',418,2012,2017),('IT1',506,2018,2020),('GB1',985,2021,2021)])):
    for l,c,a,z in L:
        for s in range(a,z+1):
            for cp,k in((l,'联赛'),('CL','欧冠')):
                try: p,pf,val=ex(cp,s,c,pid)
                except Exception: continue
                h=(T[(T.l==l)&(T.s==s)&(T.c==c)].ch.iloc[0] if cp!='CL' else int(W[s]==c)); O['rows'].append(dict(who=w,c=k,s=s,p=p,pf=pf,win=int(h)))
r=pd.DataFrame(O['rows']); r['bits']=-np.log2(r.p); print(r[r.win==1].round(3).to_string()); print(r.groupby(['who','c']).agg(n=('p','size'),W=('win','sum'),exp=('p','sum')).round(2)); print('夺冠平均概率(几何)',r[r.win==1].groupby(['who','c']).bits.mean().rpow(2).rdiv(1).round(3).to_dict(),(2**-r[r.win==1].groupby('who').bits.mean()).round(3).to_dict())
top1=T.sort_values('val').groupby(['l','s']).p.last().mean(); ce=C.sort_values('val',ascending=False).groupby('s').head(5).p.mean(); O['ref']=dict(league=float(top1),cl=float(ce)); print('联赛身价第一的平均概率',round(top1,3),'欧冠身价前五',round(ce,3)); O['b']=b;O['bc']=bc; json.dump(O,open('output/value.json','w'),ensure_ascii=False,default=float)
