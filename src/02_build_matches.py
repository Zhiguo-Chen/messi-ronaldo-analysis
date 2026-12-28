"""五大联赛比赛表：football-data 赔率 -> 隐含净胜球；与 Transfermarkt 比赛对齐"""
import pandas as pd,numpy as np,glob,re,warnings; warnings.filterwarnings('ignore')
from scipy.stats import skellam
from scipy.interpolate import RegularGridInterpolator
L={'SP1':'ES1','E0':'GB1','I1':'IT1','F1':'FR1','D1':'L1'}
import csv
def rdcsv(f):   # 部分行多出尾逗号，pandas 会静默丢行；按表头截断
    R=[r for r in csv.reader(open(f,encoding='latin1')) if any(x.strip() for x in r)]; H=[h.replace('\ufeff','').replace('ï»¿','').strip() for h in R[0]]
    k=[i for i,h in enumerate(H) if h]; d=pd.DataFrame([[ (r[i] if i<len(r) and r[i]!='' else None) for i in k] for r in R[1:]],columns=[H[i] for i in k]); return d.loc[:,~d.columns.duplicated()]
out=[]
for f in sorted(glob.glob('data/raw/fd/*.csv')):
    lg,ss=re.search(r'(\w+)_(\d{4})\.csv',f).groups()
    d=rdcsv(f); d=d.dropna(subset=['HomeTeam','AwayTeam','FTHG'])
    r=pd.DataFrame(dict(league=L[lg],season=2000+int(ss[:2]),date=pd.to_datetime(d.Date,dayfirst=True,format='mixed'),home=d.HomeTeam.str.strip(),away=d.AwayTeam.str.strip(),hg=d.FTHG.astype(int),ag=d.FTAG.astype(int)))
    # 多家博彩公司赔率取平均概率（去水）
    P=[]
    for b in ['B365','BW','IW','WH','LB','VC','PS','Avg','GB','SB','SJ']:
        c=[b+x for x in 'HDA']
        if all(k in d for k in c):
            o=d[c].apply(pd.to_numeric,errors='coerce').values; o[o<=1]=np.nan; p=1/o; P.append(p/p.sum(1,keepdims=True))
    p=np.nanmean(np.array(P),0); r['pH'],r['pD'],r['pA']=p.T; out.append(r)
m=pd.concat(out,ignore_index=True)
# (pH,pA) -> 泊松 lambda；网格反解
lh=np.exp(np.linspace(np.log(.15),np.log(6),160)); LH,LA=np.meshgrid(lh,lh,indexing='ij')
gh=1-skellam.cdf(0,LH,LA); ga=skellam.cdf(-1,LH,LA)
from scipy.spatial import cKDTree
T=cKDTree(np.c_[gh.ravel(),ga.ravel()]); ok=m.pH.notna()
dd,ii=T.query(m.loc[ok,['pH','pA']].values,k=4); w=1/(dd+1e-6); w/=w.sum(1,keepdims=True)
m.loc[ok,'xh']=(w*LH.ravel()[ii]).sum(1); m.loc[ok,'xa']=(w*LA.ravel()[ii]).sum(1); m['msup']=m.xh-m.xa; m['xpH']=3*m.pH+m.pD; m['xpA']=3*m.pA+m.pD
# 对齐 TM
g=pd.read_csv('data/raw/tm/games.csv.gz',parse_dates=['date']); g=g[g.competition_id.isin(L.values())]
c=m.merge(g,left_on=['league','season','date','hg','ag'],right_on=['competition_id','season','date','home_club_goals','away_club_goals'])
mp=pd.concat([c[['league','home','home_club_id']].set_axis(['l','n','id'],axis=1),c[['league','away','away_club_id']].set_axis(['l','n','id'],axis=1)]).value_counts().reset_index().drop_duplicates(['l','n'])
mp=mp.set_index(['l','n']).id.to_dict()
m['hid']=[mp.get((a,b)) for a,b in zip(m.league,m.home)]; m['aid']=[mp.get((a,b)) for a,b in zip(m.league,m.away)]
k=m.merge(g[['game_id','season','home_club_id','away_club_id','home_club_goals','away_club_goals','date']].rename(columns={'date':'tmdate'}),left_on=['season','hid','aid'],right_on=['season','home_club_id','away_club_id'],how='left')
# 同季附加赛会造成重复：取日期最近
k['dd']=(k.tmdate-k.date).abs(); k=k.sort_values('dd').drop_duplicates(['league','season','date','home']).sort_values('date')
q=k[k.season>=2012]; n=k.groupby(['league','season']).size(); print('seasons with odd match counts:',n[~n.isin([380,306])].to_dict())
print('matches',len(k),'TM-linked since 2012',q.game_id.notna().mean().round(4),'score agree',(q.dropna(subset=['game_id']).eval('hg==home_club_goals and ag==away_club_goals')).mean().round(4),'odds NA',k.msup.isna().mean().round(4))
print('market supremacy vs actual GD: corr',np.corrcoef(k.msup.fillna(0),k.hg-k.ag)[0,1].round(3),'means',k.msup.mean().round(3),(k.hg-k.ag).mean().round(3))
k.drop(columns=['home_club_id','away_club_id','home_club_goals','away_club_goals','tmdate','dd']).to_pickle('data/matches.pkl')
