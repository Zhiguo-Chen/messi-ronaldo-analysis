"""把 Pinnacle 采集时、临场两种赔率折成净胜球，换进球队比赛表 c_cm"""
import glob,re,json; import numpy as np,pandas as pd; from scipy.stats import norm
src=open('src/02_build_matches.py').read(); a=src.index('# (pH,pA) -> 泊松'); i0=src.index('import csv'); i1=src.index('out=[]'); from scipy.stats import skellam; exec(src[:src.index('from scipy.interpolate')]); exec(src[i0:i1]); L={'SP1':'ES1','E0':'GB1','I1':'IT1','F1':'FR1','D1':'L1'}
from scipy.spatial import cKDTree; lh=np.exp(np.linspace(np.log(.15),np.log(6),160)); LH,LA=np.meshgrid(lh,lh,indexing='ij'); TR=cKDTree(np.c_[(1-skellam.cdf(0,LH,LA)).ravel(),skellam.cdf(-1,LH,LA).ravel()]); SUP=(LH-LA).ravel()
def sup(o): o=o.astype(float).copy(); o[o<=1]=np.nan; p=1/o; p/=p.sum(1,keepdims=True); r=np.full(len(p),np.nan); k=~np.isnan(p).any(1); d,j=TR.query(p[k][:,[0,2]],k=4); w=1/(d+1e-6); r[k]=(w*SUP[j]).sum(1)/w.sum(1); return r
o=[]
for fn in sorted(glob.glob('data/raw/fd/*.csv')):
    lg,ss=re.search(r'(\w+)_(\d{4})\.csv',fn).groups(); s=2000+int(ss[:2]); d=rdcsv(fn).dropna(subset=['HomeTeam','AwayTeam','FTHG'])
    if s<2012 or not {'PSCH','PSCD','PSCA','PSH','PSD','PSA'}<=set(d.columns): continue
    g=lambda c:d[c].apply(pd.to_numeric,errors='coerce').values; o.append(pd.DataFrame(dict(league=L[lg],season=s,date=pd.to_datetime(d.Date,dayfirst=True,format='mixed').values,home=d.HomeTeam.str.strip().values,pre=sup(g(['PSH','PSD','PSA'])),clo=sup(g(['PSCH','PSCD','PSCA'])))))
o=pd.concat(o); print('有临场赔率的赛季',sorted(o.season.unique())[0],'–',o.season.max(),len(o),'场')

c=pd.read_pickle('data/c_cm.pkl'); m=pd.read_pickle('data/matches.pkl')[['game_id','league','season','date','home']].dropna(subset=['game_id']).drop_duplicates('game_id').merge(o,on=['league','season','date','home']).set_index('game_id'); sg=np.where(c.h==1,1,-1); adj=c.y_ms-c.ms
for k in('pre','clo'): c['y_'+k]=sg*c.game_id.map(m[k]).values+adj
print('球队比赛',len(c),'有临场赔率',round(c.y_clo.notna().mean(),3),'采集时与原来均价的差 sd',round((c.y_pre-c.y_ms).std(),3)); c.to_pickle('data/c_cm_close.pkl')
