"""只读：2012 年后他首发的比赛按临场赔率折成预期进球，再减去整场缺阵的临场跌幅，看胜率变化；另算 2012 年后两把尺子的差和把握。并入 数据.json"""
import glob,re,json,numpy as np,pandas as pd; from scipy.stats import skellam,norm; from scipy.spatial import cKDTree
src=open('src/144_closing_odds.py',encoding='utf8').read(); pre=open('src/02_build_matches.py',encoding='utf8').read(); exec(pre[pre.index('import csv'):pre.index('out=[]')]); L={'SP1':'ES1','E0':'GB1','I1':'IT1','F1':'FR1','D1':'L1'}
lh=np.exp(np.linspace(np.log(.15),np.log(6),400)); LH,LA=np.meshgrid(lh,lh,indexing='ij'); TR=cKDTree(np.c_[(1-skellam.cdf(0,LH,LA)).ravel(),skellam.cdf(-1,LH,LA).ravel()]); G=np.c_[LH.ravel(),LA.ravel()]; o=[]
for fn in glob.glob('data/raw/fd/*.csv'):
    lg,ss=re.search(r'(\w+)_(\d{4})\.csv',fn).groups(); s=2000+int(ss[:2])
    if s<2012: continue
    d=rdcsv(fn).dropna(subset=['HomeTeam','AwayTeam','FTHG'])
    if 'PSCH' not in d: continue
    q=d[['PSCH','PSCD','PSCA']].apply(pd.to_numeric,errors='coerce').values; k=(q>1).all(1); p=1/q[k]; p/=p.sum(1,keepdims=True); a=G[TR.query(p[:,[0,2]])[1]]; o.append(pd.DataFrame(dict(league=L[lg],season=s,date=pd.to_datetime(d.Date[k],dayfirst=True,format='mixed').values,home=d.HomeTeam[k].str.strip().values,ch=a[:,0],ca=a[:,1])))
o=pd.concat(o); P='公开汇报/制作/数据.json'; O=json.load(open(P)); O['winprob']={}
for w in('messi','ronaldo'):
    z=pd.read_pickle(f'data/wowy_{w}.pkl').merge(o,on=['league','season','date','home']); F=z[z.s==1]; me=np.where(F.h==1,F.ch,F.ca); op=np.where(F.h==1,F.ca,F.ch); T,S=me+op,me-op; dr=O['closing'][f'{w}|整场没上'][3]
    def pr(sh): a,b=np.maximum((T+S-sh)/2,.05),np.maximum((T-S+sh)/2,.05); return [float(x.mean()) for x in(1-skellam.cdf(0,a,b),skellam.pmf(0,a,b),skellam.cdf(-1,a,b))]
    a,b=pr(0),pr(dr); O['winprob'][w]=dict(首发场次=len(F),跌幅=dr,在=a,缺=b,积分差=3*a[0]+a[1]-3*b[0]-b[1]); print(w,len(F),np.round(a,3),np.round(b,3),round(O['winprob'][w]['积分差'],3))
c=O['closing']; O['closegap']={}
for k in('整场没上','没有首发'): a,b=c[f'messi|{k}'],c[f'ronaldo|{k}']; O['closegap'][k]={n:[a[i]-b[i],float(np.hypot(a[i+1],b[i+1])),float(norm.cdf((a[i]-b[i])/np.hypot(a[i+1],b[i+1])))] for n,i in(('早期',1),('临场',3))}; print(k,O['closegap'][k])
json.dump(O,open(P,'w'),ensure_ascii=False,default=float); print({k:np.round(v,3).tolist() if isinstance(v,list) else v for k,v in O['ext4'].items() if '全生涯' in k and '整场' in k})
