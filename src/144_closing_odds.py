"""采集时的赔率（周五、周二下午）对临场赔率：缺阵的跌幅差多少；两人同在西甲 2009–2017 的比较"""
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
def eff(z,y):
    g=[z.season,z.club]; dm=lambda c:c-c.groupby(g).transform('mean'); X=np.c_[dm(z.s.astype(float)),dm(z.t)]; R=dm(z[y]).values; I=np.linalg.inv(X.T@X); b=I@X.T@R; e=R-X@b; V=I@(X.T*e**2)@X@I*len(z)/(len(z)-2-z.groupby(g).ngroups); return float(b[0]),float(V[0,0]**.5)
nm=dict(messi='梅西',ronaldo='C罗'); O={}; W={}
for w in nm:
    d=pd.read_pickle(f'data/wowy_{w}.pkl').copy(); W[w]=d; d=d.merge(o,on=['league','season','date','home'],how='inner').dropna(subset=['pre','clo']); sg=np.where(d.h==1,1,-1); adj=d.y_ms-d.ms
    for k in('pre','clo'): d['y_'+k]=sg*d[k]+adj
    for lab,q in (('没有首发',d),('整场没上',d[(d.s==1)|(d.mins==0)]),('替补上场',d[(d.s==1)|(d.mins>0)])):
        n=int((q.s==0).sum()); r=[n,*eff(q,'y_pre'),*eff(q,'y_clo')]; q=q.assign(df=q.y_clo-q.y_pre); x=eff(q,'df'); O[f'{w}|{lab}']=r+list(x); print(nm[w],'2012 年后',lab,n,'采集时',np.round(r[1:3],3),'临场',np.round(r[3:],3),'临场多跌',np.round(x,3))
for lab,lo,hi in (('同在西甲 2009–2017',2009,2017),):
    r={}
    for w in nm:
        d=W[w]; d=d[d.season.between(lo,hi)]
        for l2,q in (('整场没上',d[(d.s==1)|(d.mins==0)]),('没有首发',d)): r[w,l2]=(int((q.s==0).sum()),*eff(q,'y_ms'),*eff(q,'y_gd'))
    for l2 in('整场没上','没有首发'): a,b=r['messi',l2],r['ronaldo',l2]; x,s=a[1]-b[1],np.hypot(a[2],b[2]); O[f'{lab}|{l2}']=[*a,*b,x,s,float(norm.cdf(x/s))]; print(lab,l2,'梅西',np.round(a,3),'C罗',np.round(b,3),'差',round(x,3),'±',round(s,3),'把握',round(norm.cdf(x/s),3))
json.dump(O,open('data/audit/closing.json','w'),ensure_ascii=False)
