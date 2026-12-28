"""国家队：自建 Elo -> 预期净胜球；有/无他时的残差；循环平移随机化检验"""
import pandas as pd,numpy as np,json,re
d=pd.read_csv('data/raw/intl/results.csv',parse_dates=['date']).dropna(subset=['home_score']); d=d[d.date>='1990'].reset_index(drop=True); R={}
Kf=lambda t:60 if t=='FIFA World Cup' else 50 if t in('UEFA Euro','Copa América','African Cup of Nations','AFC Asian Cup','Gold Cup') else 40 if 'qualif' in t or 'Nations League' in t else 20
eh=np.zeros(len(d))
for i,(h,a,x,y,t,n) in enumerate(zip(d.home_team,d.away_team,d.home_score,d.away_score,d.tournament,d.neutral)):
    A,B=R.get(h,1500),R.get(a,1500); df=A-B+(0 if n else 100); eh[i]=df; W=1/(1+10**(-df/400)); g=abs(x-y); G=1 if g<2 else 1.5 if g==2 else (11+g)/8; z=Kf(t)*G*((x>y)+.5*(x==y)-W); R[h]=A+z;R[a]=B-z
d['ed']=eh; d['gd']=d.home_score-d.away_score; u=d[d.date>='2000']; b=np.polyfit(u.ed,u.gd,3); d['exp']=np.polyval(b,d.ed); print('Elo->净胜球 多项式校准 R2',round(np.corrcoef(d[d.date>='2000'].exp,u.gd)[0,1]**2,3))
IN=['World Cup Qualifier','International Friendly','Copa America','World Cup','Finalissima','Euros Qualifier','UEFA Euros','Nations League','Confederations Cup']; rng=np.random.default_rng(3); O={}
for w,T in [('messi','Argentina'),('ronaldo','Portugal')]:
    c=pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']); c=c[c.comp.isin(IN)]; q=d[((d.home_team==T)|(d.away_team==T))&d.date.between(c.date.min(),c.date.max())].copy(); s=np.where(q.home_team==T,1,-1); q['r']=s*(q.gd-q.exp); q['g']=s*q.gd; q['e']=s*q.ed
    cd=c.date.values; q['p']=[int((abs((cd-np.datetime64(x))/np.timedelta64(1,'D'))<=1).any()) for x in q.date]; q['f']=(q.tournament=='Friendly').astype(int); q['yr']=q.date.dt.year; q['y4']=(q.yr-2003)//4
    def eff(p,fe='yr'):
        X=pd.DataFrame(dict(p=p,f=q.f.values,e=q.e.values/100,r=q.r.values)); 
        if fe: X=X-X.groupby(q[fe].values).transform('mean')
        else: X=X-X.mean()
        X=X.values; A=X[:,:3]; b,*_=np.linalg.lstsq(A,X[:,3],rcond=None); res=X[:,3]-A@b; I=np.linalg.inv(A.T@A); V=I@(A.T*(res**2)@A)@I; return b[0],V[0,0]**.5
    e,se=eff(q.p.values); e2,se2=eff(q.p.values,None); e3,se3=eff(q.p.values,'y4'); P=q.p.values; nul=[eff(np.roll(P,k))[0] for k in range(8,len(P)-8)]; pv=(np.array(nul)>=e).mean()
    o=q[q.f==0]; print(T,'场',len(q),'有',q.p.sum(),'无',(1-q.p).sum(),'| 原始净胜球 有',q[q.p==1].g.mean().round(2),'无',q[q.p==0].g.mean().round(2),'| Elo超预期 有',q[q.p==1].r.mean().round(3),'无',q[q.p==0].r.mean().round(3),'| 年固定效应',round(e,3),'±',round(se,3),'| 无FE',round(e2,3),round(se2,3),'| 4年FE',round(e3,3),round(se3,3),'| 平移检验 p',round(pv,3),'| 正式比赛 无他场次',int((o.p==0).sum()),'胜率 有',(o[o.p==1].g>0).mean().round(3),'无',(o[o.p==0].g>0).mean().round(3))
    O[w]=dict(n1=int(q.p.sum()),n0=int((1-q.p).sum()),raw1=q[q.p==1].g.mean(),raw0=q[q.p==0].g.mean(),eff=e,se=se,eff_nofe=e2,se_nofe=se2,perm_p=float(pv))
json.dump(O,open('output/intl.json','w'),default=float)
