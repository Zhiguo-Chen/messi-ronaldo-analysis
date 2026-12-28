"""验证题：不看进球的"国家队有他/没他"(Elo 超预期净胜球) 能不能认出马拉多纳、贝肯鲍尔？"""
import pandas as pd,numpy as np,json,re
d=pd.read_csv('data/raw/intl/results.csv',parse_dates=['date']).dropna(subset=['home_score']); d=d[d.date>='1930'].reset_index(drop=True); R={}; eh=np.zeros(len(d))
Kf=lambda t:60 if t=='FIFA World Cup' else 50 if t in('UEFA Euro','Copa América') else 40 if 'qualif' in t or 'Nations League' in t else 20
for i,(h,a,x,y,t,n) in enumerate(zip(d.home_team,d.away_team,d.home_score,d.away_score,d.tournament,d.neutral)):
    A,B=R.get(h,1500),R.get(a,1500); df=A-B+(0 if n else 100); eh[i]=df; W=1/(1+10**(-df/400)); g=abs(x-y); G=1 if g<2 else 1.5 if g==2 else (11+g)/8; z=Kf(t)*G*((x>y)+.5*(x==y)-W); R[h]=A+z;R[a]=B-z
d['ed']=eh; d['gd']=d.home_score-d.away_score
def caps(f):
    t=open('data/raw/logs/'+f,encoding='latin1').read(); t=re.sub('<[^>]+>','',t); o=[]
    for l in t.split('\n'):
        m=re.match(r'\s*(\d+)\s.*?(\d{1,2})[-/]\s*(\d{1,2})[-/](\d\d)\s',l)
        if m: y=int(m[4]); o.append(pd.Timestamp((1900 if y>30 else 2000)+y,int(m[3]),int(m[2])))
    return pd.Series(o)
IN=['World Cup Qualifier','International Friendly','Copa America','World Cup','Finalissima','Euros Qualifier','UEFA Euros','Nations League','Confederations Cup']; car=lambda w:(lambda c:c[c.comp.isin(IN)].date)(pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']))
O={}
for n,T,cd,g90 in [('贝利','Brazil',caps('rsssf_pele-intlg.html'),77/92),('克鲁伊夫','Netherlands',caps('rsssf_cruijff-intlg.html'),33/48),('齐达内','France',caps('rsssf_zidane-intl.html'),31/108),('罗纳尔多','Brazil',caps('rsssf_ronaldo-intlg.html'),62/98),('马拉多纳','Argentina',caps('rsssf_maradona-intl.html'),34/91),('贝肯鲍尔','Germany',caps('rsssf_beckenbauer-intl.html'),14/103),('梅西','Argentina',car('messi'),126/208),('C罗','Portugal',car('ronaldo'),146/234)]:
    q=d[((d.home_team==T)|(d.away_team==T))&d.date.between(cd.min(),cd.max())].copy(); s=np.where(q.home_team==T,1,-1); era=d[d.date.between(cd.min(),cd.max())]; b=np.polyfit(era.ed,era.gd,3); q['r']=s*(q.gd-np.polyval(b,q.ed)); q['g']=s*q.gd; q['e']=s*q.ed; v=cd.values; q['p']=[int((abs((v-np.datetime64(x))/np.timedelta64(1,'D'))<=1).any()) for x in q.date]; q['f']=(q.tournament=='Friendly')*1
    def eff(p):
        X=np.c_[p,q.f,q.e/100,q.r].astype(float); X=(pd.DataFrame(X)-pd.DataFrame(X).groupby(((q.date.dt.year-1900)//3).values).transform('mean')).values; A=X[:,:3]; I=np.linalg.inv(A.T@A); b=I@A.T@X[:,3]; e=X[:,3]-A@b; return b[0],np.sqrt((I@(A.T*e**2)@A@I)[0,0])
    P=q.p.values; e,se=eff(P); nul=np.array([eff(np.roll(P,k))[0] for k in range(5,len(P)-5)]); pv=(nul>=e).mean(); big=q[q.f==0]
    print(f"{n:5s} 名单{len(cd)} 有{P.sum()} 无{(1-P).sum()} 每场进球{g90:.2f} | 胜率 有{(q[q.p==1].g>0).mean():.2f} 无{(q[q.p==0].g>0).mean():.2f} | 效应 {e:+.2f}±{se:.2f} 置换p={pv:.3f} | 正式比赛有{(big.p==1).sum()}无{(big.p==0).sum()}"); O[n]=dict(n1=int(P.sum()),n0=int((1-P).sum()),g=g90,w1=float((q[q.p==1].g>0).mean()),w0=float((q[q.p==0].g>0).mean()),eff=e,se=se,p=float(pv))
json.dump(O,open('output/legends_nt.json','w'),ensure_ascii=False)
# 俱乐部：那不勒斯(马拉多纳 1984/85-1990/91)、拜仁(贝肯鲍尔 1965/66-1976/77) 逐季场均净胜球
for f,cl,a,b in [('italy','SSC Napoli',1984,1990),('germany','Bayern Munchen',1965,1976)]:
    k=pd.read_csv(f'data/raw/engsoc/{f}.csv'); k=k[k.tier==1]; h=k[k.home==cl].assign(g=lambda x:x.hgoal-x.vgoal); v=k[k.visitor==cl].assign(g=lambda x:x.vgoal-x.hgoal); s=pd.concat([h,v]).groupby('Season').g.mean(); print(cl,'前5季',s[(s.index>=a-5)&(s.index<a)].mean(),'在队',s[(s.index>=a)&(s.index<=b)].mean(),'后5季',s[(s.index>b)&(s.index<=b+5)].mean())
