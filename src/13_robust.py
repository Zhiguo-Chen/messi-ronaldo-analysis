import pandas as pd,numpy as np,json,sys,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'src'); from importlib import import_module; W=import_module('03_wowy') if False else None
from scipy.stats import norm
O={}
def est(d,y,x='s',trend=True,fe=True):
    g=(d.season.astype(str)+d.club).values; M=pd.DataFrame(np.c_[d[x].astype(float),d[y].astype(float),d.t.astype(float)]); M=(M-(M.groupby(g).transform('mean') if fe else M.mean())).values
    X=M[:,[0,2]] if trend else M[:,[0]]; I=np.linalg.pinv(X.T@X); b=I@X.T@M[:,1]; e=M[:,1]-X@b; k=X.shape[1]+len(set(g)); V=I@(X.T*(e**2)@X)@I*len(e)/(len(e)-k); return b[0],V[0,0]**.5
D={w:pd.read_pickle(f'data/wowy_{w}.pkl') for w in ('messi','ronaldo')}; bd=dict(messi=pd.Timestamp('1987-06-24'),ronaldo=pd.Timestamp('1985-02-05'))
for w,d in D.items(): d['age']=(d.date-bd[w]).dt.days/365.25; d['y_pts']=d.pts-(-.62*0); d['s45']=(d.mins>=45).astype(int); d['any']=(d.mins>0).astype(int)
spec=[('主规格：首发 vs 未首发',lambda d:d,'y_gd','s',True,True),('去掉替补登场的比赛',lambda d:d[(d.s==1)|(d.mins==0)],'y_gd','s',True,True),('按"出场≥45分钟"分组',lambda d:d,'y_gd','s45',True,True),('按"是否出场"分组',lambda d:d,'y_gd','any',True,True),('只看21-34岁',lambda d:d[d.age.between(21,34)],'y_gd','s',True,True),('只看23-32岁',lambda d:d[d.age.between(23,32)],'y_gd','s',True,True),('只看巴萨/皇马时期',lambda d:d[d.club.isin(['Barcelona','Real Madrid'])],'y_gd','s',True,True),('只看2009/10-2017/18',lambda d:d[d.season.between(2009,2017)],'y_gd','s',True,True),('不加赛季内趋势',lambda d:d,'y_gd','s',False,True),('截断大比分(±3)',lambda d:d.assign(y_gd=d.y_gd-d.gd+d.gd.clip(-3,3)),'y_gd','s',True,True),('结果变量换成积分',lambda d:d.assign(y_p=d.pts+.75*d.os),'y_p','s',True,True),('赔率隐含净胜球',lambda d:d,'y_ms','s',True,True),('赔率隐含，21-34岁',lambda d:d[d.age.between(21,34)],'y_ms','s',True,True)]
R=[]
for n,f,y,x,t,fe in spec:
    (a,sa),(b,sb)=est(f(D['messi']),y,x,t,fe),est(f(D['ronaldo']),y,x,t,fe); z=(a-b)/np.hypot(sa,sb); R.append(dict(spec=n,m=a,ms=sa,r=b,rs=sb,p=float(norm.cdf(z)))); print(f'{n:22s} M {a:+.3f}±{sa:.3f} R {b:+.3f}±{sb:.3f} diff {a-b:+.3f} P={norm.cdf(z):.3f}')
O['spec']=R
for w,d in D.items():
    j=[est(d[d.season!=s],'y_gd')[0] for s in sorted(d.season.unique())]; print(w,'逐季剔除 范围',np.round([min(j),max(j)],3)); O['loo_'+w]=[min(j),max(j)]
    d['gf']=np.nan
m=pd.read_pickle('data/matches.pkl')
for w,d in D.items():
    k=pd.concat([m.assign(club=m.home,y1=m.hg-m.xh,y2=m.ag-m.xa,gf=m.hg,ga=m.ag)[['date','club','gf','ga']],m.assign(club=m.away,gf=m.ag,ga=m.hg)[['date','club','gf','ga']]]); q=d.drop(columns='gf').merge(k,on=['date','club']); q['y1']=q.gf+.5*q.os;q['y2']=q.ga-.5*q.os; a,b=est(q,'y1'),est(q,'y2'); print(w,'进球',np.round(a,3),'失球',np.round(b,3)); O['gfga_'+w]=[*a,*b]
# ---- 欧冠淘汰赛：控制对手强度的泊松回归 ----
import statsmodels.api as sm
S=json.load(open('output/cl.json')); c=pd.read_pickle('data/club_matches.pkl'); st=c.groupby(['league','club','season']).y_ms.mean().reset_index(); off={'ES1':0,'GB1':.17,'IT1':-.24,'FR1':-.4,'L1':-.1}; st['r']=1.2*st.y_ms+st.league.map(off); rr={(a,b):v for a,b,v in zip(st.club,st.season,st.r)}
mp={'Manchester City':'Man City','Manchester United':'Man United','Atletico Madrid':'Ath Madrid','Athletic Bilbao':'Ath Bilbao','Paris Saint-Germain':'Paris SG','Borussia Dortmund':'Dortmund','Bayer Leverkusen':'Leverkusen','Inter Milan':'Inter','AC Milan':'Milan','Tottenham Hotspur':'Tottenham','VfB Stuttgart':'Stuttgart','VfL Wolfsburg':'Wolfsburg','Borussia Monchengladbach':"M'gladbach",'Real Betis':'Betis','Real Sociedad':'Sociedad','Real Zaragoza':'Zaragoza','Celta Vigo':'Celta','Deportivo La Coruna':'La Coruna','Racing Santander':'Santander','Rayo Vallecano':'Vallecano','Real Valladolid':'Valladolid','Sporting Gijon':'Sp Gijon','Espanyol':'Espanol','Schalke':'Schalke 04','Lyon':'Lyon'}
C=[]
for w in ('messi','ronaldo'):
    q=pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']); q=q[q.comp.isin(['Champs League','La Liga','Premier League','Serie A','Ligue 1'])]; q['who']=w; q['season']=np.where(q.date.dt.month>=7,q.date.dt.year,q.date.dt.year-1); q['on']=np.where(q.ha=='H',q.away,q.home); q['age']=(q.date-bd[w]).dt.days/365.25; C.append(q)
q=pd.concat(C); q['ko']=((q.comp=='Champs League')&~q.rest.astype(str).str.contains('Group|nan')).astype(int); q['r']=[rr.get((mp.get(o,o),s),np.nan) for o,s in zip(q.on,q.season)]; ko=q[q.ko==1]; print('淘汰赛对手未匹配:',ko[ko.r.isna()].on.value_counts().to_dict()); q.loc[(q.ko==1)&q.r.isna(),'r']=-.1; q.loc[(q.comp=='Champs League')&q.r.isna(),'r']=-.5; q=q.dropna(subset=['r']); q=q[q.mins>0]; q['npga']=q.goals-q.pens+q.assists; q['npg']=q.goals-q.pens
print('淘汰赛对手平均强度',q[q.ko==1].groupby('who').r.mean().round(2).to_dict())
for lab,sub in [('全部年龄',q),('21岁以后',q[q.age>=21])]:
    for y in ('npga','npg','goals'):
        g=sub.copy(); X=pd.DataFrame(dict(c=1,messi=(g.who=='messi')*1.,ko=g.ko*1.,mko=((g.who=='messi')&(g.ko==1))*1.,r=g.r,h=(g.ha=='H')*1.,a=(g.age-27)/5,a2=((g.age-27)/5)**2)); f=sm.GLM(g[y],X.astype(float),family=sm.families.Poisson(),offset=np.log(g.mins/90)).fit(cov_type='HC1'); L=np.zeros(8);L[1]=L[3]=1; t=f.t_test(L); d_=float(t.effect[0]); s_=float(np.ravel(t.sd)[0]); rk=np.exp(f.params['ko']); mk=np.exp(f.params['ko']+f.params['mko']); print(lab,y,f"淘汰赛 梅/罗 产出比 {np.exp(d_):.2f} [{np.exp(d_-1.96*s_):.2f},{np.exp(d_+1.96*s_):.2f}] P={norm.cdf(d_/s_):.3f} | 淘汰赛相对平时(同等对手) 罗×{rk:.2f} 梅×{mk:.2f} 对手系数 {f.params['r']:.2f}"); O[f'ko_{lab}_{y}']=dict(ratio=np.exp(d_),lo=np.exp(d_-1.96*s_),hi=np.exp(d_+1.96*s_),p=float(norm.cdf(d_/s_)),rk=rk,mk=mk)
# ---- 续航 ----
for w,g in q.groupby('who'):
    s=g[g.comp!='Champs League'].groupby('season')[['npga','goals','mins']].sum(); s['r']=90*s.npga/s.mins; O['long_'+w]=dict(n1=int(((s.r>=1)&(s.mins>=1500)).sum()),tot=int(s.npga.sum()),mins=int(s.mins.sum())); print(w,'五大联赛 运动战进球+助攻≥1.0/90 的赛季数',O['long_'+w])
O['avail']={w:[int(d.s.sum()),len(d)] for w,d in D.items()}; print(O['avail'])
json.dump(O,open('output/robust.json','w'),ensure_ascii=False,default=float)
