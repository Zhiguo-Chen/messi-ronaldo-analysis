"""贝肯鲍尔 vs 盖德·穆勒，规则见 贝肯鲍尔与穆勒方案.md"""
import re,html,json,itertools,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); from scipy.stats import norm,poisson
O={}; src=open('src/19_legends.py').read().split('IN=[')[0]; exec(src)   # 复用 Elo(d.ed,d.gd) 与 caps()
B,M=caps('rsssf_beckenbauer-intl.html'),caps('rsssf_gmueller-intlg.html'); print('名单',len(B),len(M))
W=d[((d.home_team=='Germany')|(d.away_team=='Germany'))&d.date.between('1965-09-01','1977-03-31')].copy(); s=np.where(W.home_team=='Germany',1,-1); era=d[d.date.between('1965-09-01','1977-03-31')]
two=pd.concat([era.assign(e=era.ed,f=era.home_score,a=era.away_score),era.assign(e=-era.ed,f=era.away_score,a=era.home_score)]); W['e']=s*W.ed; W['g']=s*W.gd; W['gf']=np.where(s>0,W.home_score,W.away_score); W['ga']=np.where(s>0,W.away_score,W.home_score); pb=np.polyfit(two.e,two.f-two.a,3); pf=np.polyfit(two.e,two.f,3); pa=np.polyfit(two.e,two.a,3)
W['r']=W.g-np.polyval(pb,W.e); W['rf']=W.gf-np.polyval(pf,W.e); W['ra']=-(W.ga-np.polyval(pa,W.e)); W['rc']=W.g.clip(-4,4)-np.polyval(pb,W.e); W['fr']=(W.tournament=='Friendly')*1.
for n,v in(('b',B),('m',M)): W[n]=[float((abs((v.values-np.datetime64(x))/np.timedelta64(1,'D'))<=1).any()) for x in W.date]
print('西德比赛',len(W),'贝出场',W.b.sum(),'穆出场',W.m.sum()); T=W.groupby(['b','m']).agg(n=('g','size'),gd=('g','mean'),res=('r','mean'),win=('g',lambda x:(x>0).mean())); print(T.round(2)); print('贝缺席:',[(str(a.date()),h,w,int(x),int(y)) for a,h,w,x,y in W[W.b==0][['date','home_team','away_team','home_score','away_score']].values])
def eff(q,y,k,b=None,m=None):
    g=np.zeros(len(q)) if k==0 else ((q.date.dt.year-1900)//k).values; X=pd.DataFrame(np.c_[q.b if b is None else b,q.m if m is None else m,q.fr,q.e/100,q[y]].astype(float)); X=(X-X.groupby(g).transform('mean')).values; A=X[:,:4]; A=A[:,A.std(0)>1e-9]; I=np.linalg.pinv(A.T@A); c=I@A.T@X[:,4]; u=X[:,4]-A@c; dof=len(q)/(len(q)-A.shape[1]-len(set(g))); V=I@(A.T*u**2)@A@I*dof; return c[0],V[0,0]**.5,c[1],V[1,1]**.5,(V[0,0]+V[1,1]-2*V[0,1])**.5
rows=[]
for k,of,cl,wd in itertools.product((3,2,0),(0,1),(0,1),('全部','1966-74')):
    q=W if wd=='全部' else W[W.date.between('1966-10-01','1974-07-31')]; q=q[q.fr==0] if of else q
    if min((q.b==0).sum(),(q.m==0).sum())<3: continue
    b,bs,m,ms,ds=eff(q,'rc' if cl else 'r',k); D=b-m
    for tau in(.07,.15,.3,np.inf): w=1. if tau==np.inf else 2*tau**2/(2*tau**2+ds**2); rows.append((k,of,cl,wd,tau,b,bs,m,ms,D,ds,int((q.b==0).sum()),int((q.m==0).sum()),D*w,float(norm.cdf(D*w/(ds*np.sqrt(w))))))
V=pd.DataFrame(rows,columns='组 正式 截断 时段 先验 贝 贝se 穆 穆se 差 差se 贝缺 穆缺 收缩差 P'.split()); V.to_csv('output/bm_variants.csv',index=False); print('变体',len(V)); print(V[V.先验==.15].round(2).to_string()); print('各先验 P 分布'); print(V.groupby('先验').P.describe()[['count','min','50%','max']].round(2))
for y,n in(('rf','进球'),('ra','少丢球')): print(n,'贝 %.2f±%.2f 穆 %.2f±%.2f'%eff(W,y,3)[:4])
nb=np.array([eff(W,'r',3,b=np.roll(W.b.values,j))[0] for j in range(5,len(W)-5)]); nm=np.array([eff(W,'r',3,m=np.roll(W.m.values,j))[2] for j in range(5,len(W)-5)]); e=eff(W,'r',3); print('循环移位 p: 贝',(nb>=e[0]).mean().round(3),'穆',(nm>=e[2]).mean().round(3)); O['A']=dict(main=[float(x) for x in e],pb=float((nb>=e[0]).mean()),pm=float((nm>=e[2]).mean()),Pmin=float(V.P.min()),Pmax=float(V.P.max()))
# B 离队冲击
Z=[]
for f in('germany','england','italy','spain','france'):
    k=pd.read_csv(f'data/raw/engsoc/{f}.csv',low_memory=False); k=k[(k.tier.astype(str)=='1')&k.Season.between(1960,1995)]; q=pd.concat([k.assign(c=k.home,g=k.hgoal-k.vgoal,o=k.visitor),k.assign(c=k.visitor,g=k.vgoal-k.hgoal,o=k.home)]); q['lg']=f; Z.append(q)
Z=pd.concat(Z); S=Z.groupby(['lg','c','Season']).g.mean().reset_index(); N=S.copy(); N['Season']-=1; J=S.merge(N,on=['lg','c','Season'],suffixes=('','2')); cf=np.polyfit(J.g,J.g2,1); J['chg']=J.g2-np.polyval(cf,J.g); by=S[(S.lg=='germany')&(S.c=='Bayern Munchen')].set_index('Season').g; print('拜仁逐季净胜球/场',by.loc[1965:1982].round(2).to_dict())
O['B']={}
for y,n in((1976,'贝离队后 1977/78'),(1977,'穆最后一个完整季→1978/79'),(1978,'1978/79→穆完全离队 1979/80')): r=J[(J.c=='Bayern Munchen')&(J.Season==y)].iloc[0]; p=(J.chg<r.chg).mean(); print(n,f'{r.g:.2f}->{r.g2:.2f} 相对预期 {r.chg:+.2f}，历史百分位 {p:.0%}，残差SD {J.chg.std():.2f}, n={len(J)}'); O['B'][n]=[float(r.g),float(r.g2),float(r.chg),float(p)]
g=Z[(Z.lg=='germany')&(Z.Season==1978)]; g['Date']=pd.to_datetime(g.Date); st=g.groupby('c').g.mean(); x=g[g.c=='Bayern Munchen'].copy(); x['a']=x.g+x.o.map(st); a,c=x[x.Date<='1979-02-03'].a,x[x.Date>'1979-02-03'].a; print('1978/79 季内(校正对手) 穆在',len(a),round(a.mean(),2),'穆走后',len(c),round(c.mean(),2),'差se',round((a.var()/len(a)+c.var()/len(c))**.5,2)); O['B']['季内']=[len(a),float(a.mean()),len(c),float(c.mean())]
# D 穆勒进球
apps={1965:(33,15,33),1966:(32,28,33),1967:(34,19,28),1968:(30,30,33),1969:(33,38,34),1970:(32,22,33),1971:(34,40,34),1972:(33,36,34),1973:(34,30,34),1974:(33,23,33),1975:(22,23,34),1976:(25,28,33),1977:(33,24,None),1978:(19,9,None)}
G=Z[Z.lg=='germany']; tg=pd.concat([G.assign(f=np.where(G.c==G.home,G.hgoal,G.vgoal))]).groupby(['Season','c']).f.agg(['sum','size']); lg=G.assign(f=np.where(G.c==G.home,G.hgoal,G.vgoal)).groupby('Season').f.mean(); ap=pd.DataFrame(apps,index=['穆场','穆球','贝场']).T; ap['拜仁进球']=[tg.loc[(y,'Bayern Munchen'),'sum'] for y in ap.index]; ap['占比']=ap.穆球/ap.拜仁进球; ap['联赛场均']=lg; print(ap.round(2)); print('合计',ap.穆场.sum(),ap.穆球.sum(),'场均',round(ap.穆球.sum()/ap.穆场.sum(),3),'占拜仁进球',round(ap.穆球.sum()/ap.拜仁进球.sum(),3),'1965-76缺阵 贝/穆',12*34-ap.贝场.sum(),12*34-ap.穆场.loc[:1976].sum())
gs=pd.read_csv('data/raw/intl/goalscorers.csv',parse_dates=['date']); gs=gs[gs.own_goal!=True]; print(gs[gs.scorer.str.contains('Beckenbauer|Gerd M',na=False)].groupby('scorer').size().to_dict())
bigT=['FIFA World Cup','UEFA Euro']; F=d[d.tournament.isin(bigT)][['date','home_team','away_team','tournament','ed','home_score','away_score']]; H=gs.merge(F,on=['date','home_team','away_team']); r=H.groupby('scorer').size().sort_values(ascending=False); pr=H[(H.date<'1980')].groupby('scorer').size().sort_values(ascending=False).head(6); print('世界杯+欧洲杯正赛进球 1980 年前',pr.to_dict())
# E 进球的比赛价值
mu=(era.home_score+era.away_score).mean()/2
def wp(l,mn,e):
    rem=max((90-mn)/90,0) if mn<=90 else max((120-mn)/90,0); rem=max(rem,.003); dl=np.polyval(pb,e); a,b=max(mu+dl/2,.15)*rem,max(mu-dl/2,.15)*rem; i=np.arange(12); P=np.outer(poisson.pmf(i,a),poisson.pmf(i,b)); D=l+i[:,None]-i[None]; return P[D>0].sum()+.5*P[D==0].sum()
allg=pd.read_csv('data/raw/intl/goalscorers.csv',parse_dates=['date']); X=[]
for (dt,h,a),q in allg[allg.date.between('1965-09-01','1977-03-31')].groupby(['date','home_team','away_team']):
    if 'Germany' not in(h,a): continue
    z=W[(W.date==dt)&(W.home_team==h)]; 
    if z.empty: continue
    z=z.iloc[0]; l=0
    for x in q.sort_values('minute').itertuples(): sg=1 if x.team=='Germany' else -1; w0,w1=wp(l,x.minute,z.e),wp(l+sg,x.minute,z.e); l+=sg; X.append((dt,h,a,z.tournament,x.scorer,x.minute,sg,w1-w0,x.own_goal))
X=pd.DataFrame(X,columns='date h a t scorer min sg wpa og'.split()); X=X[(X.sg==1)&(X.og!=True)]; X['大赛']=X.t.isin(bigT); print(X[X.scorer.str.contains('Beckenbauer|Gerd M')].groupby(['scorer','大赛']).wpa.agg(['size','sum','mean']).round(2)); print('西德大赛进球价值前6',X[X.大赛].groupby('scorer').wpa.agg(['size','sum']).nlargest(6,'sum').round(2).to_dict('index')); O['E']={k:v for k,v in X[X.大赛].groupby('scorer').wpa.sum().nlargest(8).items()}
print('大赛正赛出场',{n:int(W[W.tournament.isin(bigT)][c].sum()) for c,n in(('b','贝'),('m','穆'))})
# F 金球奖
NV={'twenty':20}; vt={1965:21,1966:22,1967:24,1968:25,1969:26,1970:26,1971:26,1972:25,1973:24,1974:26,1975:26,1976:26,1977:25,1978:26,1979:26}; R=[]
for y,v in vt.items():
    t=html.unescape(re.sub('<[^>]+>','',open(f'data/raw/logs/rsssf_poy{y%100}.html',encoding='latin1').read())); o={'y':y,'v':v}
    for n,rx in(('贝',r'Franz Beckenbauer.*?(?:Munich|Cosmos)\s+(\d+)'),('穆',r'Gerd M.ller.*?Munich\s+(\d+)')): m=re.search(rx,t); o[n]=int(m.group(1))/(15*v) if m else 0.
    R.append(o)
R=pd.DataFrame(R).set_index('y'); print(R.round(3).T.to_string()); df=(R.贝-R.穆).loc[1966:1976].values; rng=np.random.default_rng(1); bt=df[rng.integers(0,len(df),(5000,len(df)))].sum(1); print('得票占比合计',R[['贝','穆']].sum().round(3).to_dict(),'去掉最高一年',{c:round(R[c].sum()-R[c].max(),3) for c in('贝','穆')},'P(贝>穆)',(bt>0).mean(),'逐年胜负',int((R.贝>R.穆).sum()),int((R.贝<R.穆).sum())); O['F']=dict(t=R.reset_index().to_dict('records'),P=float((bt>0).mean()))
# G 触球价值
v=pd.read_pickle('data/vaep_actions.pkl'); L=pd.read_pickle('data/sb_hist_lu.pkl')
for mid in(3888720,3750180): q=v[v.mid==mid].groupby('pid').v.sum(); l=L[L.mid==mid].drop_duplicates('pid').set_index('pid'); q=q.to_frame('v').join(l[['name','team']]); q['rk']=q.v.rank(ascending=False); print(mid,q[q.name.str.contains('Beckenbauer|Gerhard M',na=False)].round(2).to_dict('records'),'对手',[t for t in q.team.dropna().unique()])
json.dump(O,open('output/bm.json','w'),ensure_ascii=False,default=float)
