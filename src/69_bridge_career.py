"""桥三、桥四：逐季影响 δ_s（2014 前用进球助攻换算接上）→ 逐场 × 夺冠杠杆 → 生涯"""
import sys,json; sys.path.insert(0,'src'); from bridge_lib import *; from importlib import import_module; MF=import_module('67_bridge_focal')
YR=MF.YR; O=json.load(open('output/bridge_focal.json')); rng=np.random.default_rng(69); LG=['La Liga','Premier League','Serie A','Ligue 1']; BY={'messi':1987.48,'ronaldo':1985.10,'neymar':1992.10}; WN={'messi':'梅西','ronaldo':'C罗','neymar':'内马尔'}; J={'messi':0,'ronaldo':1,'neymar':2}; c=.5
FD=Fit(YR,'D',False); od=FD.solve(200,1000); FBm=Fit(YR,'B',False); ob=FBm.solve(400,20000)
mu={};sd={}
for k in('goals','assists'):
    q=Z0[Z0.season.between(2014,2022)&(Z0.g!='GK')&(Z0.tmin>0)]; v=q[k]/q.tmin*90; mu[k]=np.average(v,weights=q.tmin); z=q.tmin>=900; sd[k]=np.sqrt(np.average((v[z]-np.average(v[z],weights=q.tmin[z]))**2,weights=q.tmin[z]))
bB=ob['beta']; cfm={k:ZS[(ZS.g=='CF')&(ZS['m_'+k]>0)].pipe(lambda q:np.average(q[k],weights=q['m_'+k])) for k in('goals','assists')}
def dB(tab,by,s):
    """tab: 季→(goals,assists,mins)；返回该季进球助攻口径 δ（含年龄项）"""
    w=np.array([.75**abs(t-s)*tab[t][2] for t in tab]); f=[]
    for i,k in enumerate(('goals','assists')): z=np.array([np.clip((tab[t][i]/max(tab[t][2],1)*90-mu[k])/sd[k],-8,12) for t in tab]); f.append((w@z+900*cfm[k])/(w.sum()+900))
    a=(np.clip(s+.6-by,16,40)-27)/5; return c*(f[0]*bB[0]+f[1]*bB[1]+a*bB[-2]+a*a*bB[-1])
S={}
for w in J:
    q=pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']); q=q[q.comp.isin(LG)&(q.mins>0)]; q['s']=np.where(q.date.dt.month>=7,q.date.dt.year,q.date.dt.year-1); k=q.groupby('s')[['goals','assists','mins','pens']].sum(); k=k[k.mins>200]; tab={int(s):(r.goals,r.assists,r.mins) for s,r in k.iterrows()}; dD={int(s):d for s,d,_ in O['per'][WN[w]]}; ov=[s for s in range(2014,2018) if s in dD and s in tab]; off=np.mean([dD[s]-dB(tab,BY[w],s) for s in ov]); f=MF.f[FOC[J[w]]]; xq=Z0[(Z0.tm==FOC[J[w]])&Z0.npxg.notna()&(Z0.umin>300)].set_index('season'); xv=xq.npxg*xq.index.map(MF.T.FAC)/xq.umin*90; raw=xq.npg.sum()/(xq.npxg*xq.index.map(MF.T.FAC)).sum(); vol={s:(float(xv[s]) if s in xv.index else (k.goals[s]-k.pens[s])/k.mins[s]*90/raw) for s in tab}; ff={s:f*np.average([vol[t] for t in tab],weights=[.6**abs(t-s)*tab[t][2] for t in tab]) for s in tab}; print(w,'把握系数',round(f,3),'进球/xG',round(raw,3))   # 2014 起用真实 xG；之前用进球÷他自己的进球/xG 比
    S[w]=pd.DataFrame([dict(s=s,age=s+.6-BY[w],mins=tab[s][2],ch=dD.get(s,dB(tab,BY[w],s)+off),fin=ff[s],pre=s not in dD) for s in sorted(tab)]); S[w]['d']=S[w].ch+S[w].fin
# 接缝误差：别的攻击手身上，“细分口径 − 进球助攻口径”隔几年会漂多少
A={t:(feats(t,YR,'D')@od['beta'],feats(t,YR,'B')@ob['beta']) for t in(2015,2021)}; mn=lambda a,b:Z0[Z0.season.between(a,b)].groupby('tm').tmin.sum().reindex(PID).fillna(0).values; e=(mn(2014,2016)>=3000)&(mn(2020,2022)>=3000)&np.isin(GV,['AM','CF']); dr=c*((A[2015][0]-A[2015][1])-(A[2021][0]-A[2021][1]))[e]; sp=float(dr.std()); print('接缝误差',round(sp,3),'人数',e.sum())
V=np.array(O['cov']); N=20000; cs=rng.normal(1,.2,N); G=rng.multivariate_normal(np.zeros(3),V,N); FE=rng.normal(size=(N,3)); SE=rng.normal(size=(N,3))*sp
def draw(w):   # (季, N)
    j=J[w]; q=S[w]; fs=O['fin'][1][j]/max(abs(O['fin'][0][j]),1e-9) if abs(O['fin'][0][j])>1e-9 else 0; sdf=O['fin'][1][j]; return q.ch.values[:,None]*cs+G[:,j]+FE[:,j]*sdf*np.where(q.pre,1.5,1)[:,None]+q.fin.values[:,None]+np.where(q.pre,1,0)[:,None]*SE[:,j]
D={w:draw(w) for w in S}; R={'series':{w:S[w].assign(lo=np.percentile(D[w],2.5,axis=1),hi=np.percentile(D[w],97.5,axis=1)).round(4).to_dict('records') for w in S},'splice':sp,'cmp':{}}
def cmp(a,b,fa,nm):
    x,y=[(D[w][fa(S[w]).values]*S[w].mins[fa(S[w])].values[:,None]).sum(0)/S[w].mins[fa(S[w])].sum() for w in(a,b)]; d=x-y; r=[float(x.mean()),float(y.mean()),float(d.mean()),float(d.std()),float((d>0).mean()),*map(float,np.percentile(d,[2.5,97.5]))]; R['cmp'][f'{WN[a]}-{WN[b]} {nm}']=r; print(f'{WN[a]}-{WN[b]}',nm,np.round(r,3).tolist())
_l=[(D[w]*S[w].mins.values[:,None]).sum(0)/S[w].mins.sum() for w in('messi','ronaldo')]; R['lvl']=dict(sd=[float(v.std()) for v in _l],rho=float(np.corrcoef(*_l)[0,1])); print('生涯平均的误差与相关',R['lvl'])
for nm,fa in(('全生涯',lambda q:q.s>0),('23–32岁',lambda q:q.age.between(23,33)),('26–35岁',lambda q:q.age.between(26,36)),('2014年前',lambda q:q.pre),('2014年后',lambda q:~q.pre),('同在西甲九季',lambda q:q.s.between(2009,2017))): cmp('messi','ronaldo',fa,nm)
cmp('messi','neymar',lambda q:q.s>=2013,'2013年后'); print(S['messi'][['s','ch','fin','d']].round(3).T.to_string()); print(S['ronaldo'][['s','ch','fin','d']].round(3).T.to_string())
# 夺冠贡献
Z=pd.read_pickle('data/cwpa_final2.pkl'); n=pd.read_pickle('data/ny_cwpa.pkl'); n['who']='neymar'; n['ex']=n.shr*n.exp*n.avg; Z=pd.concat([Z,n]); rho=json.load(open('output/cwpa.json'))['rho']; Z['cg']=Z.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'}); Z['c']=Z.real-rho*Z.ex; Z['ss']=np.where(Z.date.dt.month>=7,Z.date.dt.year,Z.date.dt.year-1); kp=rng.uniform(.1,.4,N); CP=['联赛','欧冠','世界杯','洲际']
def tot(w,cg,since=0):
    q=Z[(Z.who==w)&(Z.cg==cg)&(Z.ss>=since)]; ix=np.array([int(np.argmin(abs(S[w].s.values-y))) for y in q.ss]); u=np.bincount(ix,q.A1.values,len(S[w])); return np.clip(u@D[w],0,None)+kp*q.c.sum(),len(q)
Tt={(w,g):tot(w,g)[0] for w in('messi','ronaldo') for g in CP}; R['title']={}
def put(nm,x,y): d=x-y; R['title'][nm]=[float(x.mean()),float(y.mean()),float((d>0).mean()),*map(float,np.percentile(d,[2.5,97.5]))]; print('夺冠贡献',nm,np.round(R['title'][nm],2).tolist())
for g in CP: put(g,Tt['messi',g],Tt['ronaldo',g])
for nm,wt in(('一样重',(1,1,1,1)),('金球奖权重',(1,2.5,3,2.5)),('稀缺度权重',(1,4,18,14)),('只算俱乐部',(1,1,0,0)),('不算世界杯',(1,2.5,0,2.5))): put(nm,*[sum(a*Tt[w,g] for a,g in zip(wt,CP)) for w in('messi','ronaldo')])
x=[sum(tot(w,g,2013)[0] for g in CP) for w in('messi','neymar')]; put('梅西对内马尔 2013年后',*x)
W=rng.dirichlet(np.ones(4),5000); a,b=[np.array([Tt[w,g].mean() for g in CP]) for w in('messi','ronaldo')]; R['share']=float(((W@a)>(W@b)).mean()); print('随机奖杯权重 梅西领先',round(R['share'],3))
Z['dl']=[float(S[w].d.values[np.argmin(abs(S[w].s.values-y))]) for w,y in zip(Z.who,Z.ss)]; Z['T']=Z.A1*Z.dl+.25*Z.c; Z.to_pickle('data/cwpa_bridge.pkl'); json.dump(R,open('output/bridge_career.json','w'),ensure_ascii=False)
