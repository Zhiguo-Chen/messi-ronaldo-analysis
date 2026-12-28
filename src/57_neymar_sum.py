"""汇总 梅西 vs 内马尔"""
import json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); O={}; rng=np.random.default_rng(57)
R=pd.concat([pd.read_pickle(f'data/ny_joint_{s}.pkl').assign(split=s) for s in('week','r1','r2')])
for p in R.pair.unique():
    b=R[(R.pair==p)&(R['set']=='主设定重抽样')]; M=R[(R.pair==p)&(R['set']!='主设定重抽样')]; D=np.concatenate([rng.normal(d,s,100) for d,s in zip(b.d,b.sd)]); O[p]=dict(a=b.a.mean(),b=b.b.mean(),d=D.mean(),sd=D.std(),p=(D>0).mean(),lo=np.percentile(D,2.5),hi=np.percentile(D,97.5),n=len(M),pmin=M.p.min(),pmax=M.p.max(),未决=((M.p>.25)&(M.p<.75)).mean(),倾向前者=((M.p>=.75)&(M.p<.95)).mean(),强前者=(M.p>=.95).mean(),倾向后者=((M.p<=.25)&(M.p>.05)).mean(),强后者=(M.p<=.05).mean()); print('影响力 2013/14后',p,{k:round(float(v),3) for k,v in O[p].items()})
def tab(f,ttl,wins=None):
    q=pd.read_json(f).dropna(subset=['m']); q=q[q['metric']!='点球超出预期']; q=q if wins is None else q[q.win.isin(wins)]; print('\n',ttl,'格子',len(q),'梅西≥95%',(q.p>=.95).sum(),'梅西领先',(q.m>q.r).sum(),'内马尔≥95%',(q.p<=.05).sum(),'内马尔领先',(q.r>q.m).sum()); O[ttl]=dict(n=len(q),m95=int((q.p>=.95).sum()),n95=int((q.p<=.05).sum()),mlead=int((q.m>q.r).sum())); print(q[q.metric.isin(['非点球进球','助攻','非点球进球+助攻','进球+助攻'])&(q.den=='每90分钟')].round(2)[['scope','win','metric','m','r','p']].to_string(index=False)); print('内马尔占优的格子',q[q.p<=.25][['scope','win','metric','den','m','r','p']].round(2).values.tolist())
tab('output/ny_out.json','同源（两人都用 Transfermarkt）',['2013/14以后','26–35岁','同队六季']); tab('output/ny_outfull.json','梅西全记录',['23–32岁','全生涯'])
# 夺冠贡献
n=pd.read_pickle('data/ny_cwpa.pkl'); bd=pd.Timestamp('1992-02-05'); d=pd.read_pickle('data/wowy_neymar.pkl'); d['age']=(d.date-bd).dt.days/365.25; CT=np.array([19,22.5,25.5,28.5,31.5,35]); b=[0,21,24,27,30,33,45]; PR=np.array([.15,.75,1.23,1.58,1.27,1.02]); w=pd.read_csv('output/wowy_all_players.csv').set_index('player_id'); lev=float(w.loc[68290].y_ms); ps=[]
for i in range(6):
    q=d[(d.age>=b[i])&(d.age<b[i+1])]; p0=PR[i]*lev/PR.mean()
    if q.s.sum()<5 or (1-q.s).sum()<3: ps.append(p0); continue
    G=(q.season.astype(str)+q.club).values; X=q[['s','t','y_ms']].astype(float); X=(X-X.groupby(G).transform('mean')).values; I=np.linalg.pinv(X[:,:2].T@X[:,:2]); c=I@X[:,:2].T@X[:,2]; e=X[:,2]-X[:,:2]@c; v=(I@(X[:,:2].T*e**2)@X[:,:2]@I)[0,0]; ps.append((c[0]/v+p0/.06**2)/(1/v+1/.06**2))
ps=np.clip(ps,.01,None); f=lambda ag:np.where(ag<=36,np.interp(ag,CT,ps),ps[-1]*np.clip(1-(ag-36)*.12,.3,1)); s=d[d.s==1]; n['shape']=f(n.age.values)/float(f(s.age.values).mean()); n['ex']=n.shr*n.exp*n.avg; n['who']='neymar'; m=pd.read_pickle('data/cwpa_final2.pkl'); m=m[m.who=='messi']; rho=json.load(open('output/cwpa.json'))['rho']; print('\n赔率口径首发效应',{k:round(float(w.loc[i].y_ms),3) for k,i in(('梅西',28003),('内马尔',68290))},'内马尔分段',np.round(ps,3))
A=pd.concat([m,n]); A['u']=A.A1*A['shape']; A['c']=A.real-rho*A.ex; A['cg']=A.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'}); J=O['梅西-内马尔']; N=20000; mu=rng.normal((J['a']+J['b'])/2,.064,N); df=rng.normal(J['d'],J['sd'],N); kp=rng.uniform(.1,.4,N)
def tot(k,nm):
    r={}
    for a,sg in(('messi',1),('neymar',-1)): q=A[k&(A.who==a)]; r[a]=np.clip(mu+sg*df/2,0,None)*q.u.sum()+kp*q.c.sum(); r[a+'n']=len(q)
    O['冠军 '+nm]=[r['messi'].mean(),r['neymar'].mean(),(r['messi']>r['neymar']).mean(),r['messin'],r['neymarn'],100*r['messi'].mean()/r['messin'],100*r['neymar'].mean()/r['neymarn'],((r['messi']/r['messin'])>(r['neymar']/r['neymarn'])).mean()]; print('夺冠贡献',nm,'梅西/内马尔/P',np.round(O['冠军 '+nm][:3],2),'场次',O['冠军 '+nm][3:5],'每百场',np.round(O['冠军 '+nm][5:],3))
cl=A.cg.isin(['联赛','欧冠']); win=(cl&A.season.between(2013,2022))|(~cl&(A.date>='2013-08')); tot(A.date.notna(),'各自全部（内马尔不含桑托斯）'); tot(win,'2013/14 以后'); [tot(win&(A.cg==c),'2013/14 以后 '+c) for c in('联赛','欧冠','世界杯','洲际')]
# 触球价值与身价、模型无关的简单对照
a=pd.read_pickle('data/dry_R.pkl'); 
for c in('S1','S2'): r=a[c].rank(ascending=False); print('触球价值 2015/16 西甲(未通过检验)',c,{k:(int(r[i]),round(float(a.loc[i,c]),3)) for k,i in(('梅西',28003),('内马尔',68290))},'共',len(a))
json.dump(O,open('output/neymar.json','w'),ensure_ascii=False,default=float)
