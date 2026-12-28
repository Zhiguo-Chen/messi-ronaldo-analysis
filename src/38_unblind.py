"""按写定方案对两人跑全部设定；过关检验未通过，所以这些数字只公布、不作结论。用法: 38_unblind.py {week|r1|r2}"""
import sys,json,hashlib,itertools,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from joint_lib import *
b=open('联合估计方案.md','rb').read().split('\n---\n# 执行记录'.encode())[0]; assert hashlib.sha256(b).hexdigest()==open('output/protocol_hash.txt').read().split()[0] ,'方案正文被改动'
sp=sys.argv[1]; d=load(sp); foc=np.array([np.where(d['ids']==f)[0][0] for f in FOCAL]); er=load('era'); rng=np.random.default_rng(17); BD=[pd.Timestamp('1987-06-24'),pd.Timestamp('1985-02-05')]; WH=['messi','ronaldo']; LG=['La Liga','Premier League','Serie A','Ligue 1']
def seg(w,lo,hi,byage):   # 生涯记录里某一段的 gd/ms/ga
    q=pd.read_pickle(f'data/wowy_{WH[w]}.pkl'); a=(q.date-BD[w]).dt.days/365.25; q=q[(a>=lo)&(a<hi)] if byage else q[(q.season>=lo)&(q.season<=hi)]; g=(q.season.astype(str)+q.club).values; M=q[['s','t','y_gd','y_ms']].astype(float); M=(M-M.groupby(g).transform('mean')).values; t=M[:,1]; s=M[:,0]-t*(t@M[:,0])/(t@t); e=s@s
    c=pd.read_csv(f'data/career_{WH[w]}.csv',parse_dates=['date']); c=c[c.comp.isin(LG)&(c.mins>0)]; a=(c.date-BD[w]).dt.days/365.25; ss=np.where(c.date.dt.month>=7,c.date.dt.year,c.date.dt.year-1); c=c[(a>=lo)&(a<hi)] if byage else c[(ss>=lo)&(ss<=hi)]; m=c.mins.clip(upper=90).sum()/90
    y=np.full(6,np.nan); E=np.zeros(6); y[0],y[1],y[5]=s@M[:,2]/e,s@M[:,3]/e,(c.goals-c.pens+c.assists).sum()/m; E[[0,1,5]]=e,e,m; return y,E,q.y_ms.mean(),int(q.s.sum())
PRE=[seg(w,2000,2012,False) for w in(0,1)]; AG={k:[seg(w,*k,True) for w in(0,1)] for k in((23,33),(26,36))}
SETS={'全部':range(6)}|{f'去掉{m}':[j for j in range(6) if j!=i] for i,m in enumerate(MS)}|{'只留gd+rg':[0,2],'不用赔率':[0,2,3,4,5],'不用产出':[0,1,2,3]}; POPS={'攻击手':['Attack'],'攻击手+中场':['Attack','Midfield'],'全部场上球员':['Attack','Midfield','Defender']}
def draws(y,W,z,P,use,tail,N):
    """单段后验抽样 (N,J)；tail=True 用 t(4) 真实水平"""
    B,S,v,rho=P; C=errcov(W[:,None,:],v,rho)[0]; mu=z@B; r=np.where(W.sum(0)>0,np.nan_to_num(y)-mu,0); ms=np.array([1.]) if not tail else .5*4/np.quantile(np.random.default_rng(1).chisquare(4,200000),(np.arange(24)+.5)/24); lw=[];pm=[]
    for m in ms: K=m*S@np.linalg.inv(m*S+C); lw.append(-.5*(np.linalg.slogdet(m*S+C)[1]+r@np.linalg.solve(m*S+C,r))); pm.append((mu+K@r,m*S-K@S*m))
    w=np.exp(np.array(lw)-max(lw)); k=rng.choice(len(ms),N,p=w/w.sum()); o=np.empty((N,len(use)))
    for q in np.unique(k): i=k==q; o[i]=rng.multivariate_normal(pm[q][0],(pm[q][1]+pm[q][1].T)/2,i.sum(),check_valid='ignore')
    return o
def run(P,use,npos,kap,tail,N=4000):
    out={}; T={}
    if 0 not in use: return None
    zf=lambda st:np.r_[1.,st,np.zeros(npos-1)]; W2=[]
    for w in(0,1):
        i=foc[w]; Y,E=d['Y'][:,i][:,use],d['E'][:,i][:,use]; y,e,W=comb(Y[:,None],E[:,None]); post_=draws(y[0],W[:,0],zf(d['str'][i]),P,use,tail,N); T['后',w]=post_[:,0]; yp,ep,st,n1=PRE[w]; Wp=np.zeros((2,len(use))); Wp[0]=np.where(np.isfinite(yp[use]),ep[use],0); pre=draws(yp[use],Wp,zf(st),P,use,tail,N)[:,0]; n2=d['n1'][i]
        # 两段真实水平相关 κ：用条件均值近似（两段独立后验 → 按 κ 向共同值收拢）
        va,vb=pre.var(),T['后',w].var(); S0=P[1][0,0]; J=np.linalg.inv(np.linalg.inv(np.array([[S0,kap*S0],[kap*S0,S0]]))+np.diag([max(1/va-1/S0,0),max(1/vb-1/S0,0)])); mp=np.array([zf(st)@P[0][:,0],zf(d['str'][i])@P[0][:,0]]); la=np.array([(pre.mean()-mp[0])/va,(T['后',w].mean()-mp[1])/vb]); mm=mp+J@la; q=rng.multivariate_normal(mm,J,N) if not tail else np.c_[pre,T['后',w]]; T['全',w]=(q*np.array([n1,n2])).sum(1)/(n1+n2)
        for k,v in AG.items(): ya,ea,sa,_=v[w]; Wa=np.zeros((2,len(use))); Wa[0]=np.where(np.isfinite(ya[use]),ea[use],0); T[k,w]=draws(ya[use],Wa,zf(sa),P,use,tail,N)[:,0]
    for nm,k in (('全生涯','全'),('2013/14以后','后'),('23-32岁',(23,33)),('26-35岁',(26,36))): D=T[k,0]-T[k,1]; out[nm]=[float(T[k,0].mean()),float(T[k,1].mean()),float(D.mean()),float(D.std()),float((D>0).mean())]
    return out
rows=[]; main=None
for (pn,pops),mn in itertools.product(POPS.items(),(60,100)):
    s=select(d,pops,mn)&~np.isin(d['ids'],FOCAL); Z=design(d,pops); se=select(er,pops,mn)&~np.isin(er['ids'],FOCAL)
    for sn,use in SETS.items():
        use=list(use)
        if 0 not in use: rows.append((pn,mn,sn,'—','跳过(无目标测量)',*[np.nan]*5)); continue
        P=fit(d['Y'][:,s],d['E'][:,s],Z[s],use); r=er['Y'][:,se][:,:,use]-(design(er,pops)[se]@P[0])[None]; k_=[np.nanmean(r[0,:,j]*r[1,:,j])/P[1][j,j] for j in range(len(use)) if use[j] not in(0,)]; kap=float(np.clip(np.median(k_),0,.99))
        for tail in(False,True):
            o=run(P,use,len(pops),kap,tail); [rows.append((pn,mn,sn,'t4' if tail else '正态',nm,*v)) for nm,v in o.items()]
        if pn=='攻击手' and mn==60 and sn=='全部':
            Bt=[]; idx=np.where(s)[0]
            for _ in range(200): q=rng.choice(idx,len(idx)); Pb=fit(d['Y'][:,q],d['E'][:,q],Z[q],use,60); o=run(Pb,use,1,kap,False,100); Bt.append(None); rows.append((pn,mn,'主设定重抽样','正态','全生涯',*o['全生涯']))
            print(sp,'κ',round(kap,2),'两人测量值(两半合并)',{w:dict(zip(MS,np.round(comb(d['Y'][:,foc],d['E'][:,foc])[0][i],3))) for i,w in enumerate(WH)}); print('  2012/13以前',{w:dict(zip(MS,np.round(PRE[i][0],3))) for i,w in enumerate(WH)})
R=pd.DataFrame(rows,columns='pop mn set tail target m r d sd p'.split()); R['split']=sp; R.to_pickle(f'data/multiverse_{sp}.pkl')
