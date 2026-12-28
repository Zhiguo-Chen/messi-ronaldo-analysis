"""梅西 vs 内马尔 联合估计：设定与 38 相同，目标只能用"2013/14 以后"（内马尔此前不在欧洲）；三人都不参与拟合。用法 {week|r1|r2}"""
import sys,itertools,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from joint_lib import *
sp=sys.argv[1]; d=load(sp); FO={'梅西':28003,'内马尔':68290,'C罗':8198}; ix={k:np.where(d['ids']==v)[0][0] for k,v in FO.items()}; rng=np.random.default_rng(17); s38=open('src/38_unblind.py').read(); exec([l for l in s38.split('\n') if l.startswith('SETS=')][0]); exec('def draws'+s38.split('def draws')[1].split('def run')[0]); rows=[]
def run(P,use,npos,tail,N=4000):
    o={}
    for k,i in ix.items(): y,e,W=comb(d['Y'][:,i][:,use][:,None],d['E'][:,i][:,use][:,None]); o[k]=draws(y[0],W[:,0],np.r_[1.,d['str'][i],np.zeros(npos-1)],P,use,tail,N)[:,0]
    return o
def put(o,*t):
    for a,b in(('梅西','内马尔'),('梅西','C罗'),('C罗','内马尔')): D=o[a]-o[b]; rows.append((*t,a+'-'+b,o[a].mean(),o[b].mean(),D.mean(),D.std(),(D>0).mean()))
for (pn,pops),mn in itertools.product(POPS.items(),(60,100)):
    s=select(d,pops,mn)&~np.isin(d['ids'],list(FO.values())); Z=design(d,pops)
    for sn,use in SETS.items():
        use=list(use)
        if 0 not in use: continue
        P=fit(d['Y'][:,s],d['E'][:,s],Z[s],use); [put(run(P,use,len(pops),t),pn,mn,sn,'t4' if t else '正态') for t in(False,True)]
        if pn=='攻击手' and mn==60 and sn=='全部':
            idx=np.where(s)[0]
            for _ in range(100): q=rng.choice(idx,len(idx)); put(run(fit(d['Y'][:,q],d['E'][:,q],Z[q],use,60),use,1,False,200),pn,mn,'主设定重抽样','正态')
pd.DataFrame(rows,columns='pop mn set tl pair a b d sd p'.split()).to_pickle(f'data/ny_joint_{sp}.pkl'); print(sp,'完成',len(rows))
