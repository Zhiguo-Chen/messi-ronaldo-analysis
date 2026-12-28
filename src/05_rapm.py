"""RAPM：y = 主场优势 + 红牌 + 比分状态 + Σ主队球员 - Σ客队球员；岭回归=高斯先验贝叶斯，精确后验方差由共轭梯度求得
用法: 05_rapm.py {goal|xg|npxg} [cv|fit] """
import sys,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from scipy import sparse; from scipy.sparse.linalg import cg
kind,mode=sys.argv[1],sys.argv[2]; col={'goal':'gd','xg':'xgd','npxg':'npxgd'}[kind]
X=sparse.load_npz('data/seg_X.npz').astype(np.float64); R=pd.read_pickle('data/seg.pkl').reset_index(drop=True); pid=pd.read_pickle('data/seg_pid.pkl')
opt=dict(a.split('=') for a in sys.argv[3:]); 
k=(R[col].notna()&(R.mins>0)).values
if kind=='goal' and opt.get('big5')=='1': k&=R.xgd.notna().values
X=X[k];R=R[k].reset_index(drop=True); mn=np.asarray(abs(X).multiply(R.mins.values[:,None]).sum(0)).ravel(); keep=mn>=float(opt.get('minmin',300)); X=X[:,keep]; ids=pid.sort_values().index.values[keep]; mins=mn[keep]
w=R.mins.values/90.; y=R[col].values/w
F=np.c_[np.ones(len(R)),R.red.values,np.sign(R.lead.values),(abs(R.lead.values)>1)*np.sign(R.lead.values)]
pen0=np.full(F.shape[1],1e-3)
if opt.get('age')=='1':   # 年龄二次项：场上球员 (age-27)、(age-27)^2 之和
    P=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','date_of_birth'],parse_dates=['date_of_birth']).set_index('player_id').date_of_birth
    by=P.reindex(ids).pipe(lambda s:s.dt.year+s.dt.dayofyear/365.25).values; by=np.where(np.isnan(by),np.nanmean(by),by)
    yr=R.season.values+.9; A1=yr*np.asarray(X.sum(1)).ravel()-X@by-27*np.asarray(X.sum(1)).ravel()
    c=yr-27; A2=c**2*np.asarray(X.sum(1)).ravel()-2*c*(X@by)+X@(by**2); F=np.c_[F,A1/10,A2/100]; pen0=np.r_[pen0,1e-3,1e-3]
Z=sparse.hstack([X,sparse.csr_matrix(F)]).tocsr(); p=X.shape[1]
def solve(Z,w,y,lam,rhs=None,x0=None):
    pen=np.r_[np.full(p,lam),pen0]; W=sparse.diags(w); G=(Z.T@W@Z).tocsr()+sparse.diags(pen); b=Z.T@(w*y) if rhs is None else rhs
    Mi=sparse.diags(1/G.diagonal()); x,i=cg(G,b,x0=x0,rtol=1e-7,maxiter=3000,M=Mi); assert i==0; return x,G,Mi
gm=pd.factorize(R.game_id)[0]
if mode=='cv':
    rng=np.random.default_rng(0); f=rng.integers(0,3,gm.max()+1)[gm]; out={}
    for lam in [float(v) for v in opt.get("grid","60,120,240").split(",")]:
        s=0
        for q in (range(1) if len(R)>3e5 else range(3)):
            tr=f!=q; x,_,_=solve(Z[tr],w[tr],y[tr],lam); s+=(w[~tr]*(y[~tr]-Z[~tr]@x)**2).sum()/w[~tr].sum()
        out[lam]=round(s,5)
    print(kind,opt,'CV mse',out)
else:
    lam=float(opt['lam']); x,G,Mi=solve(Z,w,y,lam); s2=(w*(y-Z@x)**2).sum()/len(y)
    D=pd.DataFrame(dict(player_id=ids,rapm=x[:p],mins=mins)); names=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','name','position','date_of_birth']); D=D.merge(names,on='player_id',how='left')
    star={28003:'Messi',8198:'Ronaldo',27992:'Modric',31909:'Kroos',18922:'Benzema',25557:'Ramos',44352:'Suarez',68290:'Neymar',7600:'Iniesta',65230:'?',38253:'Lewandowski',342229:'Mbappe'}
    ix={i:n for n,i in enumerate(ids)}; V={}
    for s in [28003,8198]:
        e=np.zeros(Z.shape[1]); e[ix[s]]=1; V[s],_=cg(G,e,rtol=1e-6,maxiter=3000,M=Mi)
    m,r=ix[28003],ix[8198]; vm,vr,c=s2*V[28003][m],s2*V[8198][r],s2*V[28003][r]; d=x[m]-x[r]; sd=np.sqrt(vm+vr-2*c)
    from scipy.stats import norm
    q=D[D.mins>=5000]; pc=lambda v:(q.rapm<v).mean()*100
    print(f"[{kind} {opt}] n_seg={len(y)} players={p} s2={s2:.2f} covs={np.round(x[p:],3)}\n Messi {x[m]:.3f}±{vm**.5:.3f} pct {pc(x[m]):.2f} mins {mins[m]:.0f} | Ronaldo {x[r]:.3f}±{vr**.5:.3f} pct {pc(x[r]):.2f} mins {mins[r]:.0f} | diff {d:.3f}±{sd:.3f} P(M>R)={norm.cdf(d/sd):.3f}")
    print('  top15 (>=10000min):',', '.join(f'{a} {b:.2f}' for a,b in D[D.mins>=10000].nlargest(15,'rapm')[['name','rapm']].values)); 
    z=D[D.name.isin(['Luka Modrić','Toni Kroos','Karim Benzema','Sergio Ramos','Andrés Iniesta','Neymar','Luis Suárez','Sergio Busquets','Gareth Bale','Casemiro','Marcelo','Xavi','Jordi Alba','Gerard Piqué'])&(D.mins>4000)]; print('  mates:',', '.join(f'{a} {b:.2f}({pc(b):.0f})' for a,b in z.sort_values('rapm',ascending=False)[['name','rapm']].values))
    main={'goal':120.,'xg':480.,'npxg':480.}[kind]; tag='_'.join([kind]+[f'{a}{b}' for a,b in opt.items() if a!='lam' or lam!=main]); D.sort_values('rapm',ascending=False).to_csv(f'output/rapm_{tag}.csv',index=False)   # 非主规格的 lambda 写进文件名，避免覆盖
    import json; json.dump(dict(messi=x[m],messi_sd=vm**.5,ronaldo=x[r],ronaldo_sd=vr**.5,diff=d,sd=sd,p=float(norm.cdf(d/sd)),pct_m=pc(x[m]),pct_r=pc(x[r]),lam=lam),open(f'output/rapm_{tag}.json','w'))
