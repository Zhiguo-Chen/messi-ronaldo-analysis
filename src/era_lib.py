"""甲段模型：每场机会差 = 首发十一人 (zβ + r) 之和的差 + 主场。规则见 分时段同尺子方案.md"""
import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from scipy import sparse; from scipy.linalg import cho_factor,cho_solve
F11=['goals','assists','son','soff','blocked','head','crs','corner','fld','fls','card']; SETS={'A':[],'B':['goals','assists'],'T':F11}; FOC=[28003,8198,68290]; GR=['GK','CB','FB','CM','AM','CF']; SEAS=list(range(2008,2016))
M=pd.read_pickle('data/era_M.pkl').reset_index(drop=True); X=pd.read_pickle('data/era_xi.pkl'); E=pd.read_pickle('data/era_ev.pkl'); PL=pd.read_pickle('data/era_pl.pkl'); PL=PL[PL.index.isin(X.pid)]; PID=PL.index.values; IX={p:i for i,p in enumerate(PID)}; GV=PL.g.values; DOB=pd.to_datetime(PL.dob).dt.year.values+pd.to_datetime(PL.dob).dt.month.values/12.; TM=PL.tm.values; fi=[int(np.where(TM==t)[0][0]) for t in FOC]
_x=X[X.pid.isin(PID)]; fcs={(s,t) for i in fi for s,t in zip(*[_x[_x.pid==PID[i]].assign(t=np.where(_x[_x.pid==PID[i]].home,_x[_x.pid==PID[i]].h,_x[_x.pid==PID[i]].a))[c] for c in('s','t')])}
FM=np.array([(s,h) in fcs or (s,a) in fcs for s,h,a in zip(M.s,M.h,M.a)]); MI=pd.Series(np.arange(len(M)),index=M.id); r_=MI.reindex(_x.id).values; c_=_x.pid.map(IX).values; hm=_x.home.values
H=sparse.csr_matrix((np.ones(hm.sum()),(r_[hm],c_[hm])),shape=(len(M),len(PID))); A=sparse.csr_matrix((np.ones((~hm).sum()),(r_[~hm],c_[~hm])),shape=(len(M),len(PID))); XD=(H-A).tocsr(); OK=M.y.notna().values; Y=M.y.fillna(0).values; S=M.s.values
# 逐季个人数据：只用有事件的比赛里的首发；每 90 分钟≈每场首发；按季标准化
ev=_x[_x.id.isin(M.id[M.ev])].merge(E.rename(columns={'mid':'id'}),on=['id','pid'],how='left').fillna(0); N=ev.groupby(['pid','s']).size().rename('n'); Q=ev.groupby(['pid','s'])[F11+['pens']].sum().join(N).reset_index(); Q['i']=Q.pid.map(IX); Q['g']=GV[Q.i.values]
Z=Q[['i','s','n','g']].copy()
for c in F11:
    v=(Q[c]/Q.n).values; o=np.full(len(Q),0.)
    for s in Q.s.unique(): k=((Q.s==s)&(Q.g!='GK')).values; w=Q.n.values[k]; mu=np.average(v[k],weights=w); kk=k&(Q.n.values>=10); sd=np.sqrt(np.average((v[kk]-np.average(v[kk],weights=Q.n.values[kk]))**2,weights=Q.n.values[kk])); o[k]=np.clip((v[k]-mu)/max(sd,1e-9),-8,12)
    Z[c]=o
def feats(t,allowed,fs,K=10.,rec=.75,shuffle=None,incl=False):
    cs=SETS[fs]; q=Z[Z.s.isin([s for s in allowed if s!=t or incl])]; i=q.i.values; w=q.n.values*rec**(np.maximum(abs(q.s.values-t)-(0 if incl else 1),0)); b=np.bincount(i,w,len(PID)); F=[]
    for c in cs:
        a=np.bincount(i,w*q[c].values,len(PID)); pm={g:a[GV==g].sum()/max(b[GV==g].sum(),1e-9) for g in GR}; p0=np.array([pm[g] for g in GV]); F.append(np.where(GV=='GK',0,(a+K*p0)/(b+K)))
    F=np.array(F).T.reshape(len(PID),len(cs))
    if shuffle is not None:
        for g in GR: k=np.where(GV==g)[0]; F[k]=F[shuffle.permutation(k)]
    ag=np.nan_to_num(np.clip(t+.6-DOB,16,40),nan=26.)-27; return np.c_[F,*[(GV==g)*1. for g in GR if g!='CM'],ag/5,(ag/5)**2]
class Fit:
    def __init__(s,seasons,fs,shuffle=None,nofoc=True,minn=4):
        k=OK&np.isin(S,seasons)&(~FM if nofoc else True); Xk=XD[k]; y=Y[k]; sk=S[k]; mn=np.asarray(abs(Xk).sum(0)).ravel(); s.kp=np.where(mn>=minn)[0]; s.mn=mn; XR=Xk[:,s.kp]; B=np.zeros((k.sum(),len(SETS[fs])+7)); s.seasons=list(seasons); s.fs=fs
        for t in seasons: q=sk==t; B[q]=Xk[q]@feats(t,seasons,fs,shuffle=shuffle)
        B=np.c_[B,np.ones(len(B))]; s.nz=B.shape[1]-1; s.Grr=(XR.T@XR).toarray(); s.GrF=np.asarray(XR.T@B); s.GFF=B.T@B; s.br=XR.T@y; s.bF=B.T@y; s.yy=y@y; s.n=len(y); s.lr=None
    def solve(s,lr,lb):
        pen=np.r_[np.full(s.nz,float(lb)),1e-3]; o={}
        if lr:
            if s.lr!=lr: s.c=cho_factor(s.Grr+lr*np.eye(len(s.kp)),lower=True); s.K=cho_solve(s.c,s.GrF); s.kb=cho_solve(s.c,s.br); s.lr=lr
            cf=cho_factor(s.GFF+np.diag(pen)-s.GrF.T@s.K); f=cho_solve(cf,s.bF-s.GrF.T@s.kb); rr=s.kb-s.K@f
        else: cf=cho_factor(s.GFF+np.diag(pen)); f=cho_solve(cf,s.bF); rr=np.zeros(len(s.kp))
        o.update(beta=f[:s.nz],f=f,cf=cf,r=np.zeros(len(PID))); o['r'][s.kp]=rr; o['s2']=(s.yy-f@s.bF-rr@s.br)/s.n; return o
    def delta(s,o,t,part='all',shuffle=None):
        zz=feats(t,s.seasons,s.fs,shuffle=shuffle); n=len(SETS[s.fs]); return (zz[:,:n]@o['beta'][:n] if part=='ind' else zz@o['beta'])+(o['r'] if part=='all' else 0)
def score(dl,s):
    k=OK&(S==s)&~FM; q=M[k]; h,a=H[k]@dl,A[k]@dl; y=Y[k]; hadv=y.mean(); n=len(q); t=np.r_[q.h.values,q.a.values]; op=np.r_[q.a.values,q.h.values]; yy=np.r_[y-hadv,-(y-hadv)]; x=np.r_[h,a]; hh=np.r_[np.ones(n),np.zeros(n)]; st=np.r_[q.stage.values,q.stage.values]
    D=pd.DataFrame(dict(t=t,op=op,yy=yy)); g=D.groupby('t').yy.agg(['sum','size']); os=(D.op.map(g['sum'])+yy)/(D.op.map(g['size'])-1).clip(lower=1)  # 对手强弱：不含本场
    dm=lambda v:v-pd.Series(v).groupby(t).transform('mean').values; C=np.c_[dm(os.values),dm(hh),dm(st*1.)]; rs=lambda v:(lambda u:u-C@np.linalg.lstsq(C,u,rcond=None)[0])(dm(v)); return rs(x),rs(yy),t*10000+s
def summ(L,B=2000,seed=1):
    x,y,g=[np.concatenate([l[i] for l in L]) for i in range(3)]; u,ix=np.unique(g,return_inverse=True); m=np.array([np.bincount(ix,x*y),np.bincount(ix,x*x),np.bincount(ix,y*y)]); rng=np.random.default_rng(seed); W=np.array([np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)) for _ in range(B)]); a=m@W.T; p=m.sum(1); return dict(slope=p[0]/p[1],corr=p[0]/np.sqrt(p[1]*p[2]),sl=a[0]/a[1],co=a[0]/np.sqrt(a[1]*a[2]),n=len(x))
