"""桥一：片段级 xG 差 = 在场球员的 (zβ + r) 之和 + 环境。规则见 影响力重建方案.md"""
import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from scipy import sparse; from scipy.linalg import cho_factor,cho_solve
FOC=[28003,8198,68290]; X0=sparse.load_npz('data/br_X.npz').tocsr(); R0=pd.read_pickle('data/br_R.pkl'); PID=np.load('data/br_pid.npy'); Z0=pd.read_pickle('data/br_Z.pkl'); IX={p:i for i,p in enumerate(PID)}
fc=[IX[p] for p in FOC]; HASF=np.asarray(abs(X0[:,fc]).sum(1)).ravel()>0; FG=set(R0.game_id[HASF]); KEEPG=~R0.game_id.isin(FG).values
SP={'Goalkeeper':'GK','Centre-Back':'CB','Left-Back':'FB','Right-Back':'FB','Defensive Midfield':'CM','Central Midfield':'CM','Attacking Midfield':'AM','Left Winger':'AM','Right Winger':'AM','Left Midfield':'AM','Right Midfield':'AM','Second Striker':'CF','Centre-Forward':'CF'}
Z0['g']=Z0.sub_position.map(SP).fillna(Z0.position.map({'Goalkeeper':'GK','Defender':'CB','Midfield':'CM','Attack':'CF'})).fillna('CM'); Z0['pen0']=0.
FB=['kp','prgp','pf3','ppa','pdist','scapass','scadrib','scafld','scash','scadef','tbox','ta3','touch','drib','prgc','cf3','cpa','mis','dis','prgr','tklw','tkla3','int','blk','clr','err','fls','fld','off','rec','aerw','aerl']
SETS={'A':[],'B':['goals','assists'],'C':['goals','assists','npxg','xa','sh'],'D':['goals','assists','npxg','xa','sh']+FB}; DEN={**{c:'tmin' for c in('goals','assists')},**{c:'umin' for c in('npxg','xa','sh')},**{c:'fmin' for c in FB}}
# 每季标准化（按分钟加权，仅外场球员）
ZS=Z0[['tm','season','g','age']].copy()
for c,dn in DEN.items():
    m=Z0[dn].fillna(0).values; v=Z0[c].values/np.maximum(m,1)*90; ok=np.isfinite(v)&(m>0)&(Z0.g!='GK').values; out=np.full(len(Z0),np.nan)
    for s in Z0.season.unique():
        k=ok&(Z0.season==s).values
        if k.sum()<300: continue
        mu=np.average(v[k],weights=m[k]); kk=k&(m>=900); out[k]=(v[k]-mu)/max(np.sqrt(np.average((v[kk]-np.average(v[kk],weights=m[kk]))**2,weights=m[kk])),1e-9)
    ZS[c]=np.clip(out,-8,12); ZS['m_'+c]=np.where(np.isfinite(out),m,0)
GR=['GK','CB','FB','CM','AM','CF']; GP=Z0.drop_duplicates('tm',keep='last').set_index('tm').g; GV=GP.reindex(PID).fillna('CM').values; DOB=Z0.assign(b=Z0.season-Z0.age).groupby('tm').b.median().reindex(PID).values
def feats(t,allowed,fs,K=900.,rec=.75,shuffle=None):
    """赛季 t 用的个人数据：只取 allowed 里除 t 以外的赛季；近的权重大；向同位置平均收缩"""
    q=ZS[ZS.season.isin([s for s in allowed if s!=t])]; w=rec**(abs(q.season-t)-1).values; i=q.tm.map(IX).values; ok=np.isfinite(i); q,w,i=q[ok],w[ok],i[ok].astype(int); F=[]
    for c in SETS[fs]:
        m=q['m_'+c].values*w; v=np.nan_to_num(q[c].values); a=np.bincount(i,m*v,len(PID)); b=np.bincount(i,m,len(PID)); pm={g:a[GV==g].sum()/max(b[GV==g].sum(),1) for g in GR}; p0=np.array([pm[g] for g in GV]); F.append(np.where(GV=='GK',0,(a+K*p0)/(b+K)))
    F=np.array(F).T.reshape(len(PID),len(SETS[fs]))
    if shuffle is not None:
        for g in GR: k=np.where(GV==g)[0]; F[k]=F[shuffle.permutation(k)]
    ag=np.nan_to_num(np.clip(t+.1-DOB,16,40),nan=26.)-27; return np.c_[F,*[(GV==g)*1. for g in GR if g!='CM'],ag/5,(ag/5)**2]
def names(fs): return SETS[fs]+[g for g in GR if g!='CM']+['age','age2']
TSH=None
def teamfx(R):
    global GM
    GM=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','home_club_id','away_club_id']).drop_duplicates('game_id').set_index('game_id'); h=R.game_id.map(GM.home_club_id).values*10000.+R.season.values; a=R.game_id.map(GM.away_club_id).values*10000.+R.season.values; u,ix=np.unique(np.r_[h,a],return_inverse=True); n=len(R); return sparse.csr_matrix((np.r_[np.ones(n),-np.ones(n)],(np.r_[np.arange(n),np.arange(n)],ix)),shape=(n,len(u)))
class Fit:
    def __init__(s,seasons,fs,within,keep=None,y='xgd',shuffle=None,minm=300,nofoc=True):
        k=R0.season.isin(seasons).values&(KEEPG if nofoc else True); k=k if keep is None else k&keep; X,R=X0[k],R0[k]; w=R.mins.values/90; s.w=w; s.y=R[y].values/w; mn=np.asarray(abs(X).multiply(R.mins.values[:,None]).sum(0)).ravel(); s.kp=np.where(mn>=minm)[0]; s.mn=mn; XR=X[:,s.kp].astype(float); P=[]; 
        XZ=np.zeros((len(R),len(names(fs))));
        for t in seasons: q=(R.season==t).values; XZ[q]=X[q]@feats(t,seasons,fs,shuffle=shuffle)
        ctx=np.c_[np.ones(len(R)),R.red.values,np.sign(R.lead.values),(abs(R.lead.values)>1)*np.sign(R.lead.values)]; s.fs=fs; s.nz=XZ.shape[1]; s.nc=4; B=sparse.hstack([sparse.csr_matrix(XZ),sparse.csr_matrix(ctx)]+([teamfx(R)] if within else [])).tocsr(); W=sparse.diags(w); s.Grr=(XR.T@W@XR).toarray(); s.GrF=(XR.T@W@B).toarray(); s.GFF=(B.T@W@B).toarray(); s.br=XR.T@(w*s.y); s.bF=B.T@(w*s.y); s.yy=(w*s.y**2).sum(); s.n=len(R); s.nF=B.shape[1]; s.seasons=list(seasons)
    def solve(s,lr,lb,r=True,lt=1.):
        pen=np.r_[np.full(s.nz,lb),np.full(s.nc,1e-3),np.full(s.nF-s.nz-s.nc,lt)]; o={}
        if r:
            if getattr(s,'lr',None)!=lr: s.c=cho_factor(s.Grr+lr*np.eye(len(s.kp)),lower=True); s.K=cho_solve(s.c,s.GrF); s.kb=cho_solve(s.c,s.br); s.lr=lr
            SF=s.GFF+np.diag(pen)-s.GrF.T@s.K; bF=s.bF-s.GrF.T@s.kb; cf=cho_factor(SF); f=cho_solve(cf,bF); rr=s.kb-s.K@f
        else: cf=cho_factor(s.GFF+np.diag(pen)); f=cho_solve(cf,s.bF); rr=np.zeros(len(s.kp))
        o['beta']=f[:s.nz]; o['r']=np.zeros(len(PID)); o['r'][s.kp]=rr; o['cf']=cf; rss=s.yy-f@s.bF-(rr@s.br if r else 0); o['s2']=rss/s.n; return o
    def delta(s,o,t,part='all',allowed=None):
        Z=feats(t,allowed or s.seasons,s.fs); return Z@o['beta']*(part!='r')+o['r']*(part!='z')
C0=pd.read_pickle('data/br_C.pkl'); L0=pd.read_pickle('data/br_L.pkl'); C0=C0[~C0.game_id.isin(FG)].sort_values(['game_id','cid']).reset_index(drop=True); _k=pd.Series(np.arange(len(C0)),index=pd.MultiIndex.from_arrays([C0.game_id,C0.cid])); _r=_k.reindex(pd.MultiIndex.from_arrays([L0.game_id,L0.club_id])).values; _c=L0.player_id.map(IX).values; _o=np.isfinite(_r)&np.isfinite(_c); LX=sparse.csr_matrix((np.ones(_o.sum()),(_r[_o].astype(int),_c[_o].astype(int))),shape=(len(C0),len(PID)))
def resid(v,seas):
    """同队同季去均值后，再扣掉对手强弱、主客场、赛季进程"""
    q=C0[seas]; g=(q.cid*10000+q.season).values; H=np.c_[q.os.values,q.h.values,q.t.values]; dm=lambda a:a-pd.DataFrame(a).groupby(g).transform('mean').values; H=dm(H); v=dm(v.reshape(len(q),-1)); return v-H@np.linalg.lstsq(H,v,rcond=None)[0]
def score(d_by_season,y='xgd'):
    """d_by_season: {季: δ 向量} -> 残差 x,y,组"""
    xs=[];ys=[];gs=[]
    for s,dl in d_by_season.items():
        k=(C0.season==s).values; a=resid((LX[k]@dl),k)[:,0]; b=resid(C0.loc[k,y].values.astype(float),k)[:,0]; xs.append(a); ys.append(b); gs.append((C0.cid[k]*10000+s).values)
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(gs)
def stat(x,y): return float(x@y/max(x@x,1e-12)),float(x@y/np.sqrt(max(x@x,1e-12)*(y@y)))

# 换血测试：本季强弱 ~ 上季强弱 + 阵容影响之和的变化（两季都用赛季 s 之前估出的 δ）；排除三人待过的俱乐部
FCL={131,418,506,583,985}; _q=C0[~C0.cid.isin(FCL)].copy(); _q['adj']=0.
for (_l,_s),_i in _q.groupby(['league','season']).groups.items(): _q.loc[_i,'adj']=_q.loc[_i,'xgd']-(_q.loc[_i,'h']-.5)*2*_q.loc[_i,'xgd'][_q.loc[_i,'h']==1].mean()
_all=pd.read_pickle('data/br_C.pkl'); STR=_q.groupby(['cid','season']).adj.mean()
def turnover(s,d_now,d_prev):
    a=C0.season.values==s; b=C0.season.values==s-1; A=pd.Series(LX[a]@d_now).groupby(C0.cid.values[a]).mean(); B=pd.Series(LX[b]@d_prev).groupby(C0.cid.values[b]).mean(); t=pd.DataFrame(dict(x=A-B,y=STR.xs(s,level=1),p=STR.xs(s-1,level=1),lg=C0.drop_duplicates(['cid','season']).query('season==@s').set_index('cid').league)).dropna(); 
    for c in('x','y','p'): t[c]-=t.groupby('lg')[c].transform('mean')
    return t
def tstat(T):
    q=pd.concat(T); H=np.c_[q.p.values]; f=lambda v:v-H@np.linalg.lstsq(H,v,rcond=None)[0]; x,y=f(q.x.values),f(q.y.values); b=x@y/(x@x); return float(b),float(x@y/np.sqrt((x@x)*(y@y))),len(q)
