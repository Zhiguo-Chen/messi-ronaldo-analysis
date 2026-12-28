"""联合估计：多测量经验贝叶斯（两半比赛识别误差，EM 求真实水平的协方差）"""
import numpy as np,pandas as pd
MS=['gd','ms','rg','rx','px','ga']; FOCAL=[28003,8198]; BIG=1e7
POS=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','position']).set_index('player_id').position
def load(sp):
    x=pd.concat([pd.read_pickle(f'data/pan_{sp}_{f}.pkl') for f in('rapm','wowy','prod')]); st=x[x.m=='str'].set_index('player_id'); n0=x[x.m=='n0'].set_index('player_id').v; x=x[x.m.isin(MS)&x.player_id.isin(st.index)]
    ids=st.index.values; Y=np.full((2,len(ids),6),np.nan); E=np.zeros((2,len(ids),6)); ix={p:i for i,p in enumerate(ids)}
    for m,q in x.groupby('m'): j=MS.index(m); i=q.player_id.map(ix).values; h=q.h.astype(int).values; Y[h,i,j]=q.v.values; E[h,i,j]=q.e.values
    b=np.isin(ids,pd.read_csv('data/name_mismatch.csv').iloc[:,0].values); Y[:,b,4:]=np.nan; E[:,b,4:]=0   # 姓名匹配失败：产出缺失而不是 0
    return dict(ids=ids,Y=Y,E=E,str=st.v.values,n1=st.e.values,n0=n0.reindex(ids).values,pos=POS.reindex(ids).values)
def design(d,pops):
    c=[np.ones(len(d['ids'])),d['str']]; c+=[(d['pos']==p)*1. for p in pops[1:]]; return np.column_stack(c)
def comb(Y,E,hs=(0,1)):
    W=np.where(np.isfinite(Y),E,0)[list(hs)]; e=W.sum(0); y=np.where(e>0,np.nansum(np.where(np.isfinite(Y[list(hs)]),Y[list(hs)],0)*W,0)/np.maximum(e,1e-9),np.nan); return y,e,W
def errcov(W,v,rho):
    e=W.sum(0); s=np.sqrt(W); c=np.einsum('hij,hik->ijk',s,s)/np.maximum(e[:,:,None]*e[:,None,:],1e-9)*(rho*np.sqrt(np.outer(v,v)))[None]; J=len(v); miss=e<=0
    for j in range(J): c[miss[:,j],j,:]=0; c[miss[:,j],:,j]=0; c[miss[:,j],j,j]=BIG
    return c
def fit(Y,E,Z,use,it=120):
    """返回 β, Σ_T, v, ρ；use=所用测量下标"""
    Y=Y[:,:,use];E=E[:,:,use]; J=len(use); both=np.isfinite(Y).all(0); iv=1/np.maximum(E[0],1e-9)+1/np.maximum(E[1],1e-9); df=Y[0]-Y[1]; v=np.array([np.mean(df[both[:,j],j]**2/iv[both[:,j],j]) for j in range(J)]); q=df/np.sqrt(iv*v); rho=np.eye(J)
    for j in range(J):
        for k in range(j): b=both[:,j]&both[:,k]; rho[j,k]=rho[k,j]=np.mean(q[b,j]*q[b,k])
    w,U=np.linalg.eigh(rho); rho=U@np.diag(np.clip(w,.02,None))@U.T; rho/=np.sqrt(np.outer(np.diag(rho),np.diag(rho)))
    y,e,W=comb(Y,E); C=errcov(W,v,rho); y0=np.nan_to_num(y); B=np.column_stack([np.linalg.lstsq(Z[e[:,j]>0]*np.sqrt(e[e[:,j]>0,j])[:,None],y0[e[:,j]>0,j]*np.sqrt(e[e[:,j]>0,j]),rcond=None)[0] for j in range(J)]); r=np.where(e>0,y0-Z@B,0); S=np.diag([max(np.average(r[e[:,j]>0,j]**2,weights=e[e[:,j]>0,j])*.3,1e-5) for j in range(J)])
    for _ in range(it):
        r=np.where(e>0,y0-Z@B,0); K=S@np.linalg.inv(S+C); m=np.einsum('ijk,ik->ij',K,r); V=S-K@S; S=(np.einsum('ij,ik->jk',m,m)+V.sum(0))/len(m); S=(S+S.T)/2
        for j in range(J): o=e[:,j]>0; sw=np.sqrt(e[o,j]); B[:,j]=np.linalg.lstsq(Z[o]*sw[:,None],(y0[o,j]-m[o,j])*sw,rcond=None)[0]
    return B,S,v,rho
def post(y,W,Z,P,mask=None):
    """T 的后验均值与协方差（全部所用测量）"""
    B,S,v,rho=P; e=W.sum(0)
    if mask is not None: W=W.copy(); W[:,:,~mask]=0; e=W.sum(0)
    C=errcov(W,v,rho); r=np.where(e>0,np.nan_to_num(y)-Z@B,0); K=S@np.linalg.inv(S+C); return Z@B+np.einsum('ijk,ik->ij',K,r),S-K@S
def select(d,pops,mn): return np.isin(d['pos'],pops)&(d['n1']>=mn)&(d['n0']>=20)
