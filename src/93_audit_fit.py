"""审查底料：每季只用此前数据估影响力（主版本 + 三种去重版本）；full = 全部年份 + 三人。用法 93 季 | 93 full"""
import sys,os,time; sys.path.insert(0,'src'); import bridge_lib as B; from bridge_lib import *; from importlib import import_module; T=import_module('64_bridge_tune')
OUT=os.environ.get('AUD','data/audit'); os.makedirs(OUT,exist_ok=True); D=SETS['D']; ND=len(D); c0=.5
TH={'射门':['goals','npxg','sh','scash','tbox'],'传球组织':['assists','xa','kp','prgp','pf3','ppa','pdist','scapass'],'带球':['scadrib','drib','prgc','cf3','cpa'],'参与接应':['ta3','touch','prgr'],'丢球':['mis','dis'],'防守':['scadef','tklw','tkla3','int','blk','clr','err','rec'],'身体犯规':['scafld','fls','fld','off','aerw','aerl']}
assert sorted(sum(TH.values(),[]))==sorted(D)
def basis(tr):
    """去重方式只看非三人、外场、≥900 分钟、字段齐全的球员赛季"""
    if max(tr)<2017: return {n:np.eye(ND) for n in('主版本','主成分','去高相关','七主题')}|dict(五项=np.eye(ND)[:,:5]),dict(k=5,keep=D[:5])   # 此时只有 5 项
    q=ZS[ZS.season.isin(tr)&~ZS.tm.isin(FOC)&(ZS.g!='GK')&(ZS.m_goals>=900)][D].dropna(); C=np.corrcoef(q.values.T); ev,V=np.linalg.eigh(C); o=np.argsort(-ev); ev,V=ev[o],V[:,o]; k=int(np.searchsorted(np.cumsum(ev)/ev.sum(),.9)+1)
    A=abs(C)>=.8; lab=np.arange(ND)
    for _ in range(ND):
        for i in range(ND): lab[i]=lab[A[i]].min()
    keep=[]
    for u in np.unique(lab): m=np.where(lab==u)[0]; keep.append(m[np.argmax(abs(C[np.ix_(m,m)]).mean(1))])   # 组内与其他字段最像的那个作代表
    keep=sorted(keep); M=np.zeros((ND,len(TH)))
    for j,v in enumerate(TH.values()): M[[D.index(x) for x in v],j]=1/len(v)
    return dict(主版本=np.eye(ND),主成分=V[:,:k],去高相关=np.eye(ND)[:,keep],七主题=M,五项=np.eye(ND)[:,:5]),dict(ev=ev,C=C,k=k,keep=[D[i] for i in keep],groups=[[D[i] for i in np.where(lab==u)[0]] for u in np.unique(lab) if (lab==u).sum()>1],vif=np.diag(np.linalg.inv(C)),n=len(q))
class Base:
    def __init__(s,seasons,nofoc=True,lr=200,minm=300):
        k=R0.season.isin(seasons).values&(KEEPG if nofoc else True); X,R=X0[k].astype(float),R0[k]; s.X,s.R=X,R; s.w=R.mins.values/90; s.y=R.xgd.values/s.w; mn=np.asarray(abs(X).multiply(R.mins.values[:,None]).sum(0)).ravel(); s.kp=np.where(mn>=minm)[0]; s.XR=X[:,s.kp]; G=(s.XR.T@sparse.diags(s.w)@s.XR).toarray(); G[np.diag_indices_from(G)]+=lr; s.c=cho_factor(G,lower=True,overwrite_a=True,check_finite=False); s.br=s.XR.T@(s.w*s.y); s.kb=cho_solve(s.c,s.br); s.se=list(seasons); s.ctx=np.c_[np.ones(len(R)),R.red.values,np.sign(R.lead.values),(abs(R.lead.values)>1)*np.sign(R.lead.values)]; s.mn=mn; s.lr=lr
    def fit(s,FT,lb=1000):
        """FT: 季→特征矩阵"""
        nz=next(iter(FT.values())).shape[1]; XZ=np.zeros((len(s.R),nz)); sv=s.R.season.values
        for t in s.se: q=sv==t; XZ[q]=s.X[q]@FT[t]
        F=np.c_[XZ,s.ctx]; WF=F*s.w[:,None]; GrF=s.XR.T@WF; K=cho_solve(s.c,GrF); pen=np.r_[np.full(nz,lb),np.full(4,1e-3)]; SF=F.T@WF+np.diag(pen)-GrF.T@K; bF=WF.T@s.y; cf=cho_factor(SF); f=cho_solve(cf,bF-GrF.T@s.kb); r=np.zeros(len(PID)); r[s.kp]=s.kb-K@f; s2=((s.w*s.y**2).sum()-f@bF-r[s.kp]@s.br)/len(s.R); return dict(beta=f[:nz],f=f,r=r,cf=cf,s2=s2,GrF=GrF,nz=nz)
rot=lambda F,M:np.c_[F[:,:ND]@M,F[:,ND:]]
def finvec(tr,s,k=120,rec=.75,K=900.):
    f,_=T.fin(tr,k); q=Z0[Z0.season.isin(tr)&Z0.npxg.notna()&(Z0.umin>0)]; w=rec**(abs(s-q.season)-1).values; i=q.tm.map(IX).values; ok=np.isfinite(i); q,w,i=q[ok],w[ok],i[ok].astype(int); a=np.bincount(i,q.npxg.values*q.season.map(T.FAC).values*w,len(PID)); b=np.bincount(i,q.umin.values*w,len(PID)); pm={g:a[GV==g].sum()/b[GV==g].sum()*90 for g in GR}; v=(a*90+K*np.array([pm[g] for g in GV]))/(b+K); return np.nan_to_num(f.reindex(PID).values)*v
if __name__=='__main__':
    a=sys.argv[1]; t0=time.time()
    if a!='full':
        s=int(a); tr=list(range(2014,s)); J=Base(tr); FT={t:feats(t,tr,'D') for t in tr+[s]}; Ms,info=basis(tr); O=dict(info=info,fin=finvec(tr,s))
        for n,M in Ms.items(): o=J.fit({t:rot(FT[t],M) for t in tr}); O[n]=c0*(rot(FT[s],M)@o['beta']+o['r']); O[n+'_β']=c0*np.r_[M@o['beta'][:M.shape[1]],o['beta'][M.shape[1]:]]
        for n in('主版本','主成分','去高相关','七主题','五项'): x,y,g=score({s:O[n]}); O[n+'_s']=(x,y,g)
        pd.to_pickle(O,f'{OUT}/fit_{s}.pkl'); print(s,'人数',len(J.kp),{n:round(stat(*O[n+'_s'][:2])[1],4) for n in Ms},'主成分',info['k'],'去重后',len(info['keep']),round(time.time()-t0,1),'秒')

    else:
        tr=list(range(2014,2025)); MF=import_module('67_bridge_focal'); fi=[IX[p] for p in FOC]; J=Base(tr); G=Base(tr,nofoc=False); FT={t:feats(t,tr,'D') for t in tr}; FI={t:MF.feats_in(t,tr,'D') for t in tr}; Ms,info=basis(tr); W=MF.MIN[FOC].values; ks=[int(np.where(G.kp==j)[0][0]) for j in fi]; E=np.zeros((len(G.kp),3)); E[ks,range(3)]=1; IG=cho_solve(G.c,E)[ks]; O=dict(info=info,fin=[MF.FN,MF.FS],W=W); ref=None
        for n,M in Ms.items():
            o=J.fit({t:rot(FT[t],M) for t in tr}); g=G.fit({t:rot(FT[t],M) for t in tr}); r=np.zeros(len(PID)); r[G.kp]=G.kb-cho_solve(G.c,g['GrF']@o['f']); nz=o['nz']; Vb=o['s2']*cho_solve(o['cf'],np.eye(nz+4)[:,:nz])[:nz]; Zb=np.array([(W[:,j]/W[:,j].sum())@np.array([rot(FI[t],M)[fi[j]] for t in tr]) for j in range(3)]); m=c0*(Zb@o['beta']+r[fi]); V=c0**2*(Zb@Vb@Zb.T+o['s2']*IG); cs=.2   # c 的误差 ±.10/.50
            V=V+cs**2*np.outer(m,m); O[n]=dict(m=m,V=V,z=c0*Zb@o['beta'],r=c0*r[fi],beta=o['beta'],all={t:c0*(rot(FI[t],M)@o['beta']+r) for t in tr},M=M)
            for a_,b_ in((0,1),(0,2)): d=m[a_]-m[b_]; sd=np.sqrt(V[a_,a_]+V[b_,b_]-2*V[a_,b_]); f=MF.FN[a_]-MF.FN[b_]; fs=np.hypot(MF.FS[a_],MF.FS[b_]); from scipy.stats import norm; O[n][(a_,b_)]=(d,sd,norm.cdf(d/sd),d+f,np.hypot(sd,fs),norm.cdf((d+f)/np.hypot(sd,fs)))
            print(n,'造机会 梅/罗/内',np.round(m,3),'梅−罗',np.round(O[n][0,1],3).tolist(),'梅−内',np.round(O[n][0,2],3).tolist())
        pd.to_pickle(O,f'{OUT}/fit_full.pkl'); print('字段',ND,'主成分数',info['k'],'去重后',len(info['keep']),info['keep']); print('同组',info['groups']); print('特征值前8',np.round(info['ev'][:8],2),'条件数',round(info['ev'][0]/info['ev'][-1],1),'有效维度',round(info['ev'].sum()**2/(info['ev']**2).sum(),2),'样本',info['n']); print('膨胀因子',{D[i]:round(info['vif'][i],1) for i in np.argsort(-info['vif'])[:14]},'大于10的个数',int((info['vif']>10).sum()),'大于5',int((info['vif']>5).sum())); print(round(time.time()-t0,1),'秒')
