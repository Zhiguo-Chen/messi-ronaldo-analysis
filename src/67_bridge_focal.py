"""代入三人：β 只由没有三人的比赛估出；r 用他们自己的比赛更新。主设定 + 敏感性"""
import sys,json; sys.path.insert(0,'src'); from bridge_lib import *; from importlib import import_module; T=import_module('64_bridge_tune')
YR=list(range(2014,2025)); NM={28003:'梅西',8198:'C罗',68290:'内马尔'}; fi=[IX[p] for p in FOC]; rng=np.random.default_rng(67)
_f=feats
def feats_in(t,allowed,fs,K=900.,rec=.75):   # 回看：把当季也算进去（权重最大）
    global ZS
    q=ZS[ZS.season.isin(allowed)]; w=rec**abs(q.season-t).values; i=q.tm.map(IX).values; ok=np.isfinite(i); q,w,i=q[ok],w[ok],i[ok].astype(int); F=[]
    for c in SETS[fs]: m=q['m_'+c].values*w; v=np.nan_to_num(q[c].values); a=np.bincount(i,m*v,len(PID)); b=np.bincount(i,m,len(PID)); pm={g:a[GV==g].sum()/max(b[GV==g].sum(),1) for g in GR}; p0=np.array([pm[g] for g in GV]); F.append(np.where(GV=='GK',0,(a+K*p0)/(b+K)))
    F=np.array(F).T.reshape(len(PID),len(SETS[fs])); ag=np.nan_to_num(np.clip(t+.1-DOB,16,40),nan=26.)-27; return np.c_[F,*[(GV==g)*1. for g in GR if g!='CM'],ag/5,(ag/5)**2]
MIN=Z0[Z0.tm.isin(FOC)].pivot_table(index='season',columns='tm',values='tmin',aggfunc='sum').reindex(YR).fillna(0)
def run(fs='D',lr=200,lb=1000,within=False,c=.5,yrs=YR,wt='own',full=False):
    F=Fit(yrs,fs,within); o=F.solve(lr,lb); G=Fit(yrs,fs,within,nofoc=False); L=cho_factor(G.Grr+lr*np.eye(len(G.kp)),lower=True); ks=[int(np.where(G.kp==j)[0][0]) for j in fi]
    if not within: Kf=cho_solve(o['cf'],F.bF-F.GrF.T@F.kb); r=cho_solve(L,G.br-G.GrF@Kf)
    else:   # 同队内：环境项重新估，β 固定
        nz=F.nz; Kz=o['beta']; A=G.GrF[:,nz:]; b=G.br-G.GrF[:,:nz]@Kz; bF=G.bF[nz:]-G.GFF[nz:,:nz]@Kz; Kq=cho_solve(L,A); kb=cho_solve(L,b); pen=np.r_[np.full(G.nc,1e-3),np.full(G.nF-nz-G.nc,1.)]; f=np.linalg.solve(G.GFF[nz:,nz:]+np.diag(pen)-A.T@Kq,bF-A.T@kb); r=kb-Kq@f
    E=np.zeros((len(G.kp),3)); E[ks,range(3)]=1; Vr=o['s2']*cho_solve(L,E)[ks]; Vb=o['s2']*cho_solve(o['cf'],np.eye(F.nF)[:,:F.nz])[:F.nz]; W=MIN[FOC].reindex(yrs).fillna(0).values; Zb=[];per=[]
    AZ={t:feats_in(t,yrs,fs) for t in yrs}
    for j,p in enumerate(FOC): Zp=np.array([AZ[t][fi[j]] for t in yrs]); per.append(Zp@o['beta']); Zb.append((W[:,j]/W[:,j].sum())@Zp)
    Zb=np.array(Zb); z=Zb@o['beta']; rr=r[ks]; mean=c*(z+rr); V=c*c*(Zb@Vb@Zb.T+Vr); out=dict(z=z*c,r=rr*c,m=mean,V=V)
    if full:
        a=np.zeros(len(PID)); a[G.kp]=r; al=c*(AZ[2019]@o['beta']+a); mn=G.mn; el=(mn>=5400)&(GV!='GK'); out['pct']=[(float((al[el]<mean[j]).mean()*100),int((al[el]>mean[j]).sum()+1)) for j in range(3)]; out['nel']=int(el.sum()); out['att_sd']=float(al[el&np.isin(GV,['AM','CF'])].std()); out['att_mean']=float(al[el&np.isin(GV,['AM','CF'])].mean()); out['per']={NM[p]:[(t,float(c*(per[j][k]+rr[j])),float(W[k,j])) for k,t in enumerate(yrs) if W[k,j]>300] for j,p in enumerate(FOC)}; ii=np.where(el)[0]; nm=Z0.drop_duplicates('tm',keep='last').set_index('tm').name; out['top']=[(nm.get(PID[q],'?'),round(float(al[q]),3)) for q in ii[np.argsort(-al[ii])][:15]]; bn=names(fs); out['beta']={k:round(float(v*c),4) for k,v in sorted(zip(bn,o['beta']),key=lambda x:-abs(x[1]))}
    return out
f,a=T.fin(YR,120); x90=Z0[Z0.tm.isin(FOC)&Z0.npxg.notna()].groupby('tm').apply(lambda q:(q.npxg*q.season.map(T.FAC)).sum()/q.umin.sum()*90,include_groups=False); FN=np.array([f[p]*x90[p] for p in FOC]); FS=np.array([np.sqrt(1/(a.x[p]+120))*x90[p] for p in FOC])
if __name__=='__main__':
    M=run(full=True); N=200000; cs=rng.normal(.5,.10,N)/.5; g=M['m'][None]*cs[:,None]+rng.multivariate_normal(np.zeros(3),M['V'],N); h=FN+rng.normal(size=(N,3))*FS; O=dict(main={})
    for nm,q in(('造机会（桥一）',g),('把握机会（桥二）',h),('合计',g+h)):
        r={NM[p]:(float(q[:,j].mean()),float(q[:,j].std())) for j,p in enumerate(FOC)}; D={}
        for u,v in((0,1),(0,2),(1,2)): d=q[:,u]-q[:,v]; D[NM[FOC[u]]+'-'+NM[FOC[v]]]=(float(d.mean()),float(d.std()),float((d>0).mean()),*map(float,np.percentile(d,[2.5,97.5])))
        O['main'][nm]=dict(level=r,diff=D); print(nm,{k:np.round(v,3).tolist() for k,v in r.items()}); print('   ',{k:np.round(v,3).tolist() for k,v in D.items()})
    print('个人数据部分',np.round(M['z'],3),'看不见的部分',np.round(M['r'],3)); print('百分位/名次（共',M['nel'],'人）',M['pct'],'攻击手 均值/标准差',round(M['att_mean'],3),round(M['att_sd'],3)); print('最高 15 人',M['top']); print('β×c 每 1 个标准差',M['beta']); O.update({k:M[k] for k in('pct','nel','top','beta','per','att_sd','att_mean')}); O['z'],O['r']=M['z'].tolist(),M['r'].tolist(); O['cov']=M['V'].tolist(); O['fin']=[FN.tolist(),FS.tolist()]
    json.dump(O,open('output/bridge_focal.json','w'),ensure_ascii=False,default=float)
