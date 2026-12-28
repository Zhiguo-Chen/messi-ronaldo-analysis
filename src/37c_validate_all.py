"""过关检验 V1-V4：只用其他球员。两人的数据在读入后立即删除。"""
import sys,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from joint_lib import *; from scipy.stats import norm
sp=sys.argv[1]; d=load(sp); keep=~np.isin(d['ids'],FOCAL)
for k in('ids','str','n1','n0','pos'): d[k]=d[k][keep]
d['Y']=d['Y'][:,keep];d['E']=d['E'][:,keep]; assert not set(FOCAL)&set(d['ids']); pops=['Attack','Midfield','Defender']; s=select(d,pops,60); Y,E,Z=d['Y'][:,s],d['E'][:,s],design(d,pops)[s]; n=s.sum(); use=list(range(6)); rng=np.random.default_rng(5); fold=rng.integers(0,5,n); O={'n':int(n),'split':sp}
P=fit(Y,E,Z,use); sdT=np.sqrt(np.diag(P[1])); O['sdT']=sdT.tolist(); O['corrT_gd']=(P[1][0]/sdT/sdT[0]).tolist(); O['rhoE_gd']=P[3][0].tolist(); O['corrT']=(P[1]/np.outer(sdT,sdT)).tolist()
pr={}; nm=['只用均值','全部']+MS
for h in(0,1):
    for f in range(5):
        tr=fold!=f; te=~tr; Q=fit(Y[:,tr],E[:,tr],Z[tr],use); y,e,W=comb(Y[:,te],E[:,te],(h,))
        for a in nm: mk=np.zeros(6,bool) if a=='只用均值' else np.ones(6,bool) if a=='全部' else np.array([m==a for m in MS]); t,V=post(y,W,Z[te],Q,mk); pr.setdefault(a,[]).append(np.c_[t[:,0],V[:,0,0],Y[1-h][te,0],Q[2][0]/np.maximum(E[1-h][te,0],1e-9),np.where(te)[0]])
R={}
for a in nm:
    q=np.vstack(pr[a]); q=q[np.isfinite(q[:,2])&(q[:,3]<5)]; w=1/(q[:,3]+.02); mx,my=np.average(q[:,0],weights=w),np.average(q[:,2],weights=w); sx=(w*(q[:,0]-mx)**2).sum(); sxy=(w*(q[:,0]-mx)*(q[:,2]-my)).sum(); sy=(w*(q[:,2]-my)**2).sum(); b=sxy/sx; c=sxy/np.sqrt(sx*sy); se=np.sqrt((w**2*(q[:,0]-mx)**2*(q[:,2]-my-b*(q[:,0]-mx))**2).sum())/sx; R[a]=[float(c),float(b),float(se)]
O['V1']=R; q=np.vstack(pr['全部']); q=q[np.isfinite(q[:,2])&(q[:,3]<5)]
# V2
i,j=rng.integers(0,len(q),(2,200000)); k=q[i,4]!=q[j,4]; i,j=i[k],j[k]; p=norm.cdf((q[i,0]-q[j,0])/np.sqrt(q[i,1]+q[j,1]+q[i,3]+q[j,3])); hit=q[i,2]>q[j,2]; b=np.digitize(p,[.5,.55,.6,.65,.7,.8]); O['V2']=[[float(p[b==t].mean()),float(hit[b==t].mean()),int((b==t).sum())] for t in range(1,7) if (b==t).sum()>300]
# V3
c=np.quantile(q[:,0],.9); t=q[q[:,0]>=c]; w=1/(t[:,3]+t[:,1]); O['V3']=[float(np.average(t[:,0],weights=w)),float(np.average(t[:,2],weights=w)),float(1/np.sqrt(w.sum()))]
# V4 厚尾真值
y,e,W=comb(Y,E); C=errcov(W,P[2],P[3]); Lt=np.linalg.cholesky(P[1]+1e-12*np.eye(6)); cov=[];top=[];topp=[]
for _ in range(60):
    g=np.sqrt(2/rng.chisquare(4,n)); T=Z@P[0]+(rng.standard_normal((n,6))@Lt.T)*g[:,None]; C2=C.copy(); 
    Cs=np.where(abs(C2)>=BIG,0,C2); L=np.linalg.cholesky(Cs+1e-9*np.eye(6)); yo=T+np.einsum('ijk,ik->ij',L,rng.standard_normal((n,6))); yo=np.where(e>0,yo,np.nan); t_,V=post(yo,W,Z,P); ok=abs(t_[:,0]-T[:,0])<1.96*np.sqrt(V[:,0,0]); cov.append(ok.mean()); m=max(int(n*.01),5); top.append(ok[np.argsort(-T[:,0])[:m]].mean()); topp.append(ok[np.argsort(-t_[:,0])[:m]].mean())
O['V4']=dict(all=float(np.mean(cov)),top_true=float(np.mean(top)),top_pred=float(np.mean(topp))); json.dump(O,open(f'output/valid_all_{sp}.json','w'),ensure_ascii=False)
print(sp,'球员',n,'真实水平SD',dict(zip(MS,np.round(sdT,3)))); print(' 与真实净胜球水平的相关',dict(zip(MS,np.round(O['corrT_gd'],2))),' 误差相关',dict(zip(MS,np.round(O['rhoE_gd'],2)))); print(' V1 相关/斜率/se',{a:np.round(v,2).tolist() for a,v in R.items()}); print(' V2',np.round(O['V2'],3).tolist()); print(' V3 预测/实际/se',np.round(O['V3'],3)); print(' V4',O['V4'])
