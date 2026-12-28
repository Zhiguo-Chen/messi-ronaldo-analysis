"""试跑·统计：只用西甲 380 场"""
import sys,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from onball_lib import *
G,A,P=tm(); M=matches('liga'); L=pd.read_pickle('data/sb_liga15_lu.pkl'); L['mins']=(L.off-L.on).clip(0,120); L=names(L,M,G,A,'ES1'); cov=float(L.mins[L.tm>0].sum()/L.mins.sum()); print('匹配分钟',round(cov,4),'未匹配',L[L.tm<0].groupby('name').mins.sum().nlargest(5).round().to_dict())
a=pd.read_pickle('data/vaep_actions.pkl'); a=a[a.mid.isin(M.mid)]; a['v']=a.v.fillna(0); V=a.pivot_table(index=['mid','pid'],columns='cat',values='v',aggfunc='sum',fill_value=0).reset_index(); X=L.merge(V,on=['mid','pid'],how='left'); X[C]=X[C].fillna(0); ga=A.assign(ga=A.goals+A.assists).groupby(['game_id','player_id']).ga.sum(); X['ga']=[ga.get((g,t),0) for g,t in zip(X.gid,X.tm)]; X=X[X.tm>0]; X.to_pickle('data/dry_liga.pkl')
sh=a[a.type=='Shot']; xg=lambda q:q.groupby(['mid','team']).xg.sum(); x0,x1=xg(sh),xg(sh[sh.sp!=2]); M=M.sort_values(['date','mid']).reset_index(drop=True); M['half']=np.arange(len(M))%2; hf=dict(zip(M.mid,M.half)); X['half']=X.mid.map(hf)
for nm,s in(('y',x0),('ynp',x1)): M[nm]=[s.get((m,h),0)-s.get((m,b),0) for m,h,b in zip(M.mid,M.h,M.a)]
RR=[rates(X[X.half==h],P) for h in(0,1)]; O={'cov':cov}
# 首发阵容：比赛属于一半，球员价值取自另一半
st=X[(X.on==0)&(X.pos!='Goalkeeper')&(X.pos!='Sub')]; K=[(p,c) for p in PS for c in C]; F=[]; tm_=dict(zip(M.mid,M.h))
for h in(0,1):
    r=RR[1-h]; q=st[st.half==h]; q=q[q.tm.isin(P.index)]; s=np.where(q.team.astype(str)==q.mid.map(tm_),1,-1); z=r.reindex(q.tm); pos=P.position.reindex(q.tm).values; mu=r.groupby('pos')[C+['ga','S1','S2']].mean(); f=pd.DataFrame({'mid':q.mid.values,'s':s})
    fill=lambda c:np.where(z[c].isna(),pd.Series(pos).map(mu[c]).values,z[c].values)
    for c in C+['ga','S1','S2']: f[c]=np.nan_to_num(fill(c).astype(float))*s
    for p,c in K: f[f'{p}_{c}']=f[c]*(pos==p)
    F.append(f.drop(columns='s').groupby('mid').sum())
F=pd.concat(F); M=M.set_index('mid').join(F); kc=[f'{p}_{c}' for p,c in K]; rng=np.random.default_rng(51); n=len(M)
def fit3(B,y,lam):
    Z=np.c_[np.ones(len(B)),B[kc]]; b0=np.linalg.lstsq(np.c_[np.ones(len(B)),B.S1],y,rcond=None)[0]; D=np.diag([0]+[lam]*len(kc)); return np.linalg.solve(Z.T@Z+D,Z.T@y+D@np.r_[0,np.full(len(kc),b0[1])])
def cv(yc,seed):
    f=np.random.default_rng(seed).permutation(n)%10; y=M[yc].values; p={c:np.zeros(n) for c in('S1','S2','S3','ga')}
    for k in range(10):
        tr,te=M[f!=k],M[f==k]; yt=y[f!=k]
        for c in('S1','S2','ga'): b=np.linalg.lstsq(np.c_[np.ones(len(tr)),tr[c]],yt,rcond=None)[0]; p[c][f==k]=b[0]+b[1]*te[c]
        g=np.arange(len(tr))%5; e={l:sum((((yt[g==q]-np.c_[np.ones((g==q).sum()),tr[kc][g==q]]@fit3(tr[g!=q],yt[g!=q],l))**2).sum()) for q in range(5)) for l in(.03,.1,.3,1,3,10,30)}; l=min(e,key=e.get); p['S3'][f==k]=np.c_[np.ones(len(te)),te[kc]]@fit3(tr,yt,l)
    return {c:1-((y-v)**2).sum()/((y-y.mean())**2).sum() for c,v in p.items()}
for yc in('y','ynp'):
    q=pd.DataFrame([cv(yc,s) for s in range(20)]).mean(); O['cv_'+yc]=q.to_dict(); print('10 折外预测 R²',yc,q.round(4).to_dict()); w=rng.integers(0,n,(4000,n)); c=lambda s,ix:np.corrcoef(M[s].values[ix],M[yc].values[ix])[0,1]; o={}
    for s in('S1','S2','ga'): b=np.array([c(s,i) for i in w[:2000]]); o[s]=[round(float(v),3) for v in(c(s,np.arange(n)),*np.percentile(b,[2.5,97.5]))]
    d=np.array([c('S1',i)-c('ga',i) for i in w[:2000]]); print('  相关',o,'S1−进球助攻',np.percentile(d,[2.5,50,97.5]).round(3)); O['cor_'+yc]=o
# 附加（不是放行条件）：扣掉各队平均水平，同一队换人时还能不能预测
Q=np.zeros((n,40)); T=sorted(set(M.h)); ix={t:i for i,t in enumerate(T)}
for r,(h,b) in enumerate(zip(M.h,M.a)): Q[r,ix[h]]+=1; Q[r,ix[b]]-=1
Q=np.c_[np.ones(n),Q[:,:20]]; res=lambda v:v-Q@np.linalg.lstsq(Q,v,rcond=None)[0]; print('附加：扣掉球队强弱后的相关',{s:round(float(np.corrcoef(res(M[s].values),res(M.y.values))[0,1]),3) for s in('S1','S2','ga')},'零假设标准误约',round(1/np.sqrt(n-21),3))
# 信度
r0,r1=RR; z=r0.join(r1,lsuffix='0',rsuffix='1',how='inner'); z=z[(z.mins0+z.mins1>=900)&(z.mins0>=300)&(z.mins1>=300)]; O['rel']={}
for p in PS: q=z[z.pos0==p]; c=float(np.corrcoef(q.raw0,q.raw1)[0,1]); g=float(np.corrcoef(q.ga_raw0,q.ga_raw1)[0,1]); O['rel'][p]=[len(q),c,2*c/(1+c),g]; print('信度',p,len(q),'两半相关',round(c,3),'折算全季',round(2*c/(1+c),3),'| 进球助攻两半相关',round(g,3))
# 考题预演
R=rates(X,P); y=M.y.values; W=fit3(M,y,3.); W=dict(zip(kc,W[1:]/W[1:].mean())); R['S3']=[sum(W[f'{p}_{c}']*v for c,v in zip(C,row)) for p,row in zip(R.pos,R[C].values)]; print('S3 相对权重',{k:round(float(v),2) for k,v in W.items()}); O['W']=W
cl=X.groupby(['tm','club']).mins.sum().reset_index().sort_values('mins').drop_duplicates('tm',keep='last').set_index('tm').club; R=R.join(P[['name','mv','age']]).join(cl); R=R[(R.mins>=900)&R.mv.notna()&R.age.notna()]; print('合格球员',len(R)); R.to_pickle('data/dry_R.pkl'); S=['S1','S2','S3','ga','mins']; i,j=pairs(R); p=R.pos.values; O['main']=ask(R,'主考题 同队',i,j,S); k=(p[i]=='Defender')&(p[j]!='Defender'); O['def_other']=ask(R,'  名后卫对中前场(同队)',i[k],j[k],S)
for q in PS: k=(p[i]==q)&(p[j]==q); O['in_'+q]=ask(R,'  同位置 '+q,i[k],j[k],S)
i,j=pairs(R,same=False); k=(p[i]=='Defender')&(p[j]=='Attack'); O['def_att']=ask(R,'名后卫对普通前锋(不限同队)',i[k],j[k],S); json.dump(O,open('output/dry_stat.json','w'),ensure_ascii=False,default=float)
