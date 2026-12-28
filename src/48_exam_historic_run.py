"""历史卷训练与考试，规则见 基准考试方案.md"""
import sys,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from exam_lib import *
from sklearn.linear_model import LogisticRegressionCV,LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.model_selection import StratifiedKFold,cross_val_predict
A=pd.read_pickle('data/exam_hist.pkl'); B=pd.read_pickle('data/exam_hist_all.pkl'); HO=['franz beckenbauer|Germany','gerd muller|Germany','lionel messi|Argentina','cristiano ronaldo|Portugal']; PS=['DF','MF','FW']; rng=np.random.default_rng(48); O={}
A['tr']=[is_train(k) for k in A.key]; A['use']=~A.key.isin(HO); T0=A[A.tr&A.use]; mu,sd=T0.groupby('pos')[['lg','gs']].mean(),T0.groupby('pos')[['lg','gs']].std()
def feat(q):
    q=q.copy(); q['age2']=(q.age1-28)**2
    for p in PS: q['p_'+p]=(q.pos==p)*1.
    for c in('lg','gs'):
        q['z_'+c]=((q[c]-q.pos.map(mu[c]))/q.pos.map(sd[c])).clip(-3,10)
        for p in PS: q[f'z_{c}_{p}']=q['z_'+c]*q['p_'+p]
    return q
A,B=feat(A),feat(B); F={'L0':['lcs','elo','mat','won','mm']}; F['L1']=F['L0']+['nwc','lc','age1','age0','age2','cap']+['p_'+p for p in PS]; F['L2']=F['L1']+[f'z_{c}{s}' for c in('lg','gs') for s in('','_DF','_MF','_FW')]
A['L']=A.rk.notna()*1; tr,te=A[A.tr&A.use],A[~A.tr&A.use].copy(); print('训练',len(tr),'上榜',tr.L.sum(),'考试',len(te),'上榜',te.L.sum(),te[te.L==1][['name','pos','rk']].values.tolist()); kf=StratifiedKFold(5,shuffle=True,random_state=7); M={}; oof={}
for L,f in F.items():
    m=make_pipeline(StandardScaler(),LogisticRegressionCV(Cs=np.logspace(-3,1,9),cv=kf,scoring='roc_auc',max_iter=3000)).fit(tr[f],tr.L); C=float(m[-1].C_[0]); M[L]=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=3000)).fit(tr[f],tr.L); oof[L]=cross_val_predict(M[L],tr[f],tr.L,cv=kf,method='decision_function'); te[L]=M[L].decision_function(te[f]); print(L,'C',round(C,3))
def pairs(q): r=q.rk.fillna(1e9).values; b=q.by.values; return np.where((r[None]>=3*r[:,None])&(r[:,None]<1e8)&(abs(b[:,None]-b[None])<=5))
i,j=pairs(te); n=len(te); pos=te.pos.values; X=np.stack([te[L].values[i]>te[L].values[j] for L in F],1).astype(float)
def rep(nm,m):
    if m.sum()<20: print(nm,'题太少',int(m.sum())); return
    V=boot(i[m],j[m],X[m],n); a=X[m].mean(0); d,d1=V[:,2]-V[:,0],V[:,2]-V[:,1]; O[nm]=dict(n=int(m.sum()),L0=a[0],L1=a[1],L2=a[2],d=a[2]-a[0],lo=np.nanpercentile(d,2.5),hi=np.nanpercentile(d,97.5),d1=a[2]-a[1],lo1=np.nanpercentile(d1,2.5),hi1=np.nanpercentile(d1,97.5)); print(nm,{k:round(float(v),3) for k,v in O[nm].items()})
rep('全部',np.ones(len(i),bool)); rep('跨位置',pos[i]!=pos[j]); rep('上榜后卫对其他前锋',(pos[i]=='DF')&(pos[j]=='FW')); tm=te.team.values; rep('同国家队',tm[i]==tm[j]); rk=te.rk.values; rep('两人都上榜',np.isfinite(rk[i])&np.isfinite(rk[j]))
for a in range(3):
    for b in range(a,3): rep(f'组合 {PS[a]}-{PS[b]}',((pos[i]==PS[a])&(pos[j]==PS[b]))|((pos[i]==PS[b])&(pos[j]==PS[a])))
ti,tj=pairs(tr); cm=calib(oof['L2'][ti]-oof['L2'][tj],rng); O['把握']=bins(cm,te.L2.values[i]-te.L2.values[j],rng); print('把握',O['把握'],'平均偏差',round(float(np.mean([abs(x[0]-x[1]) for x in O['把握']])),3))
def duel(Q,a,b,nm):
    x,y=Q[Q.key==a],Q[Q.key==b]; r={L:round(float(cm.predict_proba([[M[L].decision_function(x[F[L]])[0]-M[L].decision_function(y[F[L]])[0]]])[0,1]),3) for L in F}; z=[]
    for s in range(200): q=tr.sample(len(tr),replace=True,random_state=s); m=make_pipeline(StandardScaler(),LogisticRegression(C=M['L2'][-1].C,max_iter=2000)).fit(q[F['L2']],q.L); z.append(m.decision_function(x[F['L2']])[0]-m.decision_function(y[F['L2']])[0])
    O[nm]=dict(r=r,share=float((np.array(z)>0).mean())); print(nm,r,'重抽样训练集里前者更高的比例',O[nm]['share'])
duel(A,HO[0],HO[1],'贝肯鲍尔对穆勒'); Q=A.copy(); k=Q.key==HO[0]; Q.loc[k,'pos']='DF'; Q=feat(Q); duel(Q,HO[0],HO[1],'贝肯鲍尔(按后卫)对穆勒'); duel(B,HO[2],HO[3],'梅西对C罗(历史卷模型外推)')
print(B[B.key.isin(HO)][['name','pos','nwc','caps','cap','cs','elo','mat','won','g','gs']].round(2).to_string()); print(te.nlargest(15,'L2')[['name','team','pos','L2','rk']].round(2).to_string()); print('漏掉的名将',te[te.L==1].nsmallest(8,'L2')[['name','pos','L2','rk']].round(2).values.tolist()); w=pd.Series(M['L2'][-1].coef_[0],F['L2']).round(2); print('L2 系数',w.to_dict()); json.dump(O,open('output/exam_historic.json','w'),ensure_ascii=False,default=float)
