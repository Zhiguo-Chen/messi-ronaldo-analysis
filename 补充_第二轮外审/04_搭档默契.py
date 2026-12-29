"""搭档检验：在“球队近况 + 每名首发各自一分”之上，再给每一对同队首发加一分，能不能把没见过的比赛预测得更准。
2017–2019 挑收缩强度，2020–2024 逐季检验（不含三位主角的比赛）。想法来自外部审查 research，程序独立重写。"""
import json,os,numpy as np,pandas as pd; from itertools import combinations; from scipy import sparse as sp; from scipy.sparse.linalg import lsqr
H=os.path.dirname(os.path.abspath(__file__)); FOC={28003,8198,68290}; C=pd.read_pickle('data/br_C.pkl').drop_duplicates(['game_id','cid']); L=pd.read_pickle('data/br_L.pkl'); L=L.groupby(['game_id','club_id']).player_id.apply(lambda v:tuple(sorted(v)))
C=C.sort_values('date'); g=C.groupby('cid'); C['f']=g.xgd.transform(lambda v:v.shift(1).rolling(18,min_periods=5).mean()).fillna(0); C['f5']=g.xgd.transform(lambda v:v.shift(1).rolling(5,min_periods=3).mean()).fillna(0)
h=C[C.h==1].set_index('game_id'); a=C[C.h==0].set_index('game_id'); ix=h.index.intersection(a.index); h,a=h.loc[ix],a.loc[ix]; xi=[(L.get((q,i)),L.get((q,j)),i,j) for q,i,j in zip(ix,h.cid.astype(int),a.cid.astype(int))]; ok=np.array([u is not None and v is not None and len(u)==11==len(v) for u,v,_,_ in xi]); h,a=h[ok],a[ok]; xi=[z for z,o in zip(xi,ok) if o]; print('场次',len(h))
y=h.xgd.values; s=h.season.values; foc=np.array([bool(FOC&(set(u)|set(v))) for u,v,_,_ in xi]); W=np.c_[np.ones(len(h)),h.f-a.f,h.f5-a.f5]; P={},{}; r=[[],[]]; c=[[],[]]; v=[[],[]]
for i,(u,w,cu,cw) in enumerate(xi):
    for t,q,sg in((u,cu,1),(w,cw,-1)):
        for p in t: r[0].append(i); c[0].append(P[0].setdefault(p,len(P[0]))); v[0].append(sg)
        for p in combinations(t,2): r[1].append(i); c[1].append(P[1].setdefault((q,)+p,len(P[1]))); v[1].append(sg)
A,B=[sp.csr_matrix((v[k],(r[k],c[k])),(len(h),len(P[k])),dtype=float) for k in(0,1)]; print('球员',A.shape[1],'组合',B.shape[1])
def pred(tr,te,lp,lq):
    X=[sp.csr_matrix(W*100),A/lp**.5]+([B/lq**.5] if lq else []); X=sp.hstack(X).tocsr(); b=lsqr(X[tr],y[tr],damp=1,atol=1e-9,btol=1e-9,iter_lim=600)[0]; return X[te]@b
mse=lambda lp,lq:np.mean(np.concatenate([(pred(s<t,(s==t)&~foc,lp,lq)-y[(s==t)&~foc])**2 for t in(2017,2018,2019)]))
lp=min((40,80,160,320,640),key=lambda q:mse(q,0)); D={q:mse(lp,q) for q in(200,800,3200,12800)}; lq=min(D,key=D.get); print('球员收缩',lp,'开发期 不加搭档',round(mse(lp,0),4),'加搭档',{k:round(z,4) for k,z in D.items()})
T=[]
for t in range(2020,2025): te=(s==t); T.append(pd.DataFrame(dict(s=t,lg=h.league.values[te],foc=foc[te],e0=(pred(s<t,te,lp,0)-y[te])**2,e1=(pred(s<t,te,lp,lq)-y[te])**2)))
T=pd.concat(T); q=T[~T.foc].assign(g=lambda z:z.e0-z.e1); rng=np.random.default_rng(4); z=q.groupby(['s','lg']).g.agg(['sum','size']).values; u=z[rng.integers(0,len(z),(10000,len(z)))].sum(1); R=dict(场次=len(q),不加搭档=q.e0.mean(),加搭档=q.e1.mean(),改善=q.g.mean(),区间=np.percentile(u[:,0]/u[:,1],[2.5,97.5]).tolist(),逐季=q.groupby('s').g.mean().to_dict(),开发期={str(k):w for k,w in D.items()},开发期不加=mse(lp,0),收缩=[lp,lq])
# 点名搭档：四种情形各有几场
nm={7607:'哈维',7600:'伊涅斯塔',44352:'苏亚雷斯',18922:'本泽马',27992:'莫德里奇',31909:'克罗斯'}
for f,cl,ps in((28003,131,(7607,7600,44352)),(8198,418,(18922,27992,31909))):
    for p in ps:
        k=[(f in t,p in t,int(ss)) for (u,w,cu,cw),ss in zip(xi,s) for t,q_ in((u,cu),(w,cw)) if q_==cl]; both={x for a_,b_,x in k if a_}&{x for a_,b_,x in k if b_}; k=[z for z in k if z[2] in both]; R[('梅西' if f==28003 else 'C罗')+'×'+nm[p]]=dict(都首发=sum(a_ and b_ for a_,b_,_ in k),只有他=sum(a_ and not b_ for a_,b_,_ in k),只有搭档=sum(b_ and not a_ for a_,b_,_ in k),都没首发=sum(not a_ and not b_ for a_,b_,_ in k))
print(json.dumps(R,ensure_ascii=False,default=float)); json.dump(R,open(f'{H}/结果/04_搭档默契.json','w'),ensure_ascii=False,indent=1,default=float)
