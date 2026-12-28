"""触球价值(VAEP 思路)：每个动作使"随后10个动作内进球/丢球"的概率改变多少 -> 传球、带球、防守、射门都能计价"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier as G
def load(k): return pd.read_pickle(f'data/sb_{k}.pkl').assign(src=k),pd.read_pickle(f'data/sb_{k}_lu.pkl').assign(src=k)
def prep(a):
    a=a[~a.type.isin(['Goal Keeper','Own Goal Against','Dribbled Past','Foul Committed'])].reset_index(drop=True); a['type']=a.type.astype(str); a['team']=a.team.astype(str)
    ty=sorted(['Pass','Carry','Shot','Dribble','Interception','Clearance','Block','Ball Recovery','Duel','Foul Won','Miscontrol','Dispossessed']); a['ty']=a.type.map({t:i for i,t in enumerate(ty)}); gx=lambda x,y:np.hypot(120-x,40-y); an=lambda x,y:np.arctan2(np.abs(40-y),120-x+.1)
    F=pd.DataFrame(dict(ty=a.ty,ok=a.ok,x=a.x,y=(a.y-40).abs(),ex=a.ex,ey=(a.ey-40).abs(),dg=gx(a.x,a.y),de=gx(a.ex,a.ey),ae=an(a.ex,a.ey),sp=a.sp,shot=(a.type=='Shot')*1))
    F.loc[a.type=='Shot',['ex','ey','de','ae']]=np.nan   # 射门终点会泄露结果
    p=F.shift(1); same=((a.team==a.team.shift(1))&(a.mid==a.mid.shift(1))).values; F['same']=same*1; dt=(a.t-a.t.shift(1)).clip(0,1)*60; F['dt']=dt; F['pty']=p.ty; F['px']=np.where(same,p.x,120-p.x); F['pok']=p.ok
    n=len(a); m=a.mid.values; te=a.team.values; go=(a.goal==1).values; sc=np.zeros(n,bool); co=np.zeros(n,bool); per=a.period.values
    for k in range(0,10):
        i=np.arange(n)+k; v=i<n; j=np.minimum(i,n-1); h=v&go[j]&(m[j]==m)&(per[j]==per); sc|=h&(te[j]==te); co|=h&(te[j]!=te)
    return a,F,sc,co
def value(a,F,ms,mc):
    # 射门用 xG 而不是进没进：把"踢进"与"创造"分开
    ps,pc=ms.predict_proba(F)[:,1],mc.predict_proba(F)[:,1]; sh=(a.type=='Shot').values; ps=np.where(sh,a.xg.fillna(.08),ps); same=(F.same==1).values; same0=((a.mid==a.mid.shift(1))&(a.period==a.period.shift(1))&((a.t-a.t.shift(1))<.5)).values
    pps=np.r_[0,ps[:-1]];ppc=np.r_[0,pc[:-1]]; prs=np.where(same0,np.where(same,pps,ppc),.01); prc=np.where(same0,np.where(same,ppc,pps),.01); afs=np.r_[sh[1:]*0,0]; prevshot=np.r_[False,sh[:-1]]; prs=np.where(prevshot,.01,prs);prc=np.where(prevshot,.01,prc)
    return (ps-prs)-(pc-prc)
if __name__=='__main__':
    A={k:load(k) for k in ('hist','liga15')}; T=pd.concat([A['liga15'][0],A['hist'][0]],ignore_index=True); a,F,sc,co=prep(T); mids=a.mid.unique(); rng=np.random.default_rng(0); f=pd.Series(rng.integers(0,2,len(mids)),index=mids); fo=a.mid.map(f).values; a['v']=0.
    from joblib import Parallel,delayed
    def fit(y,tr): return G(max_iter=120,learning_rate=.08,max_leaf_nodes=24,min_samples_leaf=300,categorical_features=['ty','pty']).fit(F[tr],y[tr])
    F['pty']=F.pty.fillna(12); M=Parallel(4,prefer='threads')(delayed(fit)(y,fo!=k) for k in (0,1) for y in (sc,co))
    from sklearn.metrics import roc_auc_score
    for k in (0,1): te=fo==k; a.loc[te,'v']=value(a[te].reset_index(drop=True),F[te].reset_index(drop=True),M[2*k],M[2*k+1]); print('折',k,'AUC 进球',round(float(roc_auc_score(sc[te],M[2*k].predict_proba(F[te])[:,1])),3),'丢球',round(float(roc_auc_score(co[te],M[2*k+1].predict_proba(F[te])[:,1])),3))
    a['cat']=a.type.map({'Pass':'传球','Carry':'带球','Dribble':'带球','Foul Won':'带球','Miscontrol':'带球','Dispossessed':'带球','Shot':'射门','Interception':'防守','Clearance':'防守','Block':'防守','Ball Recovery':'防守','Duel':'防守'}); a.loc[(a.type=='Shot')&(a.sp==2),'cat']='点球'; a.to_pickle('data/vaep_actions.pkl'); print('动作',len(a),a.groupby('cat').v.agg(['sum','size']).round(1).to_dict())
