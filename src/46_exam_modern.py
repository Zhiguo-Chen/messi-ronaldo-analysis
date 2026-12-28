"""现代卷，规则见 基准考试方案.md"""
import sys,json,re,unicodedata,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from joint_lib import *; from exam_lib import *
from sklearn.linear_model import RidgeCV; from sklearn.ensemble import HistGradientBoostingRegressor as GB; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.model_selection import KFold,cross_val_predict
P=pd.read_csv('data/raw/tm/players.csv.gz').set_index('player_id'); d=load('week'); y,e,_=comb(d['Y'],d['E']); D=pd.DataFrame(y,columns=MS,index=d['ids']); D['str'],D['n1'],D['n0']=d['str'],d['n1'],d['n0']; D=D.join(P[['name','position','highest_market_value_in_eur','date_of_birth']]); D['by']=pd.to_datetime(D.date_of_birth).dt.year; D=D.dropna(subset=['highest_market_value_in_eur','by']); D=D[D.position.isin(['Attack','Midfield','Defender'])]
D['share']=D.n1/(D.n1+D.n0); D['lm']=np.log(D.n1); D['ly']=np.log(D.highest_market_value_in_eur); D['tr']=[is_train(p) for p in D.index]; foc=D.index.isin(FOCAL); D['use']=~foc
PS=['Defender','Midfield','Attack']
for p in PS: D['p_'+p]=(D.position==p)*1.
for m in MS: tr=D[D.tr&D.use]; g=tr.groupby('position')[m]; D['z_'+m]=((D[m]-D.position.map(g.mean()))/D.position.map(g.std())).clip(-4,8).fillna(0); 
for m in MS:
    for p in PS: D[f'z_{m}_{p}']=D['z_'+m]*D['p_'+p]
F={'L0':['str']}; F['L1']=F['L0']+['lm','share','by']+['p_'+p for p in PS]; F['L2']=F['L1']+['z_'+m for m in MS]+[f'z_{m}_{p}' for m in MS for p in PS]
tr,te=D[D.tr&D.use],D[~D.tr&D.use].copy(); print('训练',len(tr),'考试',len(te)); kf=KFold(5,shuffle=True,random_state=7); O={}; M={}; oof={}
for L,f in F.items():
    c={'岭回归':make_pipeline(StandardScaler(),RidgeCV(np.logspace(-1,4,20))),'提升树':GB(max_iter=250,learning_rate=.05,max_leaf_nodes=12,min_samples_leaf=25,random_state=0)}; r={k:cross_val_predict(m,tr[f],tr.ly,cv=kf) for k,m in c.items()}; s={k:float(((v-tr.ly)**2).mean()) for k,v in r.items()}; b=min(s,key=s.get); M[L]=c[b].fit(tr[f],tr.ly); oof[L]=r[b]; te[L]=M[L].predict(te[f]); print(L,'选',b,{k:round(v,3) for k,v in s.items()})
rng=np.random.default_rng(46)
def pairs(q,lo=np.log(3)):
    v,b=q.ly.values,q.by.values; i,j=np.where((v[:,None]-v[None]>=lo)&(abs(b[:,None]-b[None])<=3)); return i,j
i,j=pairs(te); n=len(te); pos=te.position.values; H={L:(te[L].values[i]>te[L].values[j]) for L in F}
ap=pd.read_pickle('data/c_ap.pkl'); g=ap[ap.player_id.isin(te.index)].groupby(['player_club_id','season','player_id']).minutes_played.sum().reset_index(); g=g[g.minutes_played>=1200]; ix={p:k for k,p in enumerate(te.index)}; mate=np.zeros((n,n),bool)
for _,q in g.groupby(['player_club_id','season']): a=[ix[p] for p in q.player_id]; mate[np.ix_(a,a)]=True
def rep(nm,m):
    X=np.c_[H['L0'],H['L1'],H['L2']][m].astype(float); B=boot(i[m],j[m],X,n); a=X.mean(0); d=B[:,2]-B[:,0]; d1=B[:,2]-B[:,1]; O[nm]=dict(n=int(m.sum()),L0=a[0],L1=a[1],L2=a[2],d=a[2]-a[0],lo=np.percentile(d,2.5),hi=np.percentile(d,97.5),d1=a[2]-a[1],lo1=np.percentile(d1,2.5),hi1=np.percentile(d1,97.5)); print(nm,{k:round(float(v),3) for k,v in O[nm].items()})
rep('全部',np.ones(len(i),bool)); rep('同队队友',mate[i,j]); rep('跨位置',pos[i]!=pos[j]); rep('名后卫对普通前锋',(pos[i]=='Defender')&(pos[j]=='Attack'))
C={}
for a in range(3):
    for b in range(a,3): m=((pos[i]==PS[a])&(pos[j]==PS[b]))|((pos[i]==PS[b])&(pos[j]==PS[a])); C[PS[a]+'-'+PS[b]]=round(float(H['L2'][m].mean()),3)
print('位置组合',C); O['组合']=C
ti,tj=pairs(tr); cm=calib(oof['L2'][ti]-oof['L2'][tj],rng); O['把握']=bins(cm,te.L2.values[i]-te.L2.values[j],rng); 
# 随机朝向的把握：预测说谁强、说几成，对不对
dd=te.L2.values[i]-te.L2.values[j]; p=cm.predict_proba(np.abs(dd)[:,None])[:,1]; h=dd>0; b=np.digitize(p,[.6,.7,.8,.9,.97]); print('把握 预测/实际/对数',O['把握'],'平均偏差',round(float(np.mean([abs(x[0]-x[1]) for x in O['把握']])),3))
# FIFPro
nz=lambda s:unicodedata.normalize('NFKD',re.sub(r'\s*\(.*?\)','',s)).encode('ascii','ignore').decode().lower().strip(); t=open('data/raw/wiki/squads/FIFPRO_World_11.txt').read(); T=t[t.index('=== Winners ==='):t.index('=== Appearances by player ===')]; W={}
for r in T.split('\n|-'):
    r='\n'.join(l for l in r.split('\n') if not l.startswith('||'))   # 去掉门将一格
    m=re.search(r'\|(20\d\d)\]\]',r) or re.search(r'\b(20\d\d)\b',r)
    if m: W.setdefault(int(m[1]),set()).update(nz(x) for x in re.findall(r"\}\}\s*'*\[\[([^\]|]+)",r))
te['k']=te.name.map(nz); win=set().union(*[v for k,v in W.items() if 2013<=k<=2024]) if W else set(); _a=D.assign(k=D.name.map(nz)).sort_values('highest_market_value_in_eur').drop_duplicates('k',keep='last').index; te['fp']=te.k.isin(win)&te.index.isin(_a);   # 同名时只认身价最高的一位
print('FIFPro 每年人数',{k:len(v) for k,v in sorted(W.items())},'考试集入选',te[te.fp].name.tolist())
v,bb=te.fp.values,te.by.values; i,j=np.where((v[:,None]&~v[None])&(abs(bb[:,None]-bb[None])<=3)); H={L:(te[L].values[i]>te[L].values[j]) for L in F}; 
if len(i): rep('FIFPro 入选对未入选',np.ones(len(i),bool)); m=pos[i]!='Attack'; rep('FIFPro 非前锋',m)
X=D[foc]; s={L:dict(zip(X.name,M[L].predict(X[F[L]]).round(3))) for L in F}; a=X[X.index==28003],X[X.index==8198]; df=float(M['L2'].predict(a[0][F['L2']])[0]-M['L2'].predict(a[1][F['L2']])[0]); O['梅罗']=dict(s=s,p=float(cm.predict_proba([[df]])[0,1])); print('梅西对C罗',O['梅罗']); print('考试集最高分',te.nlargest(12,'L2')[['name','position','L2','ly']].round(2).to_string()); json.dump(O,open('output/exam_modern.json','w'),ensure_ascii=False,default=float); te[['name','position','ly','L0','L1','L2']].to_csv('output/exam_modern_scores.csv')
