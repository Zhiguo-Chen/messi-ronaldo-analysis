"""K1 跨联赛考试：主模型从未用过的欧战比赛（双方都来自五大联赛，去掉三人出场的场次）"""
import sys,os; sys.path.insert(0,'src'); from bridge_lib import *; OUT=os.environ.get('AUD','data/audit'); rng=np.random.default_rng(95); F={s:pd.read_pickle(f'{OUT}/fit_{s}.pkl') for s in range(2016,2025)}; LG=['ES1','GB1','IT1','L1','FR1']
g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','competition_id','season','round','home_club_id','away_club_id','home_club_goals','away_club_goals']); g=g[g.competition_id.isin(['CL','EL','UCOL'])&g.season.between(2016,2024)].dropna(); CA=pd.read_pickle('data/br_C.pkl'); lg=CA.drop_duplicates(['cid','season']).set_index(['cid','season']).league; st=CA.groupby(['cid','season']).xgd.mean(); SG=CA.groupby(['cid','season']).gd.mean()
for a in('home','away'): k=pd.MultiIndex.from_arrays([g[a+'_club_id'],g.season]); g['l'+a[0]]=lg.reindex(k).values; g['s'+a[0]]=st.reindex(k).values; g['g'+a[0]]=SG.reindex(k).values
n0=len(g); g=g.dropna(subset=['lh','la']); n1=len(g); ap=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id']); foc=set(ap.game_id[ap.player_id.isin(FOC)]); l=pd.read_pickle('data/lineups.pkl'); l=l[(l.type=='starting_lineup')&l.game_id.isin(g.game_id)]; foc|=set(l.game_id[l.player_id.isin(FOC)]); g=g[~g.game_id.isin(foc)]; print('欧战',n0,'双方五大联赛',n1,'去掉三人后',len(g))
l=l[l.game_id.isin(g.game_id)]; l['i']=l.player_id.map(IX); hc=g.set_index('game_id').home_club_id; ss=g.set_index('game_id').season; l['h']=l.club_id==l.game_id.map(hc); l['s']=l.game_id.map(ss); v=np.zeros((len(l),5)); 
for j,n in enumerate(('主版本','主成分','去高相关','五项','fin')):
    for s in range(2016,2025): k=((l.s==s)&l.i.notna()).values; v[k,j]=F[s][n][l.i[k].astype(int)]
l[['主','主成分','去重','五项','fin']]=v; q=l.groupby(['game_id','h'])[['主','主成分','去重','五项','fin']].sum().unstack('h'); cnt=l.groupby(['game_id','h']).i.agg(['size','count']).unstack('h'); g=g.set_index('game_id'); 
for c in('主','主成分','去重','五项','fin'): g['x_'+c]=q[c][True]-q[c][False]
g=g.dropna(subset=['x_主']); g['y']=(g.home_club_goals-g.away_club_goals).clip(-5,5); g['H']=(g['round']!='Final').astype(float); print('可用',len(g),'首发都是十一人',float((cnt['size']==11).all(axis=1).mean()),'认得出的首发',round(float(cnt['count'].sum().sum()/cnt['size'].sum().sum()),3)); g['xt']=g.x_主+g.x_fin; g['xs']=g.sh-g.sa
print(g.groupby('season').size().to_dict(),'联赛对阵',g.groupby(['lh','la']).size().unstack().fillna(0).astype(int).to_string())
def ols(X,y,cl=None):
    b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b; I=np.linalg.inv(X.T@X); return b,np.sqrt(np.diag(I@(X.T*e**2)@X@I)),e
DM=lambda d:np.c_[tuple((d.lh==k).values*1.-(d.la==k).values*1. for k in LG)]; P=np.eye(5)-.2   # 联赛修正，和为 0
def des(d,x,league): Xl=DM(d)@np.linalg.svd(P)[0][:,:4]; return np.c_[d.H.values,d[x].values,Xl] if league else np.c_[d.H.values,d[x].values]
U4=np.linalg.svd(P)[0][:,:4]
for nm,x in(('两队首发影响力之差（造机会）','x_主'),('加上把握机会','xt'),('主成分版','x_主成分'),('去重版','x_去重'),('五项版','x_五项'),('本国联赛整季预期净胜球之差','xs')):
    b0,s0,_=ols(des(g,x,False),g.y.values); b,s,e=ols(des(g,x,True),g.y.values); X=des(g,x,True); I=np.linalg.inv(X.T@X); V=I@(X.T*e**2)@X@I; L=U4@b[2:]; sL=np.sqrt(np.diag(U4@V[2:,2:]@U4.T)); w=b[2:]@np.linalg.solve(V[2:,2:],b[2:]); from scipy.stats import chi2; print(nm,'| 不校正 斜率',b0[1].round(2),'±',s0[1].round(2),'相关',round(np.corrcoef(g[x],g.y)[0,1],3),'| 校正后斜率',b[1].round(2),'±',s[1].round(2),'联赛',dict(zip(LG,L.round(2).tolist())),'±',sL.round(2).tolist(),'整体检验 p',round(float(chi2.sf(w,4)),4))
print('== 单双数赛季互相检验'); 
for x in('x_主','xt','xs'):
    for a in(0,1):
        tr,te=g[g.season%2==a],g[g.season%2!=a]; o=[]
        for le in(False,True): b,_,_=ols(des(tr,x,le),tr.y.values); o.append(((te.y.values-des(te,x,le)@b)**2).mean())
        b=ols(des(tr,x,True),tr.y.values)[0]; print(x,'训练','双数' if a==0 else '单数',len(tr),'检验',len(te),'均方误差 不校正/校正',np.round(o,3).tolist(),'降低',round(o[0]-o[1],3),'联赛',dict(zip(LG,(U4@b[2:]).round(2).tolist())))
b,s,e=ols(des(g,'x_主',True),g.y.values); X=des(g,'x_主',True); I=np.linalg.inv(X.T@X); V=(I@(X.T*e**2)@X@I)[2:,2:]; pd.to_pickle(dict(L=dict(zip(LG,U4@b[2:])),V=U4@V@U4.T,LG=LG,g=g),f'{OUT}/league.pkl')
