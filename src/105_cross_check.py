"""K1 复核：安慰剂（同位置内打乱影响力）、与球队上季/本季强弱对照、是否在球队强弱之外还有信息"""
import sys,os; sys.path.insert(0,'src'); from bridge_lib import *; OUT=os.environ.get('AUD','data/audit'); rng=np.random.default_rng(105); q=pd.read_pickle(f'{OUT}/league.pkl'); g=q['g'].copy(); F={s:pd.read_pickle(f'{OUT}/fit_{s}.pkl') for s in range(2016,2025)}
l=pd.read_pickle('data/lineups.pkl'); l=l[(l.type=='starting_lineup')&l.game_id.isin(g.index)]; i=l.player_id.map(IX); ok=i.notna(); l=l[ok]; i=i[ok].astype(int).values; gi={k:n for n,k in enumerate(g.index)}; row=l.game_id.map(gi).values; sg=np.where(l.club_id==l.game_id.map(g.home_club_id),1.,-1.); se=l.game_id.map(g.season).values; y=g.y.values; H=np.c_[g.H.values]; ry=y-H@np.linalg.lstsq(H,y,rcond=None)[0]
def corr(D): x=np.bincount(row,sg*np.array([D[s][k] for s,k in zip(se,i)]),len(g)); x=x-H@np.linalg.lstsq(H,x,rcond=None)[0]; return x@ry/np.sqrt((x@x)*(ry@ry))
r0=corr({s:F[s]['主版本'] for s in F}); P=[]
for _ in range(200):
    D={}
    for s in F:
        v=F[s]['主版本'].copy(); act=np.unique(i[se==s])
        for p in GR: k=act[GV[act]==p]; v[k]=v[rng.permutation(k)]
        D[s]=v
    P.append(corr(D))
print('真实相关',round(r0,3),'打乱后 平均/标准差/最大',np.round([np.mean(P),np.std(P),np.max(P)],3))
CA=pd.read_pickle('data/br_C.pkl'); st=CA.groupby(['cid','season']).xgd.mean(); pv=lambda c,d:st.reindex(pd.MultiIndex.from_arrays([g[c],g.season-d])).values; g['p']=pv('home_club_id',1)-pv('away_club_id',1); k=g.p.notna().values; res=lambda v,k:v[k]-H[k]@np.linalg.lstsq(H[k],v[k],rcond=None)[0]; c=lambda a:round(float(np.corrcoef(res(g[a].values,k),res(y,k))[0,1]),3); print('同一批',k.sum(),'场 相关：影响力之和',c('x_主'),'球队上季预期净胜球',c('p'),'球队本季预期净胜球',c('xs'),'本季真实净胜球',end=' '); g['gg']=g.gh-g.ga_ if 'ga_' in g else np.nan
sgd=CA.groupby(['cid','season']).gd.mean(); g['gg']=sgd.reindex(pd.MultiIndex.from_arrays([g.home_club_id,g.season])).values-sgd.reindex(pd.MultiIndex.from_arrays([g.away_club_id,g.season])).values; print(c('gg'))
for nm,cols in(('影响力+上季强弱',['x_主','p']),('影响力+本季强弱',['x_主','xs'])):
    X=np.c_[H[k],g[cols].values[k]]; b=np.linalg.lstsq(X,y[k],rcond=None)[0]; e=y[k]-X@b; I=np.linalg.inv(X.T@X); s=np.sqrt(np.diag(I@(X.T*e**2)@X@I)); print(nm,'系数',b[1:].round(2),'±',s[1:].round(2),'t',(b/s)[1:].round(1))
