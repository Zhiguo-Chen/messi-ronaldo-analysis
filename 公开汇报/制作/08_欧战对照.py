"""591 场欧战：真实相关、打乱以后的相关、只用球队上赛季强弱的相关。只读原有结果，写进 数据.json（算法同 src/105）"""
import sys,json; sys.dont_write_bytecode=True; sys.path.insert(0,'src'); from bridge_lib import *; OUT='data/audit'; rng=np.random.default_rng(105); g=pd.read_pickle(f'{OUT}/league.pkl')['g'].copy(); F={s:pd.read_pickle(f'{OUT}/fit_{s}.pkl')['主版本'] for s in range(2016,2025)}
l=pd.read_pickle('data/lineups.pkl'); l=l[(l.type=='starting_lineup')&l.game_id.isin(g.index)]; i=l.player_id.map(IX); ok=i.notna(); l=l[ok]; i=i[ok].astype(int).values; row=l.game_id.map({k:n for n,k in enumerate(g.index)}).values; sg=np.where(l.club_id==l.game_id.map(g.home_club_id),1.,-1.); se=l.game_id.map(g.season).values; y=g.y.values; H=np.c_[g.H.values]; rs=lambda v,k=slice(None):v[k]-H[k]@np.linalg.lstsq(H[k],v[k],rcond=None)[0]; ry=rs(y)
def corr(D): x=rs(np.bincount(row,sg*np.array([D[s][k] for s,k in zip(se,i)]),len(g))); return float(x@ry/np.sqrt((x@x)*(ry@ry)))
P=[]
for _ in range(200):
    D={}
    for s in F:
        v=F[s].copy(); act=np.unique(i[se==s])
        for p in GR: k=act[GV[act]==p]; v[k]=v[rng.permutation(k)]
        D[s]=v
    P.append(corr(D))
CA=pd.read_pickle('data/br_C.pkl'); st=CA.groupby(['cid','season']).xgd.mean(); pv=lambda c:st.reindex(pd.MultiIndex.from_arrays([g[c],g.season-1])).values; pr=pv('home_club_id')-pv('away_club_id'); k=~np.isnan(pr); R=dict(真实=corr(F),打乱平均=float(np.mean(P)),打乱标准差=float(np.std(P)),上赛季强弱=float(np.corrcoef(rs(pr,k),rs(y,k))[0,1])); print(R)
p='公开汇报/制作/数据.json'; O=json.load(open(p)); O['crossp']=R; json.dump(O,open(p,'w'),ensure_ascii=False)
