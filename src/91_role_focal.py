"""两人的角色构成（2014/15 起）与试算；C罗早年边锋痕迹（ESD 2008/09–2015/16）"""
import sys; sys.path.insert(0,'src'); import pandas as pd,numpy as np,json; k=sys.argv[1]
if k=='mix':
    q=pd.read_pickle('data/role_rates.pkl'); P=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','name','sub_position','position']).set_index('player_id'); q['tot']=q[['fed','loose','self','cre']].sum(1); T=['fed','loose','self','cre']; F={28003:'梅西',8198:'C罗'}
    for p,n in F.items():
        z=q[(q.player_id==p)&(q.m>450)]; print(n); print((z[T].div(z.m/90,axis=0)).assign(season=z.season,喂饼捡漏占比=(z.fed+z.loose)/z.tot,创造占比=z.cre/z.tot).round(2).to_string(index=False)); s=z[T].sum()/z.m.sum()*90; print('  合计每90',s.round(3).to_dict(),'占比',(s/s.sum()).round(2).to_dict())
    c=q.groupby('player_id')[T+['m','tot']].sum(); c=c[c.m>=5400]; c['pos']=P.sub_position.reindex(c.index); f=c[c.pos.isin(['Centre-Forward','Left Winger','Right Winger','Second Striker'])]; fs=(f.fed+f.loose)/f.tot; cs=f.cre/f.tot; ct=f.cre/f.m*90; ft=(f.fed+f.loose)/f.m*90
    for p,n in F.items(): print(n,'在',len(f),'名前锋/边锋里的百分位：吃饼占比',round((fs<fs[p]).mean()*100),'创造占比',round((cs<cs[p]).mean()*100),'每90创造量',round((ct<ct[p]).mean()*100),'每90吃饼量',round((ft<ft[p]).mean()*100),f'占比 {fs[p]:.2f}/{cs[p]:.2f}')
    g=f[f.m>=9000].assign(fs=fs,cs=cs,n=P.name.reindex(f.index)); print('参照',{r.n:(round(r.fs,2),round(r.cs,2)) for r in g.itertuples() if r.n in('Robert Lewandowski','Karim Benzema','Luis Suárez','Neymar','Mauro Icardi','Ciro Immobile','Harry Kane','Mohamed Salah','Kylian Mbappé','Edinson Cavani','Antoine Griezmann','Erling Haaland')})
    # 试算：价格取全样本（本队 xG 口径），误差来自价格的重抽样
    rng=np.random.default_rng(91); r={p:(q[(q.player_id==p)][T].sum()/q[q.player_id==p].m.sum()*90).values for p in F}; pos=f[T].sum().values/f.m.sum()*90; z_=np.load('data/role_price.npz'); pr=z_['b'][:4,0]; D=z_['bs'][:,:4,0]   # 整套重抽样，保留各价格之间的相关
    one=json.load(open('output/var.json'))['params']['KEEP']; print('不分类型的留存率',round(one,3))
    for p,n in F.items(): v=(D*(r[p]-pos)).sum(1); print(n,'按类型定价 比普通前锋多带来',round(((r[p]-pos)*pr).sum(),3),'±',round(v.std(),3),' 不分类型',round((r[p]-pos).sum()*one,3))
    v=(D*(r[28003]-r[8198])).sum(1); print('梅西−C罗 分类型',round(v.mean(),3),np.percentile(v,[2.5,97.5]).round(3),'把握',round((v>0).mean(),3),'（只含价格误差）')
else:
    import glob; ev=pd.read_pickle('data/era_ev.pkl'); X=pd.read_pickle('data/era_xi.pkl'); pl=pd.read_pickle('data/era_pl.pkl'); M=pd.read_pickle('data/era_M.pkl') if glob.glob('data/era_M.pkl') else pd.read_pickle('data/era_m.pkl'); C=['goals','assists','son','soff','blocked','head','crs','corner','fld']
    for tm,n in((8198,'C罗'),(28003,'梅西')):
        p=pl.index[pl.tm==tm][0]; x=X[(X.pid==p)&X.id.isin(M.id[M.ev])].merge(ev.rename(columns={'mid':'id'}),on=['id','pid'],how='left').fillna(0); g=x.groupby('s'); print(n); print(g[C].mean().assign(n=g.size()).round(2).to_string())
