"""不同类型产出值多少（试跑；规则先写）
球员在其他赛季的场均 喂饼/捡漏/自造/给队友创造 xG（向同位置平均收缩）→ 首发十一人相加 → 解释同队同季内每场 xG 的涨落（扣对手、主客、赛季进程）。三人的比赛不参与。
价格 = 首发里这类产出每多 1，球队当场多多少 xG。同时看进攻（本队 xG）和净值（xG 差）。
放行：“自造或创造 − 喂饼”的差，全样本 95% 区间不含 0，且 2014–2018 与 2019–2024 两半同号，才用它给两人定价；否则只公布两人的构成，不据此判高下。
fwd：同一检验只让前场球员(AM/CF)的产出带类型，其余位置合并成一项。"""
import sys; sys.path.insert(0,'src'); from bridge_lib import *; k=sys.argv[1]; rng=np.random.default_rng(89)
s=pd.read_pickle('data/c_s.pkl'); import unicodedata; nz=lambda s:unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower().replace('-',' ').strip()
d=pd.read_pickle('data/role_shots.pkl'); U=pd.unique(pd.concat([d.player.astype(str),d.player_assisted.astype(str)])); mp={u:nz(u) for u in U}; d['nm']=d.player.astype(str).map(mp); d['na']=d.player_assisted.astype(str).map(mp)
a=pd.read_pickle('data/c_ap.pkl'); a=a[a.season.between(2014,2024)]; key=a[['game_id','nm','player_id']].drop_duplicates(['game_id','nm']); sh=d.merge(key,on=['game_id','nm']); cr=d[d.as_].merge(key.rename(columns={'nm':'na'}),on=['game_id','na'])
q=sh.pivot_table(index=['player_id','season'],columns='ty',values='xG',aggfunc='sum').fillna(0); q['cre']=cr.groupby(['player_id','season']).xG.sum(); mn=a.groupby(['player_id','season']).minutes_played.sum(); q=q.reindex(mn.index).fillna(0); q['m']=mn; q=q.reset_index(); q['i']=q.player_id.map(IX); q=q[q.i.notna()]; q['i']=q.i.astype(int); q.to_pickle('data/role_rates.pkl') if k=='all' else None; TY=['fed','loose','self','cre']
def rate(t,K=900.,rec=.75):
    z=q[q.season!=t]; w=rec**(abs(z.season-t)-1).values; b=np.bincount(z.i,z.m*w,len(PID)); F=[]
    for c in TY: x=np.bincount(z.i,z[c]*w,len(PID)); pm={g:x[GV==g].sum()/max(b[GV==g].sum(),1) for g in GR}; p0=np.array([pm[g] for g in GV]); F.append((x+K*p0)/(b+K)*90)
    return np.array(F).T
XS=[];YS=[];G_=[];SE=[]; f=np.isin(GV,['AM','CF'])
for t in range(2014,2025):
    m=(C0.season==t).values; R=rate(t)
    if k=='fwd': R=np.c_[R*f[:,None],R.sum(1)*~f]
    XS.append(resid(np.asarray(LX[m]@R),m)); YS.append(np.c_[resid(C0.txg[m].values.astype(float),m),resid(C0.xgd[m].values.astype(float),m)]); G_.append((C0.cid[m]*10000+t).values); SE.append(np.full(m.sum(),t))
X=np.concatenate(XS);Y=np.concatenate(YS);g=np.concatenate(G_);se=np.concatenate(SE); nms=['喂饼','捡漏','自造','创造']+(['其他位置合计'] if k=='fwd' else [])
def est(sel,B=1500):
    x,y,h=X[sel],Y[sel],g[sel]; u,ix=np.unique(h,return_inverse=True); p=x.shape[1]; XX=np.zeros((len(u),p,p)); XY=np.zeros((len(u),p,2)); np.add.at(XX,ix,x[:,:,None]*x[:,None,:]); np.add.at(XY,ix,x[:,:,None]*y[:,None,:]); b=np.linalg.solve(XX.sum(0),XY.sum(0)); bs=[]
    for _ in range(B): w=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)); bs.append(np.linalg.solve(np.tensordot(w,XX,1),np.tensordot(w,XY,1)))
    return b,np.array(bs),len(x)
print('==',k,'同队季内各类标准差',np.round(X.std(0),3),'相关',np.round(np.corrcoef(X[:,:4].T)[0],2))
for n,sel in(('全部',se>0),('2014–2018',se<2019),('2019–2024',se>=2019)):
    b,bs,N=est(sel)
    if k=='all' and n=='全部': np.savez('data/role_price.npz',b=b,bs=bs)
    for j,yn in enumerate(('本队xG','xG差')):
        print(n,N,yn,{m:f'{b[i,j]:.2f}±{bs[:,i,j].std():.2f}' for i,m in enumerate(nms)}); D=[('自造−喂饼',2,0),('创造−喂饼',3,0)]
        print('     ',{l:f'{b[u,j]-b[v,j]:+.2f} [{np.percentile(bs[:,u,j]-bs[:,v,j],2.5):.2f},{np.percentile(bs[:,u,j]-bs[:,v,j],97.5):.2f}]' for l,u,v in D})
