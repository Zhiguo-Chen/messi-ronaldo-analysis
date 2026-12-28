"""D1 去重版本在考试赛季的预测力；D2 造机会与把握机会是否重复；K4 微观相加能否还原整季"""
import sys,os; sys.path.insert(0,'src'); import bridge_lib as B; from bridge_lib import *; OUT=os.environ.get('AUD','data/audit'); rng=np.random.default_rng(94); F={s:pd.read_pickle(f'{OUT}/fit_{s}.pkl') for s in range(2016,2025)}; EX=range(2020,2025)
def boot(g,mom,n=4000):   # 按球队赛季重抽样
    u,ix=np.unique(g,return_inverse=True); M=np.stack([np.bincount(ix,m) for m in mom]); W=rng.multinomial(len(u),np.ones(len(u))/len(u),n); return M.sum(1),(W@M.T).T
print('== D1 考试赛季预测相关（同一批比赛）'); X={}
for n in('主版本','主成分','去高相关','七主题','五项'):
    x,y,g=[np.concatenate([F[s][n+'_s'][i] for s in EX]) for i in(0,1,2)]; X[n]=(x,y,g)
g=X['主版本'][2]; u,ix=np.unique(g,return_inverse=True); W=rng.multinomial(len(u),np.ones(len(u))/len(u),4000); co={}
for n,(x,y,_) in X.items(): m=np.stack([np.bincount(ix,v) for v in(x*y,x*x,y*y)]); a=W@m.T; co[n]=a[:,0]/np.sqrt(a[:,1]*a[:,2]); p=m.sum(1); print(n,'相关',round(p[0]/np.sqrt(p[1]*p[2]),4),'斜率',round(p[0]/p[1],2),'比主版本低的概率',round(float((co[n]<co['主版本']).mean()),2))
print('== D2 两步是否重复：用过去赛季的估计预测本场（首发十一人之和，同队同季内）'); R=[]
for s in EX:
    k=(C0.season==s).values; q=C0[k]; A=np.c_[LX[k]@F[s]['主版本'],LX[k]@F[s]['fin'],q.gd.values.astype(float),q.xgd.values.astype(float)]; r=resid(A,k); R.append(np.c_[r,(q.cid*10000+s).values])
R=np.concatenate(R); g=R[:,4]; print('球队场次',len(R),'两项之间的相关',round(np.corrcoef(R[:,0],R[:,1])[0,1],3),'标准差',R[:,:4].std(0).round(3))
def reg(Y,cols):
    u,ix=np.unique(g,return_inverse=True); Xm=R[:,cols]; XtX=np.stack([np.bincount(ix,Xm[:,i]*Xm[:,j]) for i in range(len(cols)) for j in range(len(cols))]); Xty=np.stack([np.bincount(ix,Xm[:,i]*Y) for i in range(len(cols))]); W=rng.multinomial(len(u),np.ones(len(u))/len(u),3000); a=(W@XtX.T).reshape(-1,len(cols),len(cols)); b=np.linalg.solve(a,(W@Xty.T)[:,:,None])[:,:,0]; p=np.linalg.solve(XtX.sum(1).reshape(len(cols),-1),Xty.sum(1)); return p.round(2),b.std(0).round(2),np.percentile(b,[2.5,97.5],axis=0).round(2).tolist()
for nm,Y in(('真实净胜球',R[:,2]),('预期净胜球',R[:,3]),('净胜球−预期（把握）',R[:,2]-R[:,3])): print(nm,'一起放入 [造机会,把握]',*reg(Y,[0,1]),'| 只放造机会',*reg(Y,[0])[:2],'| 只放把握',*reg(Y,[1])[:2])
print('== 换季口径：本季净胜球变化 ~ 阵容两项之和的变化（球队整季）'); CA=pd.read_pickle('data/br_C.pkl')
T=[]
for s in EX:
    a=C0.season.values==s; b=C0.season.values==s-1; q=C0[a]; p=C0[b]; f=lambda v,k,Q:pd.Series(LX[k]@v).groupby(Q.cid.values).mean(); st=C0[~C0.cid.isin(FCL)].groupby(['cid','season'])[['gd','xgd']].mean(); t=pd.DataFrame(dict(x1=f(F[s]['主版本'],a,q)-f(F[s]['主版本'],b,p),x2=f(F[s]['fin'],a,q)-f(F[s]['fin'],b,p),y=st.gd.xs(s,level=1),y0=st.gd.xs(s-1,level=1),e=st.xgd.xs(s,level=1),e0=st.xgd.xs(s-1,level=1),lg=C0.drop_duplicates(['cid','season']).query('season==@s').set_index('cid').league)).dropna(); 
    for c in('x1','x2','y','y0','e','e0'): t[c]-=t.groupby('lg')[c].transform('mean')
    T.append(t)
T=pd.concat(T); 
for nm,y,y0 in(('净胜球','y','y0'),('预期净胜球','e','e0')): H=T[['x1','x2',y0]].values; b=np.linalg.lstsq(H,T[y].values,rcond=None)[0]; e=T[y].values-H@b; V=np.linalg.inv(H.T@H)*e.var()*len(e)/(len(e)-3); print(nm,'系数[造机会,把握,上季]',b.round(2),'±',np.sqrt(np.diag(V)).round(2),'n',len(T))
print('== K4 微观相加还原整季'); full=pd.read_pickle(f'{OUT}/fit_full.pkl'); L=pd.read_pickle('data/br_L.pkl'); key=pd.Series(np.arange(len(CA)),index=pd.MultiIndex.from_arrays([CA.game_id,CA.cid])); r_=key.reindex(pd.MultiIndex.from_arrays([L.game_id,L.club_id])).values; c_=L.player_id.map(IX).values; ok=np.isfinite(r_)&np.isfinite(c_); LA=sparse.csr_matrix((np.ones(ok.sum()),(r_[ok].astype(int),c_[ok].astype(int))),shape=(len(CA),len(PID)))
fin=np.nan_to_num(sys.modules['bridge_lib'].Z0.pipe(lambda z:0) if False else 0.); res={}
for lab,yrs in(('只用此前赛季',range(2016,2025)),('含当季',range(2014,2025))):
    Q=[]
    for s in yrs:
        k=(CA.season==s).values; d=(F[s]['主版本'],F[s]['fin']) if lab=='只用此前赛季' else (full['主版本']['all'][s],F[max(s,2016)]['fin'] if s<2024 else F[2024]['fin']); q=CA[k]; t=pd.DataFrame(dict(cid=q.cid.values,club=q.club.values,lg=q.league.values,gd=q.gd.values,xgd=q.xgd.values,a=LA[k]@d[0],b=LA[k]@d[1])).groupby(['cid','club','lg'])[['gd','xgd','a','b']].mean().reset_index(); t['s']=s
        for c in('gd','xgd','a','b'): t[c]-=t.groupby('lg')[c].transform('mean')
        Q.append(t)
    Q=pd.concat(Q); Q['x']=Q.a+Q.b; b=np.polyfit(Q.x,Q.gd,1); e=Q.gd-Q.x; print(lab,'球队赛季',len(Q),'斜率',round(b[0],2),'相关',round(np.corrcoef(Q.x,Q.gd)[0,1],3),'真实标准差',round(Q.gd.std(),2),'相加标准差',round(Q.x.std(),2),'还原比例(方差)',round(1-(Q.gd-Q.x).var()/Q.gd.var(),2)); z=Q.assign(e=e).groupby('club').agg(n=('e','size'),gd=('gd','mean'),x=('x','mean'),e=('e','mean')); print(z[z.n>=8].sort_values('gd',ascending=False).head(9).round(2).to_string()); res[lab]=Q
pd.to_pickle(res,f'{OUT}/closure.pkl')
