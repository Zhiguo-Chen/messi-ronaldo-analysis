"""外部审查 M1、M2：赔率评分（首发名单对赔率隐含净胜球的岭回归，只用过去赛季）与模型评分赛跑。规则见 外部审查处理方案.md"""
import sys,json; sys.path.insert(0,'src'); from bridge_lib import *
OUT='data/audit'
def rating(train,lams):
    k=C0.season.isin(train).values&C0.y_ms.notna().values; q=C0[k]; g=pd.factorize(q.cid*10000+q.season)[0]; y=resid(q.y_ms.values,k)[:,0]; X=LX[k].astype(float); n1=np.asarray(X.sum(0)).ravel(); kp=np.where(n1>=5)[0]; X=X[:,kp]; S=sparse.csr_matrix((np.ones(len(g)),(g,np.arange(len(g)))))@X; ng=np.bincount(g); G=(X.T@X-S.T@sparse.diags(1/ng)@S).toarray(); b=X.T@y; o={}   # y 已在队季内去均值，X 的去均值由 G 完成
    for l in lams: r=np.zeros(len(PID)); r[kp]=np.linalg.solve(G+l*np.eye(len(kp)),b); o[l]=r
    return o
def xs(s,v,y):
    k=((C0.season==s)&C0.y_ms.notna()).values; return resid(LX[k]@v,k)[:,0],resid(C0.loc[k,y].values.astype(float),k)[:,0],(C0.cid[k]*10000+s).values
if __name__=='__main__':
    R=rating([2014,2015,2016],[5,20,80,320]); c={l:stat(*xs(2017,r,'xgd')[:2])[1] for l,r in R.items()}; lam=max(c,key=c.get); print('2017 考察',{k:round(v,4) for k,v in c.items()},'选',lam); D=[]
    for s in range(2018,2025):
        m=rating(range(2014,s),[lam])[lam]; f=pd.read_pickle(f'{OUT}/fit_{s}.pkl'); a=f['主版本']; fi=np.nan_to_num(f['fin']); A,Yx,g=xs(s,a,'xgd'); AF,Yg,_=xs(s,a+fi,'gd'); B=xs(s,m,'gd')[0]; YM=xs(s,m,'y_ms')[1]; D.append(np.c_[A,AF,B,Yx,Yg,YM,g]); pd.to_pickle(m,f'{OUT}/mk_{s}.pkl'); print(s,'完成',flush=True)
    D=np.vstack(D); g=pd.factorize(D[:,6])[0]; rng=np.random.default_rng(130); O=dict(lam=lam)
    def fit(X,y):
        P=np.einsum('ni,nj->nij',X,X); Q=X*y[:,None]; n=g.max()+1; GP=np.array([[np.bincount(g,P[:,i,j]) for j in range(X.shape[1])] for i in range(X.shape[1])]); GQ=np.array([np.bincount(g,Q[:,i]) for i in range(X.shape[1])]); b=np.linalg.solve(GP.sum(2),GQ.sum(1)); W=rng.multinomial(n,np.ones(n)/n,4000); bs=np.array([np.linalg.solve(GP@w,GQ@w) for w in W]); return b,bs
    for nm,cols,y in (('xG差：只用模型',[0],3),('xG差：只用赔率评分',[2],3),('xG差：一起',[0,2],3),('进球差：只用模型',[1],4),('进球差：只用赔率评分',[2],4),('进球差：一起',[1,2],4),('当季赔率：只用模型',[1],5),('当季赔率：只用赔率评分',[2],5)):
        b,bs=fit(D[:,cols],D[:,y]); O[nm]=dict(b=b.tolist(),ci=np.percentile(bs,[2.5,97.5],axis=0).T.tolist()); 
        if len(cols)==2: O[nm]['cov']=np.cov(bs.T).tolist()
        r=D[:,cols]@b; O[nm]['corr']=float(np.corrcoef(r,D[:,y])[0,1]); print(nm,'系数',np.round(b,2),'区间',np.round(O[nm]['ci'],2).tolist(),'相关',round(O[nm]['corr'],4))
    print('两种评分的首发合计相关',round(np.corrcoef(D[:,1],D[:,2])[0,1],3),'标准差',D[:,1].std().round(3),D[:,2].std().round(3),'场次',len(D)); json.dump(O,open(f'{OUT}/ext_m2.json','w'),ensure_ascii=False)
