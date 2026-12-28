"""甲段正式考试（只跑一次）。用法 76 季 | h5 | sum"""
import sys,json,hashlib; sys.path.insert(0,'src'); from era_lib import *; from importlib import import_module
b=open('分时段同尺子方案.md','rb').read().split('\n---\n# 执行记录'.encode())[0]; assert hashlib.sha256(b).hexdigest()==open('output/era_hash.txt').read().split()[0]
c=.58; k=sys.argv[1]; TS=(2008,2009,2010,2011)
if k.isdigit():
    s=int(k); tr=[t for t in SEAS if t!=s]; F=Fit(tr,'T'); o=F.solve(200,3000); O=dict(T=score(c*F.delta(o,s),s),ind=score(c*F.delta(o,s,'ind'),s)); Fb=Fit(tr,'B'); O['B']=score(Fb.delta(Fb.solve(200,10000),s),s); Fa=Fit(tr,'A'); O['A']=score(Fa.delta(Fa.solve(400,1000),s),s); O['pl']=[]
    for q in range(5): Fp=Fit(tr,'T',shuffle=np.random.default_rng(100*s+q)); O['pl'].append(score(Fp.delta(Fp.solve(200,3000),s,'ind',shuffle=np.random.default_rng(7*s+q)),s))
    D=c*F.delta(o,s); n0=np.bincount(Z.i[Z.s.isin(tr)],Z.n[Z.s.isin(tr)],len(PID)); el=np.where((F.mn>=20)&(GV!='GK'))[0]; st=el[D[el]>=np.quantile(D[el],.95)]; m_=OK&(S==s)&~FM; q=M[m_]; W=[]
    for side,XX in(('h',H),('a',A)):
        V=XX[m_][:,st].toarray(); tt=q[side].values; W.append((V,tt))
    V=np.vstack([W[0][0],W[1][0]]); tt=np.r_[W[0][1],W[1][1]]; use=np.zeros(V.shape,bool)
    for u in np.unique(tt): i=tt==u; n1=V[i].sum(0); use[np.ix_(i,(n1>=5)&(i.sum()-n1>=5))]=True
    x,y,g=score(D,s); d=(V*use).sum(1); dd=d-pd.Series(d).groupby(tt).transform('mean').values; kk=use.any(1); O['star']=(dd[kk],x[kk],y[kk],g[kk],int(use.any(0).sum())); pd.to_pickle(O,f'data/era_exam_{s}.pkl')
elif k=='h5':
    F=Fit(SEAS,'T'); o=F.solve(200,3000); d11=c*np.mean([feats(t,SEAS,'T',incl=True)@o['beta'] for t in(2014,2015)],0)+c*o['r']
    MF=import_module('67_bridge_focal'); from bridge_lib import Fit as BF; import bridge_lib as BL; G=BF(MF.YR,'D',False); og=G.solve(200,1000); d37=.5*(np.mean([MF.feats_in(t,MF.YR,'D')@og['beta'] for t in(2014,2015)],0)+og['r']); b37=pd.Series(d37,index=BL.PID); n=np.bincount(Z.i[Z.s.isin([2014,2015])],Z.n[Z.s.isin([2014,2015])],len(PID)); el=np.where((n>=25)&np.isin(GV,['AM','CF'])&~np.isin(TM,FOC)&np.isin(TM,BL.PID))[0]; d=d11[el]-b37.reindex(TM[el]).values; pd.to_pickle((el,d,d11,b37),'data/era_h5.pkl'); r=np.random.default_rng(76).permutation(len(el)); a,b_=r[:len(r)//2],r[len(r)//2:]; mu,sd=d[a].mean(),d[a].std(ddof=1); O=dict(n=len(el),mean=float(mu),tau=float(sd),ratio=float((((d[b_]-mu)/sd)**2).mean()),corr=float(np.corrcoef(d11[el],b37.reindex(TM[el]))[0,1]),sd11=float(d11[el].std()),sd37=float(b37.reindex(TM[el]).std())); print('H5',{q:round(v,3) for q,v in O.items()}); json.dump(O,open('output/era_h5.json','w'))
else:
    E_={s:pd.read_pickle(f'data/era_exam_{s}.pkl') for s in TS}; O={}; R={n:summ([E_[s][n] for s in TS],B=4000) for n in('T','ind','B','A')}
    for n,a in R.items(): O[n]=dict(slope=a['slope'],slope_ci=np.percentile(a['sl'],[2.5,97.5]).tolist(),corr=a['corr'],corr_ci=np.percentile(a['co'],[2.5,97.5]).tolist(),n=a['n']); print(n,{q:np.round(v,4).tolist() for q,v in O[n].items()})
    O['P_T_gt_A']=float((R['T']['co']>R['A']['co']).mean()); O['P_T_gt_B']=float((R['T']['co']>R['B']['co']).mean()); print('H2 11项>只用正负值',O['P_T_gt_A'],' 11项>进球助攻',O['P_T_gt_B']); O['by']={s:summ([E_[s]['T']],B=10)['slope'] for s in TS}; print('逐季斜率',{s:round(v,2) for s,v in O['by'].items()})
    O['placebo']=[summ([E_[s]['pl'][q] for s in TS],B=10)['corr'] for q in range(5)]; print('H3 安慰剂',np.round(O['placebo'],4),'均值',round(np.mean(O['placebo']),4),'2SE',round(2/np.sqrt(R['T']['n']),4))
    F2=import_module('75_era_fin2'); D=F2.etab(); D=D[~np.isin(TM[D.id.values],FOC)]; X_=[];Y_=[];by={}
    for s in TS:
        q=D[D.s!=s]; w=.75**(abs(q.s-s)-1); a=pd.DataFrame(dict(id=q.id,g=q.g*w,x=q.x*w)).groupby('id').sum(); f=(a.g+8)/(a.x+8)-1; t=D[(D.s==s)&D.id.isin(f.index)]; v=np.sqrt(np.maximum(t.x,.3)); x=(f.reindex(t.id).values*t.x/v).values; y=((t.g-t.x)/v).values; X_.append(x);Y_.append(y); by[s]=round(float(x@y/(x@x)),2)
    x,y=np.concatenate(X_),np.concatenate(Y_); b_=x@y/(x@x); se=np.sqrt(((y-b_*x)**2).mean()/(x@x)); O['fin']=[float(b_),float(se)]; print('H4 把握机会 斜率',round(b_,3),'±',round(se,3),by,'样本',len(x))
    S_=[E_[s]['star'] for s in TS]; d,p,y,g=[np.concatenate([z[i] for z in S_]) for i in range(4)]; u,ii=np.unique(g,return_inverse=True); m=np.array([np.bincount(ii,d*y),np.bincount(ii,d*p)]); rng=np.random.default_rng(1); a=m@np.array([np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)) for _ in range(3000)]).T; O['star']=[float(m[0].sum()/m[1].sum()),*np.percentile(a[0]/a[1],[2.5,97.5]).tolist(),sum(z[4] for z in S_)]; print('参考：前5%球员缺阵 实际÷预测',np.round(O['star'],2)); json.dump(O,open('output/era_exam.json','w'),default=float)
