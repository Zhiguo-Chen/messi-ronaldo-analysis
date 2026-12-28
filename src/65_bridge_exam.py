"""桥一、桥二正式考试（只跑一次）。用法 65 季 | 65 g5 | 65 sum"""
import sys,json,hashlib; sys.path.insert(0,'src'); from bridge_lib import *; from importlib import import_module; T=import_module('64_bridge_tune')
b=open('影响力重建方案.md','rb').read().split('\n---\n# 执行记录'.encode())[0]; assert hashlib.sha256(b).hexdigest()==open('output/bridge_hash.txt').read().split()[0]
c=.5; k=sys.argv[1]; TS=range(2020,2025)
if k.isdigit():
    s=int(k); tr=list(range(2014,s)); F=Fit(tr,'D',False); o=F.solve(200,1000); D=c*F.delta(o,s); O={'D':score({s:D}),'Dz':score({s:c*F.delta(o,s,'z')}),'tD':turnover(s,D,c*F.delta(o,s-1))}
    Fb=Fit(tr,'B',False); ob=Fb.solve(400,20000); O['B']=score({s:Fb.delta(ob,s)}); O['tB']=turnover(s,Fb.delta(ob,s),Fb.delta(ob,s-1)); Fa=Fit(tr,'A',False); oa=Fa.solve(400,1000); O['A']=score({s:Fa.delta(oa,s)}); O['tA']=turnover(s,Fa.delta(oa,s),Fa.delta(oa,s-1)); O['pl']=[]
    for q in range(6): g=np.random.default_rng(1000*s+q); Fp=Fit(tr,'D',False,shuffle=g); op=Fp.solve(200,1000); O['pl'].append(score({s:Fp.delta(op,s,'z')}))
    # 明星缺阵
    q=Z0[Z0.season.isin([s-1,s-2])].groupby('tm').tmin.sum().reindex(PID).fillna(0).values; el=np.where((q>=900)&(GV!='GK'))[0]; st=el[D[el]>=np.quantile(D[el],.95)]; m=(C0.season==s).values; Q=C0[m]; A=LX[m][:,st].toarray(); g=(Q.cid*10000+s).values; use=np.zeros(A.shape,bool)
    for u in np.unique(g): i=g==u; n1=A[i].sum(0); ok=(n1>=5)&(i.sum()-n1>=5); use[np.ix_(i,ok)]=True
    d=(A*use).sum(1); kk=use.any(1); O['star']=(resid(d,m)[:,0][kk],c*0+resid(LX[m]@D,m)[:,0][kk],resid(Q.xgd.values.astype(float),m)[:,0][kk],g[kk],int(use.any(0).sum()))
    # 市场身价作参照（开季前最近一次）
    v=pd.read_csv('data/raw/tm/player_valuations.csv.gz',usecols=['player_id','date','market_value_in_eur'],parse_dates=['date']); v=v[(v.date<f'{s}-09-10')&(v.date>=f'{s-2}-07-01')].sort_values('date').drop_duplicates('player_id',keep='last').set_index('player_id').market_value_in_eur; lv=np.log(v.reindex(PID).clip(lower=2e5)); lv=lv.fillna(lv.quantile(.2)).values; O['V']=score({s:lv})
    f,_=T.fin(range(2014,s),120); z=Z0[(Z0.season==s)&Z0.npxg.notna()&~Z0.tm.isin(FOC)&Z0.tm.isin(f.index)]; x=z.npxg*T.FAC[s]; w=np.sqrt(np.maximum(x,.3)); O['fin']=(f.reindex(z.tm).values*x.values/w,(z.npg.values-x.values)/w); pd.to_pickle(O,f'data/br_exam_{s}.pkl')
elif k=='g5':
    H=[]
    for ss in(range(2014,2025,2),range(2015,2025,2)):
        F=Fit(list(ss),'D',False); o=F.solve(200,1000); s2=o['s2']; V=np.full(len(PID),np.nan); V[F.kp]=s2*np.diag(cho_solve(F.c,np.eye(len(F.kp)))); H.append((o['r'],V,s2/200,F.mn))
    (a,Va,t2,ma),(b_,Vb,t2b,mb)=H; ok=(ma>=2700)&(mb>=2700)&np.isfinite(Va)&np.isfinite(Vb); t2=(t2+t2b)/2; e=(t2-Va)+(t2-Vb)-2*(t2-Va)*(t2-Vb)/t2; r=((a-b_)**2/e)[ok]; rng=np.random.default_rng(5); bs=[r[rng.integers(0,len(r),len(r))].mean() for _ in range(2000)]; O=dict(ratio=float(r.mean()),ci=np.percentile(bs,[2.5,97.5]).tolist(),n=int(ok.sum()),corr=float(np.corrcoef(a[ok],b_[ok])[0,1])); print('G5',O); json.dump(O,open('output/bridge_g5.json','w'))
else:
    E={s:pd.read_pickle(f'data/br_exam_{s}.pkl') for s in TS}; cat=lambda n:[np.concatenate([E[s][n][i] for s in TS]) for i in(0,1,2)]; X={n:cat(n) for n in('D','Dz','B','A','V')}; g=X['D'][2]; u,ix=np.unique(g,return_inverse=True); rng=np.random.default_rng(65); O={'n':len(g)}
    def mom(x,y): return np.array([np.bincount(ix,x*y),np.bincount(ix,x*x),np.bincount(ix,y*y)])
    Mo={n:mom(*X[n][:2]) for n in X}; W=np.array([np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)) for _ in range(4000)]); sl={};co={}
    for n in Mo: a=Mo[n]@W.T; sl[n]=a[0]/a[1]; co[n]=a[0]/np.sqrt(a[1]*a[2]); p=Mo[n].sum(1); O[n]=dict(slope=p[0]/p[1],slope_ci=np.percentile(sl[n],[2.5,97.5]).tolist(),corr=p[0]/np.sqrt(p[1]*p[2]),corr_ci=np.percentile(co[n],[2.5,97.5]).tolist()); print(n,{k_:np.round(v,4) for k_,v in O[n].items()})
    O['P_D_gt_A']=float((co['D']>co['A']).mean()); O['P_D_gt_B']=float((co['D']>co['B']).mean()); O['P_D_gt_V']=float((co['D']>co['V']).mean()); print('D>A',O['P_D_gt_A'],'D>B',O['P_D_gt_B'],'D>身价',O['P_D_gt_V'])
    pl=[stat(np.concatenate([E[s]['pl'][q][0] for s in TS]),np.concatenate([E[s]['pl'][q][1] for s in TS]))[1] for q in range(6)]; O['placebo']=pl; print('安慰剂相关',np.round(pl,4),'均值',round(np.mean(pl),4),'标准误',round(1/np.sqrt(len(g)),4))
    d,p,y,gs=[np.concatenate([E[s]['star'][i] for s in TS]) for i in range(4)]; uu,ii=np.unique(gs,return_inverse=True); m=np.array([np.bincount(ii,d*y),np.bincount(ii,d*p),np.bincount(ii,d*d)]); WW=np.array([np.bincount(rng.integers(0,len(uu),len(uu)),minlength=len(uu)) for _ in range(4000)]); a=m@WW.T; O['star']=dict(obs=m[0].sum()/m[2].sum(),pred=m[1].sum()/m[2].sum(),ratio=m[0].sum()/m[1].sum(),ci=np.percentile(a[0]/a[1],[2.5,97.5]).tolist(),n=sum(E[s]['star'][4] for s in TS)); print('G3 明星缺阵',{k_:np.round(v,3) for k_,v in O['star'].items()})
    for n in('tD','tB','tA'): q=tstat([E[s][n] for s in TS]); O[n]=q; print('换血测试',n,np.round(q,3),'标准误约',round(1/np.sqrt(q[2]),3))
    x=np.concatenate([E[s]['fin'][0] for s in TS]);y=np.concatenate([E[s]['fin'][1] for s in TS]); b_=x@y/(x@x); se=np.sqrt(((y-b_*x)**2).mean()/(x@x)); O['fin']=[b_,se]; print('G6 把握能力 斜率',round(b_,3),'±',round(se,3)); json.dump(O,open('output/bridge_exam.json','w'),default=float,ensure_ascii=False)
