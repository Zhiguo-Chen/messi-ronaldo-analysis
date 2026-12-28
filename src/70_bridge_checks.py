"""补充检查：顶尖球员外推；公认高下（身价）考新尺子"""
import sys,json; sys.path.insert(0,'src'); from bridge_lib import *
if sys.argv[1]=='top':
    s=int(sys.argv[2]); tr=list(range(2014,s)); F=Fit(tr,'D',False); D=.5*F.delta(F.solve(200,1000),s); q=Z0[Z0.season.isin([s-1,s-2])].groupby('tm').tmin.sum().reindex(PID).fillna(0).values; el=np.where((q>=900)&(GV!='GK'))[0]; R={}
    for nm,lo in(('前1%',.99),('前2%',.98),('前5%',.95),('前10%',.90)):
        st=el[D[el]>=np.quantile(D[el],lo)]; m_=(C0.season==s).values; Q=C0[m_]; A=LX[m_][:,st].toarray(); g=(Q.cid*10000+s).values; use=np.zeros(A.shape,bool)
        for u in np.unique(g): i=g==u; n1=A[i].sum(0); ok=(n1>=3)&(i.sum()-n1>=3); use[np.ix_(i,ok)]=True
        d=(A*use).sum(1); kk=use.any(1); R[nm]=(resid(d,m_)[:,0][kk],resid(LX[m_]@D,m_)[:,0][kk],resid(Q.xgd.values.astype(float),m_)[:,0][kk],g[kk],int(use.any(0).sum()))
    pd.to_pickle(R,f'data/br_top_{s}.pkl')
else:
    import joint_lib as JL; from importlib import import_module; MF=import_module('67_bridge_focal'); from onball_lib import hit
    YR=MF.YR; F=Fit(YR,'D',False); o=F.solve(200,1000); a=.5*(MF.feats_in(2018,YR,'D')@o['beta']+o['r']); x=Z0[Z0.npxg.notna()].groupby('tm').apply(lambda q:(q.npxg*q.season.map(MF.T.FAC)).sum()/q.umin.sum()*90,include_groups=False); fi_=(MF.f.reindex(PID)*x.reindex(PID)).fillna(0).values; N=pd.DataFrame(dict(new=a+fi_,chance=a),index=PID)
    d=JL.load('week'); y,e,_=JL.comb(d['Y'],d['E']); R=pd.DataFrame(y,columns=JL.MS,index=d['ids']); R['str'],R['n1']=d['str'],d['n1']; R=R.join(N,how='inner'); P=pd.read_csv('data/raw/tm/players.csv.gz').set_index('player_id'); R=R.join(P[['name','position','highest_market_value_in_eur','date_of_birth']]); R['by']=pd.to_datetime(R.date_of_birth).dt.year; R=R.dropna(subset=['highest_market_value_in_eur','by']); R=R[R.position.isin(['Attack','Midfield','Defender'])&~R.index.isin(FOC)]; R[JL.MS]=R[JL.MS].fillna(R[JL.MS].median()); v,b,s,p,n1=(R[c].values for c in('highest_market_value_in_eur','by','str','position','n1')); Q=(v[:,None]>=3*v[None])&(abs(b[:,None]-b[None])<=3); print('球员',len(R)); O={}
    near=(abs(s[:,None]-s[None])<=.15)&(np.minimum(n1[:,None],n1[None])>=.75*np.maximum(n1[:,None],n1[None])); rng=np.random.default_rng(70)
    for nm,q in(('全部',Q),('球队和出场相近',Q&near),('  其中同位置',Q&near&(p[:,None]==p[None])),('名后卫对普通前锋(相近)',Q&near&((p=='Defender')[:,None]&(p=='Attack')[None])),('名前锋对普通后卫(相近)',Q&near&((p=='Attack')[:,None]&(p=='Defender')[None]))):
        i,j=np.where(q); H=np.stack([hit(R[c].values.astype(float),i,j) for c in('new','rg','rx','px','ga','gd','str','n1')],1); bs=[]
        for _ in range(200): w=np.bincount(rng.integers(0,len(R),len(R)),minlength=len(R)); w=w[i]*w[j]; bs.append(w@H/w.sum())
        bs=np.array(bs); h=H.mean(0); O[nm]=dict(n=len(i),新=h[0],正负值=h[1],xG正负值=h[2],个人xG产出=h[3],进球助攻=h[4],有他没他=h[5],只看球队=h[6],只看出场=h[7],新减球队=[h[0]-h[6],*np.percentile(bs[:,0]-bs[:,6],[2.5,97.5])]); print(nm,{k:(np.round(z,3).tolist() if k!='n' else z) for k,z in O[nm].items()})
    json.dump(O,open('output/bridge_consensus.json','w'),ensure_ascii=False,default=float)
