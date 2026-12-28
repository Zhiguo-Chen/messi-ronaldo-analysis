"""第二份外部审查 N2：模型说的把握准不准。三人以外的攻击手两两配对，模型的先后和赔率给出的先后对照"""
import sys,json; sys.path.insert(0,'src'); src=open('src/131_market_stars.py').read().split("O={}; tab=[]")[0]; exec(src); CM=CM.merge(pd.read_pickle('data/c_cm_close.pkl')[['game_id','cid','y_clo']].drop_duplicates(['game_id','cid']).astype({'cid':int}),on=['game_id','cid'],how='left'); CM['y_ms']=CM['y_clo']; CM=CM.dropna(subset=['y_ms']).copy(); from importlib import import_module; from scipy.stats import norm
A=import_module('93_audit_fit'); T=import_module('64_bridge_tune'); tr=list(range(2014,2025)); J=A.Base(tr); FTR={t:feats(t,tr,'D') for t in tr}; o=J.fit(FTR); f,_=T.fin(tr,120); fin=np.nan_to_num(f.reindex(PID).values)
q=Z0[Z0.npxg.notna()&(Z0.umin>0)]; ii=q.tm.map(IX); ok=ii.notna(); q,ii=q[ok],ii[ok].astype(int).values; num=np.bincount(ii,q.npxg.values*q.season.map(T.FAC).values,len(PID)); den=np.bincount(ii,q.umin.values,len(PID)); fv=fin*num/np.maximum(den,1)*90; VAL={t:.5*(FTR[t]@o['beta']+o['r'])+fv for t in tr}
mt=Z0[Z0.season.isin(tr)].groupby('tm').tmin.sum().reindex(PID).fillna(0).values; pos=np.isin(GV,['AM','CF'])&~np.isin(PID,FOC)&(mt>=5000); cand=[p for p in PID[pos] if IX[p] in set(J.kp)]; print('攻击手',len(cand),flush=True)
MM=Z0[Z0.season.isin(tr)&Z0.tm.isin(cand)].pivot_table(index='season',columns='tm',values='tmin',aggfunc='sum').reindex(index=tr,columns=cand).fillna(0).values; idx=np.array([IX[p] for p in cand]); W=MM/MM.sum(0); Zb=sum(W[k][:,None]*FTR[t][idx] for k,t in enumerate(tr)); nz=o['nz']; ks=np.searchsorted(J.kp,idx); assert (J.kp[ks]==idx).all(); E=np.zeros((len(J.kp),len(idx))); E[ks,range(len(idx))]=1; IG=cho_solve(J.c,E)[ks]; Vb=o['s2']*cho_solve(o['cf'],np.eye(nz+4)[:,:nz])[:nz]; V=.25*(Zb@Vb@Zb.T+o['s2']*IG); FS=.038   # 把握机会的误差取三位主角的量级
R=[]
for j,p in enumerate(cand):
    d=rows(p,tr,VAL)
    if not len(d): continue
    for lab,kk in (('已知',['已知']),('全部未首发',['已知','替补席','其他'])):
        z=d[d.k.isin(['首发']+kk)]; g=[z.s,z.c]; S=(z.k=='首发')*1.; S=S-S.groupby(g).transform('mean'); ss=float((S**2).sum()); n0=int((z.k!='首发').sum())
        if n0<4 or ss<2: continue
        dmn=lambda c:z[c]-z.groupby(['s','c'])[c].transform('mean'); rr=dmn('ms'); b=float((S*rr).sum()/ss); se=float(np.sqrt((S**2*(rr-b*S)**2).sum())/ss); se=np.sqrt((se**2+.25**2/ss)/2); R.append((j,lab,n0,b,se,float((S*dmn('a').fillna(0)).sum()/ss)))
R=pd.DataFrame(R,columns=['j','lab','n0','b','se','a']); R.to_pickle(f'{OUT}/close_pairs_clo.pkl'); O={}; rng=np.random.default_rng(135)
for lab,r in R.groupby('lab'):
    r=r.reset_index(drop=True); k=float((r.a*r.b/r.se**2).sum()/(r.a**2/r.se**2).sum()); i,j=np.triu_indices(len(r),1); ji,jj=r.j.values[i],r.j.values[j]; da=r.a.values[i]-r.a.values[j]; sw=np.sign(da); da=abs(da); db=(r.b.values[i]-r.b.values[j])*sw; se2=r.se.values[i]**2+r.se.values[j]**2; vd=V[ji,ji]+V[jj,jj]-2*V[ji,jj]+2*FS**2
    for tau in(0,.044):
        sd=np.sqrt(vd+2*tau**2); P=norm.cdf(da/sd); ex=norm.cdf(k*da/np.sqrt(k**2*sd**2+se2)); hit=(db>0)*1.
        for lo,hi in((.5,.75),(.75,.9),(.9,1.01)):
            m=(P>=lo)&(P<hi); 
            if m.sum()<30: continue
            bs=[]
            for _ in range(400): w=np.bincount(rng.integers(0,len(r),len(r)),minlength=len(r)); w=w[i[m]]*w[j[m]]; bs.append((w@(hit[m]-ex[m]))/max(w.sum(),1))
            c=np.percentile(bs,[2.5,97.5]); O[f'{lab}|{tau}|{lo}']=[int(m.sum()),float(P[m].mean()),float(ex[m].mean()),float(hit[m].mean()),*map(float,c)]; print(lab,'结构误差',tau,f'模型把握 {lo}–{min(hi,1)}','对数',int(m.sum()),'模型平均把握',round(P[m].mean(),3),'应有一致率',round(ex[m].mean(),3),'实际一致率',round(hit[m].mean(),3),'差的95%区间',c.round(3).tolist(),flush=True)
    print(lab,'人数',len(r),'斜率',round(k,2),'典型差值误差',round(float(np.sqrt(vd).mean()),3))
# 按规则放大误差：找一个倍数，使把握九成以上那一档的应有一致率等于实际一致率；倍数的区间来自按球员重抽
np.savez(f'{OUT}/close_cal_clo.npz',V=V)
def lamb(r,k,w=None):
    i,j=np.triu_indices(len(r),1); ji,jj=r.j.values[i],r.j.values[j]; da=r.a.values[i]-r.a.values[j]; db=(r.b.values[i]-r.b.values[j])*np.sign(da); da=abs(da); se2=r.se.values[i]**2+r.se.values[j]**2; vd=V[ji,ji]+V[jj,jj]-2*V[ji,jj]+2*FS**2; ww=np.ones(len(i)) if w is None else w[i]*w[j]; g=np.arange(1,3.01,.05); o=[]
    for l in g:
        s2=l*l*vd; m=da/np.sqrt(s2)>=1.2816
        o.append(((norm.cdf(k*da[m]/np.sqrt(k*k*s2[m]+se2[m]))-(db[m]>0))*ww[m]).sum()/max(ww[m].sum(),1))
    o=np.array(o); return float(g[np.argmax(o<=0)]) if (o<=0).any() else 3.
F_=pd.read_pickle(f'{OUT}/fit_full.pkl')
for lab,r in R.groupby('lab'):
    r=r.reset_index(drop=True); k=float((r.a*r.b/r.se**2).sum()/(r.a**2/r.se**2).sum()); l=lamb(r,k); bs=[lamb(r,k,np.bincount(rng.integers(0,len(r),len(r)),minlength=len(r)).astype(float)) for _ in range(60)]; O[f'倍数|{lab}']=[l,*map(float,np.percentile(bs,[2.5,50,97.5]))]; print('误差放大倍数',lab,round(l,2),'重抽 2.5/50/97.5%',np.round(np.percentile(bs,[2.5,50,97.5]),2).tolist())
    for n in('主版本','主成分','去高相关','七主题','五项'): x=F_[n][(0,1)]; O[f'把握|{lab}|{n}']=float(norm.cdf(x[3]/(l*x[4]))); print('   ',n,round(O[f'把握|{lab}|{n}'],3))
    print('    盲审',round(norm.cdf(.162/(l*.101)),3),'同龄',round(norm.cdf(.128/(l*.078)),3),'梅西对内马尔（同龄 93%）',round(norm.cdf(1.476/l),3))
json.dump(O,open(f'{OUT}/close_calib_clo.json','w'),ensure_ascii=False)
