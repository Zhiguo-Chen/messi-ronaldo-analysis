"""W2–W4：三种测量合并成一个数，再换算成冠军"""
import io,contextlib,json; src=open('src/132_market_focal.py').read(); i=src.index("for lab in ('没有首发','整场没上','连续缺阵的第二场起'):"); buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src[:i])
ME={w:(float((av[w]-RD).mean()),float((av[w]-RD).std())) for w in av}; OD={w:O[f'{w}|整场没上|全生涯'] for w in av}; print('模型 均值/误差',{w:np.round(v,3).tolist() for w,v in ME.items()}); R={}
def comb(w,infl=1.7,tau=.045,use=('m','o','g')):
    z=dict(m=(ME[w][0],ME[w][1]*infl),o=(OD[w][1],np.hypot(OD[w][2],tau)),g=(OD[w][3],OD[w][4])); p={k:1/z[k][1]**2 for k in use}; t=sum(p.values()); return sum(p[k]*z[k][0] for k in use)/t,t**-.5,{k:round(p[k]/t,2) for k in use}
for lab,kw in (('合并（主）',{}),('不用真实比分',dict(use=('m','o'))),('赔率结构误差加倍',dict(tau=.09)),('只用模型',dict(use=('m',))),('只用赔率',dict(use=('o',))),('模型误差不放大',dict(infl=1.))):
    v={}
    for w in av: b,s,wt=comb(w,**kw); v[w]=tot(w,rng.normal(b,s,N)); q=v[w]; R[f'{lab}|{w}']=[b,s,float(q.mean()),*map(float,np.percentile(q,[10,90,2.5,97.5]))]; print(lab,w,'每场',round(b,3),'±',round(s,3),wt,'冠军',round(q.mean(),2),'80%',np.percentile(q,[10,90]).round(1).tolist(),'95%',np.percentile(q,[2.5,97.5]).round(1).tolist())
    d=v['messi']-v['ronaldo']; R[f'{lab}|差']=[float(d.mean()),*map(float,np.percentile(d,[2.5,97.5])),float((d>0).mean())]; print('   差',round(d.mean(),2),np.percentile(d,[2.5,97.5]).round(1).tolist(),'梅西更多',round((d>0).mean(),3))
json.dump(R,open('data/audit/title_combined.json','w'),ensure_ascii=False)
for w in av: print(w,'每场 .05 净胜球约等于多少座',round(float(tot(w,np.full(N,.25)).mean()-tot(w,np.full(N,.20)).mean()),2),'赛季和杯赛数',len(SS[w]))
