"""W1：模型和赔率不一致时，真实比分站在哪边（不含三位主角）"""
import re; src=open('src/135_calibration.py').read().split("R=[]\nfor j,p in enumerate(cand):")[0]; exec(src)
o=[]
for j,p in enumerate(cand):
    d=rows(p,tr,VAL)
    if not len(d): continue
    for lab,kk in (('已知',['已知']),('全部未首发',['已知','替补席','其他'])):
        z=d[d.k.isin(['首发']+kk)]; g=[z.s,z.c]; S=(z.k=='首发')*1.; S=S-S.groupby(g).transform('mean'); ss=float((S**2).sum()); n0=int((z.k!='首发').sum())
        if n0<4 or ss<2: continue
        f=lambda c:float((S*(z[c]-z.groupby(['s','c'])[c].transform('mean')).fillna(0)).sum()/ss); o.append((p,lab,n0,ss,f('ms'),f('gd'),f('a')))
o=pd.DataFrame(o,columns=['p','lab','n0','ss','m','g','a']); o.to_pickle(f'{OUT}/ruler.pkl'); rng=np.random.default_rng(138); RS={}
for lab,r in o.groupby('lab'):
    w,m,g,a=[r[c].values for c in('ss','m','g','a')]; n=len(r); B=rng.integers(0,n,(4000,n)); lam=lambda i:(w[i]*(g[i]-a[i])*(m[i]-a[i])).sum(-1)/(w[i]*(m[i]-a[i])**2).sum(-1); mean=lambda v,i:(w[i]*v[i]).sum(-1)/w[i].sum(-1); al=np.arange(n)
    top=np.argsort(-a)[:max(20,n//20)]; hi=np.where((m-a)>np.quantile(m-a,.75))[0]
    q=lambda f:(round(float(f(al)),3),np.percentile(f(B),[2.5,97.5]).round(3).tolist()); print(lab,'球员',n,'缺阵场次',int(r.n0.sum()),'λ',q(lam),'平均跌幅 真实/赔率/模型',[round(float(mean(v,al)),3) for v in(g,m,a)],'真实−赔率',q(lambda i:mean(g-m,i)),'真实−模型',q(lambda i:mean(g-a,i)))
    BH=hi[rng.integers(0,len(hi),(4000,len(hi)))]; print('   赔率比模型高得最多的四分之一：真实/赔率/模型',[round(float(mean(v,hi)),3) for v in(g,m,a)],'真实−赔率 95%',np.percentile(mean(g-m,BH),[2.5,97.5]).round(3).tolist(),'真实−模型 95%',np.percentile(mean(g-a,BH),[2.5,97.5]).round(3).tolist()); RS[lab]=[n,int(r.n0.sum()),*map(float,(lam(al),*np.percentile(lam(B),[2.5,97.5])))]
json.dump(RS,open(f'{OUT}/ruler.json','w'),ensure_ascii=False)
