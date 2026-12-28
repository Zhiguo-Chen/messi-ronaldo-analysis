"""三把尺子按误差倒数加权，合并成一个分布，取最高峰"""
import json; t=open('src/149_final_titles.py').read(); buf0=__import__('io').StringIO(); import contextlib
with contextlib.redirect_stdout(buf0): exec(t.split("V={}\n")[0] if "V={}\n" in t else t.split("for nm,rep,od in (")[0].rsplit('\n',1)[0])
from scipy.stats import gaussian_kde,norm; X4=json.load(open('data/audit/ext_m4.json')); rng=np.random.default_rng(151); G=np.arange(-4,16.01,.05); OUTR={}; CUR={}
rp=lambda w:(lambda y:R['B'][w,min(max(y,2004 if w=='messi' else 2003),2022)]); MS={w:dict(模型=[float((av[w]-RD).mean()),float((av[w]-RD).std())],赔率=list(OC[w]),比分=X4[f'{w}|整场没上|全生涯'][3:5]) for w in PIDW}
def pool(w,use=('模型','赔率','比分'),infl=1.7,tau=.045,eq=False,dl=True):
    y=np.array([MS[w][k][0] for k in use]); s=np.array([MS[w]['模型'][1]*infl if k=='模型' else np.hypot(MS[w][k][1],tau) if k=='赔率' else MS[w][k][1] for k in use]); W=1/s**2; m=(W*y).sum()/W.sum(); Qs=float((W*(y-m)**2).sum()); T2=0.
    if len(use)>1 and dl: T2=max(0.,(Qs-(len(use)-1))/(W.sum()-(W**2).sum()/W.sum()))
    W=np.ones(len(use)) if eq else 1/(s**2+T2); W=W/W.sum(); return float((W*y).sum()),float(np.sqrt((W**2*(s**2+T2)).sum())),dict(zip(use,W.round(2).tolist())),Qs,T2**.5,s
def titles(w,b,s): v=lossg(w,rp(w),rng.normal(b,s,N)-(av[w]-RD)); return sum(v[g] for g in CG)
def summ(q): k=gaussian_kde(q)(G); return float(G[k.argmax()]),k,[float(x) for x in np.percentile(q,[16,84,2.5,97.5])]
for lab,kw in (('三把合并（主）',{}),('去掉模型',dict(use=('赔率','比分'))),('去掉赔率',dict(use=('模型','比分'))),('去掉比分',dict(use=('模型','赔率'))),('三把等权',dict(eq=True)),('赔率误差加倍',dict(tau=.09)),('模型误差不放大',dict(infl=1.))):
    q={}
    for w in PIDW: b,s,W,Qs,T_,ss=pool(w,**kw); q[w]=titles(w,b,s); pk,k,ci=summ(q[w]); OUTR[f'{lab}|{w}']=[b,s,pk,float(q[w].mean()),*ci,W,Qs,T_]; CUR[f'{lab}|{w}']=k.tolist(); print(lab,w,'每场',round(b,3),'±',round(s,3),W,'Q',round(Qs,2),'尺子间离散',round(T_,3),'最高峰',round(pk,2),'68%',np.round(ci[:2],1).tolist(),'95%',np.round(ci[2:],1).tolist())
    d=q['messi']-q['ronaldo']; OUTR[f'{lab}|差']=[float(d.mean()),*map(float,np.percentile(d,[2.5,97.5])),float((d>0).mean())]; print('    差',np.round(OUTR[f'{lab}|差'],2).tolist())
for w in PIDW:
    for k in('模型','赔率','比分'): b=MS[w][k][0]; s=pool(w,use=(k,))[1]; q=titles(w,b,s); pk,kk,ci=summ(q); CUR[f'{k}|{w}']=kk.tolist(); OUTR[f'{k}|{w}']=[b,s,pk,float(q.mean()),*ci]; print('单独',w,k,'每场',round(b,3),'±',round(s,3),'最高峰',round(pk,2),'68%',np.round(ci[:2],1).tolist(),'95%',np.round(ci[2:],1).tolist())
json.dump(dict(R=OUTR,G=G.tolist(),C=CUR),open('data/audit/pooled.json','w'),ensure_ascii=False)
