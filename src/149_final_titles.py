"""C4 29–35 岁临场赔率；C6 冠军数：替补用“同身价前锋（按位置修正）”，本人能力用模型或临场赔率。写页面数据"""
import json; t=open('src/142_value_replacement.py').read(); exec(t.split("def loss2(w,rep,sh):")[0]); CJ=json.load(open('data/audit/closing.json')); Q={}
src=open('src/144_closing_odds.py').read(); g0=dict(); exec(src.split("nm=dict(messi=")[0],g0); eff=g0['eff']; oo=g0['o']; YR_=dict(messi=(2016,2022),ronaldo=(2014,2020))
for lab in('整场没上','没有首发'):
    r={}
    for w in PIDW:
        d=pd.read_pickle(f'data/wowy_{w}.pkl').merge(oo,on=['league','season','date','home']).dropna(subset=['pre','clo']); d=d[d.season.between(*YR_[w])]; d=d[(d.s==1)|(d.mins==0)] if lab=='整场没上' else d; sg=np.where(d.h==1,1,-1); d['y_clo']=sg*d.clo+d.y_ms-d.ms; r[w]=(int((d.s==0).sum()),*eff(d,'y_clo'))
    a,b=r['messi'],r['ronaldo']; x,s=a[1]-b[1],np.hypot(a[2],b[2]); Q['同龄|'+lab]=[*a,*b,x,s,float(norm.cdf(x/s))]; print('29–35 岁 临场',lab,'梅西',np.round(a,3),'C罗',np.round(b,3),'差',round(x,3),'±',round(s,3),'把握',round(norm.cdf(x/s),3))
OC={w:(OD[w][0]+CJ[f'{w}|整场没上'][5],float(np.hypot(OD[w][1],CJ[f'{w}|整场没上'][6]))) for w in PIDW}; print('全生涯折算临场',{w:np.round(v,3).tolist() for w,v in OC.items()})
def lossg(w,rep,sh):
    o={g:np.zeros(N) for g in CG}
    for i in np.where(C_.who==w)[0]:
        k=int(np.argmin(abs(SS_[w].s.values-C_.ss[i]))); g=C_.cg[i]; x=D_[w][k]+sh-(rep(C_.ss[i]) if g in('联赛','欧冠') else (RD if rep(2015)!=0 else 0)); o[g]=o[g]+P[i,0]-f(i,x)
    return o
rp=lambda w:(lambda y:R['B'][w,min(max(y,2004 if w=='messi' else 2003),2022)]); V={}
for nm,rep,od in (('普通球员|模型',None,None),('同身价|模型',1,None),('同身价|早期赔率',1,OD),('同身价|临场赔率',1,OC)): V[nm]={w:lossg(w,rp(w) if rep else (lambda y:0),0. if od is None else rng.normal(*od[w],N)-(av[w]-RD)) for w in PIDW}
T2={}
for nm,v in V.items():
    for lab,gs in (('每座一样重',CG),('只算俱乐部',CG[:2]),('只算欧冠',CG[1:2]),('只算世界杯和洲际杯',CG[2:])): a,b=[sum(v[w][g] for g in gs) for w in('messi','ronaldo')]; T2[f'{nm}|{lab}']=[float(a.mean()),float(b.mean()),float((a>b).mean()),*map(float,np.percentile(a,[2.5,97.5])),*map(float,np.percentile(b,[2.5,97.5]))]; print(nm,lab,np.round(T2[f'{nm}|{lab}'],2).tolist())
json.dump(dict(Q=Q,titles=T2,OC=OC,rep={w:float(np.mean([x for (o,y),x in R['B'].items() if o==w])) for w in PIDW}),open('data/audit/final_titles.json','w'),ensure_ascii=False)
