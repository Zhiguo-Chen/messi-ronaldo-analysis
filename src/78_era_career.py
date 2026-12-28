"""分时段合并：甲段(2008–2011) 换成新尺子，其余沿用 69；三种“把握机会”算法都报"""
import json,sys; src=open('src/69_bridge_career.py').read(); i=src.index("for nm,fa in(('全生涯'"); j=src.index('# 夺冠贡献'); k=src.index("Tt={(w,g):tot"); _a,_b=src[:i],src[j:k]; exec(_a); BR=R; exec(_b)
F=json.load(open('output/era_focal.json')); tau=json.load(open('output/era_h5.json'))['tau']; rg=np.random.default_rng(78); W2=['messi','ronaldo']; V11=np.array(F['V']); Gn=rg.multivariate_normal(np.zeros(2),V11,N); cs1=rg.normal(1,.17,N); T1=F['seasons']; fi_=np.array(F['fin']); D0={w:D[w].copy() for w in W2}; O={}
def era(ff):
    for q,w in enumerate(W2):
        d=D0[w].copy(); sh=rg.normal(size=N)*tau; hf=(fi_[q,0]+rg.normal(size=N)*fi_[q,1])*ff
        for a,s in enumerate(T1): ix=int(np.where(S[w].s.values==s)[0][0]); d[ix]=F['per'][q][a]*cs1+Gn[:,q]+sh+hf
        D[w]=d
def avg(w,fa): m=fa(S[w]).values; mi=S[w].mins.values[m]; return (D[w][m]*mi[:,None]).sum(0)/mi.sum()
PER=[('2008/09–2011/12',lambda q:q.s.between(2008,2011)),('2012/13–2013/14',lambda q:q.s.between(2012,2013)),('2014/15–2017/18',lambda q:q.s.between(2014,2017)),('2018/19–2022/23',lambda q:q.s>=2018),('共同经历 2008/09–2022/23',lambda q:q.s>=2008),('全生涯',lambda q:q.s>0),('23–32岁',lambda q:q.age.between(23,33))]
CP=['联赛','欧冠','世界杯','洲际']
for nm,ff in(('旧接法',None),('全额',1.),('0.42',.42),('不加',0.)):
    if ff is None: D.update({w:D0[w] for w in W2})
    else: era(ff)
    o={}; print('=====',nm)
    for p,fa in PER: x,y=avg('messi',fa),avg('ronaldo',fa); d=x-y; o[p]=[float(x.mean()),float(y.mean()),float(d.mean()),float(d.std()),float((d>0).mean()),*map(float,np.percentile(d,[2.5,97.5]))]; print(f'{p:24s}',np.round(o[p][:5],3))
    Tt={(w,g):tot(w,g)[0] for w in W2 for g in CP}
    for t,wt in(('一样重',(1,1,1,1)),('金球奖权重',(1,2.5,3,2.5)),('只算俱乐部',(1,1,0,0)),('只算欧冠',(0,1,0,0))): a,b=[sum(z*Tt[w,g] for z,g in zip(wt,CP)) for w in W2]; o['夺冠 '+t]=[float(a.mean()),float(b.mean()),float((a>b).mean())]; print('  夺冠',t,np.round(o['夺冠 '+t],2))
    o['series']={w:[[int(s),float(ag),float(D[w][q].mean()),*map(float,np.percentile(D[w][q],[2.5,97.5]))] for q,(s,ag) in enumerate(zip(S[w].s,S[w].age))] for w in W2}; O[nm]=o
json.dump(O,open('output/era_career.json','w'),ensure_ascii=False)
