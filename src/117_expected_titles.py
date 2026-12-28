"""宏观核对：开赛前的夺冠概率（赔率和实力推出，含他在场）合计，和实际拿到的冠军数对照；泊松二项分布给出偏差有多少是运气"""
import os,json,numpy as np,pandas as pd; OUT=os.environ.get('AUD','data/audit'); C=pd.concat([pd.read_pickle(f'{OUT}/camp_{w}.pkl') for w in('messi','ronaldo')]+[pd.read_pickle(f'{OUT}/lgr_{i}.pkl') for i in range(3)],ignore_index=True); C=C[C.who!='neymar'].copy(); C['cg']=C.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'})
LG={('messi',y) for y in(2004,2005,2008,2009,2010,2012,2014,2015,2017,2018,2021,2022)}|{('ronaldo',y) for y in(2006,2007,2008,2011,2016,2018,2019)}; CL={('messi',y) for y in(2005,2008,2010,2014)}|{('ronaldo',y) for y in(2007,2013,2015,2016,2017)}; NT={('messi','世界杯',2022),('messi','美洲杯',2021),('messi','美洲杯',2024),('ronaldo','欧洲杯',2016)}
C['won']=[((w,y) in LG) if c=='联赛' else ((w,y) in CL) if c=='欧冠' else ((w,c,y) in NT) for w,c,y in zip(C.who,C.comp,C.yr)]; print(C[C.cg!='联赛'][['who','camp','comp','yr','n','p0','won']].round(3).to_string(index=False)); O={}
def pb(p):
    d=np.array([1.]); 
    for x in p: d=np.convolve(d,[1-x,x])
    return d
for w in('messi','ronaldo'):
    for g,m in (('全部',C.who==w),*((k,(C.who==w)&(C.cg==k)) for k in('联赛','欧冠','世界杯','洲际'))):
        q=C[m]; d=pb(q.p0.values); k=int(q.won.sum()); O[f'{w}|{g}']=[len(q),float(q.p0.sum()),k,float(np.sqrt((q.p0*(1-q.p0)).sum())),float(d[k:].sum())]; print(w,g,'参赛',len(q),'赛前概率合计',round(q.p0.sum(),2),'实际',k,'标准差',round(O[f'{w}|{g}'][3],2),'拿到这么多或更多的概率',round(d[k:].sum(),3))
q=C; d=pb(q.p0.values); k=int(q.won.sum()); print('合计 期望',round(q.p0.sum(),2),'实际',k,'P≥',round(d[k:].sum(),3)); b=pd.cut(C.p0,[0,.1,.25,.45,.65,1]); print(C.groupby(b).agg(n=('p0','size'),期望=('p0','sum'),实际=('won','sum')).round(2)); json.dump(O,open(f'{OUT}/expected.json','w'),ensure_ascii=False)
