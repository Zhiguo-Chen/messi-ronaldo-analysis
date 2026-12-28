"""更正：FBref 32 项细分从 2017/18 才有。按各季实有字段重算：2014/15–2016/17 只用 5 项，2017/18 起用 37 项；并拆出各类数据在影响力里的份额"""
import sys,json; sys.path.insert(0,'src'); from importlib import import_module; import numpy as np; B=import_module('67_bridge_focal'); from bridge_lib import *; k=sys.argv[1]; rng=np.random.default_rng(86)
A=(list(range(2014,2017)),list(range(2017,2025)))
def show(n,M):
    d=np.array([1,-1,0.]); m=M['m']; s=np.sqrt(d@M['V']@d); cs=rng.normal(.5,.1,100000)/.5; g=m@d*cs+rng.normal(size=100000)*s; print(n,'造机会 梅西 %.3f C罗 %.3f 差 %.3f±%.3f 把握 %.3f'%(m[0],m[1],m@d,s,(g>0).mean()),'数据部分',M['z'][:2].round(3),'看不见',M['r'][:2].round(3))
if k=='a': show('2014–16 只用5项（只用本段数据）',B.run(fs='C',yrs=A[0])); show('2014–16 37项（旧做法的字段，本段内没有细分）',B.run(fs='D',yrs=A[0]))
elif k=='b': show('2017–24 37项',B.run(fs='D',yrs=A[1])); show('2017–24 只用5项',B.run(fs='C',yrs=A[1]))
elif k=='c': show('2014–24 全部只用5项',B.run(fs='C')); show('2014–24 37项（现行）',B.run(fs='D'))
else:
    YR=list(range(2014,2025)); F=Fit(YR,'D',False); o=F.solve(200,1000); n=names('D'); G={'射门和进球':['goals','npxg','sh','tbox'],'传球和助攻':['assists','xa','kp','prgp','pf3','ppa','pdist','scapass'],'盘带和带球':['drib','prgc','cf3','cpa','mis','dis','scadrib','fld','scafld'],'接球和触球':['ta3','touch','rec','prgr','off','scash'],'防守和对抗':['scadef','tklw','tkla3','int','blk','clr','err','fls','aerw','aerl']}; print('未归类',[c for c in SETS['D'] if not any(c in v for v in G.values())]); W=B.MIN[FOC].reindex(YR).fillna(0).values
    c={}
    for j,(p,w) in enumerate(((28003,'梅西'),(8198,'C罗'))): Z=np.array([B.feats_in(t,YR,'D')[fi][j] for t in YR]) if False else np.array([B.feats_in(t,YR,'D')[B.fi[j]] for t in YR]); c[w]=.5*((W[:,j]/W[:,j].sum())@Z)*o['beta']
    for g,v in {**G,'位置和年龄':n[len(SETS['D']):]}.items(): i=[n.index(x) for x in v]; print(g,{w:round(float(c[w][i].sum()),3) for w in c})
    print('合计',{w:round(float(c[w].sum()),3) for w in c}); i=n.index('kp'); print('关键传球单项',{w:round(float(c[w][i]),3) for w in c})
