"""敏感性：模型、参数、时段、年龄对齐。用法 68 k（分 4 份并行）"""
import sys; sys.path.insert(0,'src'); from importlib import import_module; m=import_module('67_bridge_focal'); from scipy.stats import norm
import numpy as np,pandas as pd,itertools
YR=m.YR; J=[('主设定','D',200,1000,False,.5,YR)]
J+=[(f'λr={a}','D',a,1000,False,.5,YR) for a in(100,400,800)]+[(f'λb={a}','D',200,a,False,.5,YR) for a in(300,5000,20000)]+[(f'系数c={a}','D',200,1000,False,a,YR) for a in(.35,.65)]
J+=[('只用正负值','A',400,1000,False,.7,YR),('进球助攻','B',400,20000,False,.5,YR),('进球助攻+xG','C',200,20000,False,.53,YR)]+[('同队内估法','D',1000,5000,True,.66,YR),('同队内+xG','C',1000,5000,True,.71,YR),('同队内 进球助攻','B',1000,5000,True,.75,YR),('同队内 只用正负值','A',400,1000,True,.7,YR)]+[('2014–2017 同在西甲','D',200,1000,False,.5,list(range(2014,2018))),('2017–2022','D',200,1000,False,.5,list(range(2017,2023)))]
k=int(sys.argv[1]); R=[]
for nm,fs,lr,lb,wi,c,yr in J[k::4]:
    o=m.run(fs,lr,lb,wi,c,yr); d=lambda a,b:(o['m'][a]-o['m'][b],np.sqrt(o['V'][a,a]+o['V'][b,b]-2*o['V'][a,b])); FN,FS=m.FN,m.FS; q=[nm,*o['m']]
    for a,b in((0,1),(0,2)): x,s=d(a,b); f=FN[a]-FN[b]; t=np.hypot(s,np.hypot(FS[a],FS[b])); q+=[x,s,norm.cdf(x/s),x+f,norm.cdf((x+f)/t)]
    R.append(q)
pd.to_pickle(R,f'data/br_sens_{k}.pkl')
