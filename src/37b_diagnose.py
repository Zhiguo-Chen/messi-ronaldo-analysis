"""失败原因诊断（探索性，只用其他球员）：检验力、扩大人群、市场评价是否对应真实比分、正对照"""
import sys,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from joint_lib import *; from scipy.stats import norm
rng=np.random.default_rng(3); O={}
def wls(x,y,w): X=np.c_[np.ones(len(x)),x]; I=np.linalg.inv((X.T*w)@X); b=I@(X.T*w)@y; e=y-X@b; V=I@((X.T*(w*e)**2)@X)@I; return b[1],V[1,1]**.5
for sp in('week','r1','r2'):
    d=load(sp); k=~np.isin(d['ids'],FOCAL)&np.isin(d['pos'],['Attack','Midfield','Defender'])&(d['n1']>=60); Y,E=d['Y'][:,k],d['E'][:,k]; pos=d['pos'][k]; st=d['str'][k]
    print('==',sp,'人数',k.sum())
    for nm,s in (('攻击手',pos=='Attack'),('除门将外全部',pos!='x')):
        r={}
        for j,m in enumerate(MS):
            o=np.isfinite(Y[:,:,j]).all(0)&s; r[m]=round(float(np.corrcoef(Y[0,o,j],Y[1,o,j])[0,1]),2)
        print(nm,'两半自相关(信度)',r)
        for j,m in ((1,'ms'),(2,'rg'),(3,'rx')):
            q=[]
            for h in(0,1): o=np.isfinite(Y[h,:,j])&np.isfinite(Y[1-h,:,0])&(E[1-h,:,0]>5)&s; q.append((Y[h,o,j],Y[1-h,o,0],E[1-h,o,0]))
            x,y,w=map(np.concatenate,zip(*q)); b,se=wls(x,y,w); z=(x-x.mean())/x.std(); print(f'   {m}(这一半)→真实净胜球(另一半) 每1个标准差 {b*x.std():+.3f}±{se*x.std():.3f}',end=';')
        print()
    # 极端组：市场评价最高的人，真实比分有没有跟上
    q=[]
    for h in(0,1): o=np.isfinite(Y[h,:,1])&(E[1-h,:,0]>5)&(E[h,:,1]>5); q.append(np.c_[Y[h,o,1],Y[1-h,o,0],E[1-h,o,0],Y[1-h,o,1]])
    q=np.vstack(q); v=[]; 
    for lo,hi in((0,.5),(.5,.9),(.9,.98),(.98,1.01)): a,b=np.quantile(q[:,0],lo),np.quantile(q[:,0],min(hi,1)); t=q[(q[:,0]>=a)&(q[:,0]<=b)]; w=t[:,2]; v.append((f'{lo:.0%}-{min(hi,1):.0%}',len(t),round(t[:,0].mean(),3),round(np.average(t[:,3],weights=w),3),round(np.average(t[:,1],weights=w),3),round((2.75/w.sum())**.5,3)))
    print('市场评价分组(这一半选人, 另一半核对): 组/人次/选人时市场/另一半市场/另一半真实净胜球/se'); [print('   ',x) for x in v]
    O[sp]=v
# 检验力：若真实水平SD=0.07，V1 斜率的期望标准误；要让两人差 0.1 球可辨需要多少场
v=2.75; print('单个球员 gd 误差: 有效场次 e 对应 se',{e:round((v/e)**.5,2) for e in(20,50,100,150)}); print('要以95%把握(80%检验力)分辨两人每场0.08球的差, 每人需要有效场次',round(2*v*((1.96+.84)/.08)**2)); print('相当于每人缺阵场次(首发远多于缺阵时, 有效场次≈缺阵场次)')
json.dump(O,open('output/diagnose.json','w'),ensure_ascii=False)
