"""开发阶段收尾：λ_b 细调、换算系数 c、把握能力的收缩量 k、模型内残余个人差异的似然估计。只用 ≤2019/20"""
import sys; sys.path.insert(0,'src'); from bridge_lib import *
def fin(seasons,k):
    """把握能力：(进球+k)/(xG+k)−1，xG 先按季校平"""
    q=Z0[Z0.season.isin(seasons)&Z0.npxg.notna()].copy(); q['x']=q.npxg*q.season.map(FAC); a=q.groupby('tm')[['npg','x']].sum(); return (a.npg+k)/(a.x+k)-1,a
FAC=Z0[Z0.npxg.notna()].groupby('season').apply(lambda q:q.npg.sum()/q.npxg.sum(),include_groups=False)
if __name__=='__main__':
    P={}
    for s in(2018,2019):
        F=Fit(list(range(2014,s)),'D',False)
        for lb in(300,1000,2000,5000):
            for lr in(150,200,300): o=F.solve(lr,lb); d=F.delta(o,s); P.setdefault((lr,lb),[]).append((score({s:d}),turnover(s,d,F.delta(o,s-1)),o['s2']))
    for k,v in P.items(): x=np.concatenate([a[0][0] for a in v]); y=np.concatenate([a[0][1] for a in v]); print('λr,λb',k,'同队换人 斜率/相关',np.round(stat(x,y),4),'换血',np.round(tstat([a[1] for a in v])[:2],3),'σ²',round(v[-1][2],3))
    # 残余个人差异 τ：边际似然（同队内口径，z 已扣）
    F=Fit(list(range(2014,2020)),'D',True)
    for lr in(100,200,300,500,800,1500):
        o=F.solve(lr,1000); ld=2*np.log(np.diag(F.c[0])).sum()-len(F.kp)*np.log(lr)+2*np.log(np.diag(o['cf'][0])).sum(); print('  同队内 λr',lr,'-2logL',round(F.n*np.log(o['s2'])+ld,1),'σ²',round(o['s2'],3),'τ',round((o['s2']/lr)**.5,4))
    for k in(10,20,40,80,160,320):
        xs=[];ys=[]
        for s in range(2016,2020):
            f,_=fin(range(2014,s),k); q=Z0[(Z0.season==s)&Z0.npxg.notna()&~Z0.tm.isin(FOC)]; q=q[q.tm.isin(f.index)]; x=q.npxg*FAC[s]; xs.append((f.reindex(q.tm).values*x.values)/np.sqrt(np.maximum(x,.3))); ys.append((q.npg.values-x.values)/np.sqrt(np.maximum(x,.3)))
        x,y=map(np.concatenate,(xs,ys)); b=x@y/(x@x); print('把握能力 k',k,'斜率',round(b,3),'±',round(np.sqrt(((y-b*x)**2).mean()/(x@x)),3),'t',round(b/np.sqrt(((y-b*x)**2).mean()/(x@x)),2))
