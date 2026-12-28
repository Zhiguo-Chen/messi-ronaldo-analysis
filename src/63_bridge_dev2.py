import sys; sys.path.insert(0,'src'); from bridge_lib import *
s=int(sys.argv[1]); tr=list(range(2014,s)); O=[]
for fs in 'ABCD':
    if fs=='D' and s<2018: continue
    F=Fit(tr,fs,True)
    for lr in(50,100,200,400,800,0):
        if fs=='A' and lr==0: continue
        for lb in((1000,5000,20000) if fs!='A' else (1000,)):
            for lt in(1,50,200,1000,1e7): o=F.solve(lr or None,lb,r=lr>0,lt=lt); d=F.delta(o,s); O.append((s,fs,lr,lb,lt,score({s:d}),turnover(s,d,F.delta(o,s-1))))
pd.to_pickle(O,f'data/br_dev2_{s}.pkl')
