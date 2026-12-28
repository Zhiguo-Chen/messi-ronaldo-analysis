"""开发：预测 2016/17–2019/20，选模型。用法 62_bridge_dev.py 季"""
import sys; sys.path.insert(0,'src'); from bridge_lib import *
s=int(sys.argv[1]); tr=list(range(2014,s)); O=[]
for within in(False,True):
    for fs in 'ABCD':
        if fs=='D' and s<2018: continue
        F=Fit(tr,fs,within)
        for lb in((100,1000,5000) if fs!='A' else (100,)):
            o=F.solve(None,lb,r=False); O.append((s,fs,'无r',within,0,lb,score({s:F.delta(o,s)})))
        for lr in(300,1000,3000):
            for lb in((100,1000,5000) if fs!='A' else (100,)): o=F.solve(lr,lb); O.append((s,fs,'有r',within,lr,lb,score({s:F.delta(o,s)})))
pd.to_pickle(O,f'data/br_dev_{s}.pkl'); print(s,'完成',len(O),'训练片段',F.n,'球员',len(F.kp))
