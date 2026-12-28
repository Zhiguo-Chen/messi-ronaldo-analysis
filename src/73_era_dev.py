"""开发：预测 2014/15、2015/16。用法 73 季"""
import sys; sys.path.insert(0,'src'); from era_lib import *
s=int(sys.argv[1]); assert s in(2014,2015); tr=[t for t in SEAS if t!=s]; O={}
for fs in 'ABT':
    F=Fit(tr,fs)
    for lr in(50,100,200,400,800,0):
        if fs=='A' and not lr: continue
        for lb in((300,1000,3000,10000) if fs!='A' else (1000,)): o=F.solve(lr,lb); O[(fs,lr,lb)]=(score(F.delta(o,s),s),o['s2'])
pd.to_pickle(O,f'data/era_dev_{s}.pkl'); print(s,'训练比赛',F.n,'球员',len(F.kp),'排除的俱乐部赛季',len(fcs))
