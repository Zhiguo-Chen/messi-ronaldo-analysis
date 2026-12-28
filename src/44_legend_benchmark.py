"""传奇基准题：IFFHS 世纪球员票数（1999-2000）对 国家队有他/没他、国家队场均进球、冠军难度。5 人 10 对"""
import json,itertools,numpy as np,pandas as pd
src=open('src/19_legends.py').read(); exec(src.split('IN=[')[0]); body=src.split("0.0")[0]; L=json.load(open('output/legends_nt.json')); C=caps('rsssf_gmueller-intlg.html'); f=src[src.index('    q=d[((d.home_team==T)'):src.index('    P=q.p.values')]; T,cd='Germany',C; exec('if 1:\n'+f); e=eff(q.p.values); print('穆勒 单人口径',np.round(e,2),'缺席',int((q.p==0).sum()))
V={'贝利':1705,'克鲁伊夫':1303,'贝肯鲍尔':1228,'马拉多纳':1214,'穆勒':265}; X={'国家队有他没他':{k:L[k]['eff'] for k in V if k!='穆勒'}|{'穆勒':e[0]},'国家队场均进球':{k:L[k]['g'] for k in V if k!='穆勒'}|{'穆勒':68/62}}
for n,x in X.items(): p=[(a,b,x[a]>x[b]) for a,b in itertools.combinations(V,2)]; print(n,{k:round(z,2) for k,z in x.items()},'对',sum(c for *_,c in p),'/',len(p),'错',[a+'>'+b for a,b,c in p if not c])
