"""追加 B：联合估计后验 → 夺冠贡献；并整理联合估计页面数据"""
import json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
R=pd.concat([pd.read_pickle(f'data/multiverse_{s}.pkl') for s in('week','r1','r2')]); b=R[R['set']=='主设定重抽样']; M=R[(R['tail']!='—')&(R['set']!='主设定重抽样')]
rng=np.random.default_rng(40); D=np.concatenate([rng.normal(d,s,100) for d,s in zip(b.d,b.sd)]); LV=((b.m+b.r)/2).values; J=dict(d=float(D.mean()),dse=float(D.std()),p=float((D>0).mean()),lo=float(np.percentile(D,2.5)),hi=float(np.percentile(D,97.5)),mu=float(LV.mean()),muse=float(np.hypot(LV.std(),(b.sd/2).mean())),m=float(b.m.mean()),r=float(b.r.mean()))
v={s:json.load(open(f'output/valid_{s}.json')) for s in('week','r1','r2')}; J['V1']={s:x['V1']['全部'] for s,x in v.items()}; J['pos']=json.load(open('output/positive_control.json'))
J['grid']=[[a,b_,c,d_,e,f,round(g,4),round(h,4),round(i,4)] for a,b_,c,d_,e,f,g,h,i in M[['pop','mn','set','tail','target','split','d','sd','p']].itertuples(index=False)]; J['n']=len(M); J['share']={k:float(x) for k,x in zip(['罗','分不出','倾向梅','较强梅','强梅'],[(M.p<=.25).mean(),((M.p>.25)&(M.p<.75)).mean(),((M.p>=.75)&(M.p<.9)).mean(),((M.p>=.9)&(M.p<.95)).mean(),(M.p>=.95).mean()])}
print({k:x for k,x in J.items() if k!='grid'})
# 只看赔率：同一样本 2013/14 以后
w=pd.read_csv('output/wowy_all_players.csv').set_index('player_id'); a,c=w.loc[28003],w.loc[8198]; from scipy.stats import norm; J['ms13']=[float(a.y_ms),float(a.y_ms_se),float(c.y_ms),float(c.y_ms_se),float(norm.cdf((a.y_ms-c.y_ms)/np.hypot(a.y_ms_se,c.y_ms_se)))]; print('赔率 2013/14 以后',np.round(J['ms13'],3))
src=open('src/34_joint.py').read().split("SRC={")[0]; tl=open('src/34_joint.py').read().split("out={}\n")[1].split("for sn,(dm,dr)")[0]; exec(src); exec(tl); mu=rng.normal(J['mu'],J['muse'],N); df=rng.normal(J['d'],J['dse'],N); J['t']={}
for wn,ww in WT.items():
    for mode in('none','without'): m,q=tot(mu+df/2,mu-df/2,ww,mode); J['t'][f'{wn}|{mode}']=[float(m.mean()),float(q.mean()),float((m>q).mean()),*map(float,np.percentile(m-q,[2.5,97.5]))]
print(pd.DataFrame(J['t'],index=['梅','罗','P','lo','hi']).T.round(2)); json.dump(J,open('output/joint_est.json','w'),ensure_ascii=False)
