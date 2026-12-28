import json,numpy as np,pandas as pd
from scipy.stats import norm
L=lambda f:json.load(open(f'output/{f}.json')); rng=np.random.default_rng(1)
w=pd.read_csv('output/wowy_main.csv').set_index(['who','spell']); M,R=w.loc[('messi','ALL')],w.loc[('ronaldo','ALL')]; P=lambda d,s:float(norm.cdf(d/s))
pr,rb,va,tr,it=L('production'),L('robust'),L('var'),L('transfers'),L('intl'); rg,rx=L('rapm_goal'),L('rapm_xg')
D=[]; add=lambda k,n,unit,m,ms,r,rs,d,ds,p,note:D.append(dict(k=k,n=n,unit=unit,m=m,ms=ms,r=r,rs=rs,d=d,ds=ds,p=p,note=note))
add('wowy','首发时球队的真实比分','净胜球/场',M.y_gd,M.y_gd_se,R.y_gd,R.y_gd_se,M.y_gd-R.y_gd,np.hypot(M.y_gd_se,R.y_gd_se),P(M.y_gd-R.y_gd,np.hypot(M.y_gd_se,R.y_gd_se)),'')
add('mkt','首发时赔率隐含的净胜球','净胜球/场',M.y_ms,M.y_ms_se,R.y_ms,R.y_ms_se,M.y_ms-R.y_ms,np.hypot(M.y_ms_se,R.y_ms_se),P(M.y_ms-R.y_ms,np.hypot(M.y_ms_se,R.y_ms_se)),'')
add('rapm','逐时段正负值 RAPM','净胜球/90分钟',rg['messi'],rg['messi_sd'],rg['ronaldo'],rg['ronaldo_sd'],rg['diff'],rg['sd'],rg['p'],f"xG 版 P={rx['p']:.2f}")
d=tr['Messi']['mean']-tr['Ronaldo']['mean']; s=np.hypot(tr['Messi']['se'],tr['Ronaldo']['se']); d2=tr['Messi']['mean_ms']-tr['Ronaldo']['mean_ms']; s2=np.hypot(tr['Messi']['se_ms'],tr['Ronaldo']['se_ms'])
add('trans','转会前后的球队变化','净胜球/场',tr['Messi']['mean'],tr['Messi']['se'],tr['Ronaldo']['mean'],tr['Ronaldo']['se'],d,s,P(d,s),f'赔率版 P={P(d2,s2):.2f}')
e=pr['同联赛同期 西甲09/10-17/18']['npga']; sd=lambda c:(c[1]-c[0])/3.92
add('prod','同联赛同期个人产出','非点球进球+助攻/90分钟',e['M'],sd(e['Mci']),e['R'],sd(e['Rci']),e['d'],sd(e['ci']),e['p'],'')
v=va['积分']; add('var','替代价值 VAR','积分/90分钟',v['Messi']['VAR'],sd(v['Messi']['ci']),v['Ronaldo']['VAR'],sd(v['Ronaldo']['ci']),v['diff'],sd(v['ci']),v['p'],f"净胜球版 P={va['净胜球']['p']:.2f}")
k=rb['ko_全部年龄_npga']; c=pr['欧冠淘汰赛']['npga']; add('ucl','欧冠淘汰赛（控制对手）','非点球进球+助攻/90分钟',c['M'],sd(c['Mci']),c['R'],sd(c['Rci']),c['d'],sd(c['ci']),k['p'],f"不控制对手 P={c['p']:.2f}")
c=pr['大赛淘汰赛(世界杯/欧洲杯/美洲杯)']['npga']; add('tour','国家队大赛淘汰赛','非点球进球+助攻/90分钟',c['M'],sd(c['Mci']),c['R'],sd(c['Rci']),c['d'],sd(c['ci']),c['p'],'')
a,b=it['messi'],it['ronaldo']; d=a['eff']-b['eff'];s=np.hypot(a['se'],b['se']); add('intl','国家队有他 vs 没他','净胜球/场',a['eff'],a['se'],b['eff'],b['se'],d,s,P(d,s),'')
for x in D: print(f"{x['n']:20s} M {x['m']:+.3f}±{x['ms']:.3f} R {x['r']:+.3f}±{x['rs']:.3f} d {x['d']:+.3f} P={x['p']:.3f} {x['note']}")
p=np.array([x['p'] for x in D]); W=rng.dirichlet(np.ones(len(p)),100000); sc=W@p; print('等权平均',p.mean().round(3),'随机权重中梅西领先比例',(sc>.5).mean(),'5-95%',np.percentile(sc,[5,95]).round(3))
i=[x['k'] for x in D].index('ucl'); oth=np.delete(p,i).mean(); tip=(oth-.5)/(oth-p[i]); print('欧冠淘汰赛翻盘权重',round(tip,3))
W2=rng.dirichlet(np.full(len(p),.3),100000); print('极端权重(偏科)下比例',((W2@p)>.5).mean())
# 同一量纲（净胜球/场）方法的合并：DerSimonian-Laird
g=va['净胜球']; E=[('真实比分',D[0]['d'],D[0]['ds']),('赔率',D[1]['d'],D[1]['ds']),('RAPM',rg['diff'],rg['sd']),('转会',D[3]['d'],D[3]['ds']),('VAR净胜球',g['diff'],sd(g['ci']))]
def dl(E):
    y=np.array([x[1] for x in E]);v=np.array([x[2] for x in E])**2;w=1/v;m=(w*y).sum()/w.sum();Q=(w*(y-m)**2).sum();t=max(0,(Q-len(y)+1)/(w.sum()-(w**2).sum()/w.sum()));w=1/(v+t);m=(w*y).sum()/w.sum();return m,w.sum()**-.5,t**.5
m,s,t=dl(E); print('合并差值',round(m,3),'±',round(s,3),'tau',round(t,3),'P',norm.cdf(m/s).round(3)); 
for j in range(5): q=dl(E[:j]+E[j+1:]); print('  去掉',E[j][0],round(q[0],3),'±',round(q[1],3))
json.dump(dict(dims=D,avg=float(p.mean()),share=float((sc>.5).mean()),share_ext=float(((W2@p)>.5).mean()),tip=float(tip),pool=[m,s,float(norm.cdf(m/s))],pool_src=E),open('output/synthesis.json','w'),ensure_ascii=False,default=float)
