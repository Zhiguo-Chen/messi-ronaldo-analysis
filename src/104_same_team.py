"""K2 梅西对内马尔：同队、同季、同一批对手的联赛直接对照（巴萨 2014–16，巴黎 2021–22），按场次重抽样"""
import numpy as np,pandas as pd; rng=np.random.default_rng(104); a=pd.read_pickle('data/c_ap.pkl'); a=a[a.player_id.isin([28003,68290])&a.season.isin([2014,2015,2016,2021,2022])]; a['ga']=a.npg+a.ast; a['x']=a.npxg+a.xa; a['f']=a.npg-a.npxg; K=['x','ga','npxg','xa','f']; NM=['npxG+xA','非点球进球+助攻','npxG','xA','进球−npxG']
print(a.groupby(['season','player_id']).agg(场=('game_id','size'),分钟=('minutes_played','sum'),俱乐部=('cid','first')).unstack().to_string())
def cmp(q,lab):
    o=[]
    for p in(28003,68290):
        z=q[q.player_id==p]; v=z[K].values; m=z.minutes_played.values; ss=z.season.values; pt=v.sum(0)/m.sum()*90; B=np.zeros((4000,len(K))); M=np.zeros(4000)
        for s in np.unique(ss): i=np.where(ss==s)[0]; j=i[rng.integers(0,len(i),(4000,len(i)))]; B+=v[j].sum(1); M+=m[j].sum(1)
        o.append((pt,B/M[:,None]*90))
    d=o[0][1]-o[1][1]; print(lab); [print('  ',n,'梅西',round(o[0][0][i],2),'内马尔',round(o[1][0][i],2),'差',round(o[0][0][i]-o[1][0][i],2),'95%区间',np.percentile(d[:,i],[2.5,97.5]).round(2).tolist(),'把握',round(float((d[:,i]>0).mean()),3)) for i,n in enumerate(NM)]
cmp(a,'五季合计'); cmp(a[a.season<=2016],'巴萨三季（梅西 27–29 岁，内马尔 22–24 岁）'); cmp(a[a.season>=2021],'巴黎两季（梅西 34–35 岁，内马尔 29–30 岁）')
g=a.pivot_table(index='game_id',columns='player_id',values=K+['minutes_played'],aggfunc='sum').dropna(); both=g[(g['minutes_played'][28003]>=45)&(g['minutes_played'][68290]>=45)]; print('同场都踢满45分钟',len(both)); 
for k,n in zip(K,NM): d=both[k][28003]-both[k][68290]; print('  同场',n,'每场差',round(d.mean(),3),'±',round(d.std()/np.sqrt(len(d)),3))
