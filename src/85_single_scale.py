"""单一维度：全部比赛只看“对夺冠概率的贡献值”，不分对手、轮次。实际进球/助攻的全额账本，与主模型（有他没他）并列"""
import json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); rng=np.random.default_rng(85)
r=pd.read_pickle('data/ko_match.pkl'); e=pd.read_pickle('data/ko_ev.pkl'); e['net']=e.g*np.select([e.pen,e.kind=='goal'],[.22,.75],.08); e['go']=e.g*(e.kind=='goal'); s=e.groupby(['who','date'])[['g','go','net']].sum(); r=r.set_index(['who','date']).join(s).fillna({'g':0,'go':0,'net':0}).reset_index(); r['cg']=r.comp.map({'联赛':'联赛','欧冠':'欧冠','世界杯':'世界杯'}).fillna('洲际'); print('核对总和',np.allclose(r.g.sum(),r.real.sum()),len(r))
W={'每座一样重':dict(联赛=1,欧冠=1,世界杯=1,洲际=1),'欧冠2倍、世界杯3倍':dict(联赛=1,欧冠=2,世界杯=3,洲际=1),'欧冠3倍、世界杯5倍':dict(联赛=1,欧冠=3,世界杯=5,洲际=1.5),'只算俱乐部':dict(联赛=1,欧冠=1,世界杯=0,洲际=0),'不算世界杯':dict(联赛=1,欧冠=1,世界杯=0,洲际=1),'只算联赛':dict(联赛=1,欧冠=0,世界杯=0,洲际=0),'只算欧冠':dict(联赛=0,欧冠=1,世界杯=0,洲际=0),'世界杯和洲际杯':dict(联赛=0,欧冠=0,世界杯=1,洲际=1)}
def bt(c,w,per=False):
    o=[]
    for p in('messi','ronaldo'):
        q=r[r.who==p]; v=pd.DataFrame(dict(s=q.season,x=q[c]*q.cg.map(w),n=q.mins/90)).groupby('s').sum(); i=rng.integers(0,len(v),(60000,len(v))); x=v.x.values[i].sum(1); o.append((v.x.sum()/(v.n.sum() if per else 1),x/(v.n.values[i].sum(1) if per else 1)))
    return [round(float(o[0][0]),3),round(float(o[1][0]),3),round(float((o[0][1]>o[1][1]).mean()),3)]
O={}
for c,l in(('g','进球+助攻'),('go','只算进球'),('net','扣除替补')):
    for n,w in W.items(): O[f'{l}|{n}']=bt(c,w); print(l,n,O[f'{l}|{n}'],'每90分钟',bt(c,w,True) if n=='每座一样重' else '')
print(r.groupby(['who','cg'])[['g','go','net','A1']].sum().round(2).join(r.groupby(['who','cg']).size().rename('场')).to_string())
for p in('messi','ronaldo'):
    q=r[r.who==p].sort_values('g',ascending=False); print(p,'前10场占',round(q.g.head(10).sum()/q.g.sum(),2)); print(q.head(8)[['date','comp','stage','opp','gf','ga','goals','ast','g']].round(3).to_string(index=False))
# 赛前视角与赛后复盘：2013/14 巴萨末轮之前每场的赛前杠杆
L=pd.read_pickle('data/lev_league.pkl'); z=L[(L.club=='Barcelona')&L.season.isin([2012,2013])]; print(z.groupby('season').lev.agg(['mean','max','sum']).round(3)); json.dump(O,open('output/single_scale.json','w'),ensure_ascii=False)
