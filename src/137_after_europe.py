"""用户问：沙特和美职联算进来会怎样。只做试算，不进报告的主数字。
每个进球在当地推高夺冠概率多少没有数据，借用两人在五大联赛时每个记功进球的平均得分（两人合并，不偏向谁），再乘折扣 w"""
import json,numpy as np,pandas as pd; rng=np.random.default_rng(137); OUT='data/audit'; x=pd.read_pickle(f'{OUT}/ledger2.pkl')['x']; r=pd.read_pickle(f'{OUT}/match_fix.pkl'); a=.25; WHO=('messi','ronaldo'); NM=dict(messi='梅西',ronaldo='C罗')
go=x.kind=='goal'; pen=x.pen.astype(bool); x['c']=np.where(~go,a,np.where(pen,1.,1-a*x.pa)); x['p']=x.g*x.c; LEFT=dict(messi='2023-06-04',ronaldo='2022-11-23')
print('账本里的赛事',x.groupby(['who','comp']).agg(分=('p','sum'),次=('p','size'),末=('date','max')).round(2).to_string())
for w in WHO: q=x[(x.who==w)&(x.date>=LEFT[w])]; print(NM[w],'离开五大联赛之后仍在账本里的',q.groupby(['comp',q.date.dt.year]).agg(分=('p','sum'),次=('p','size')).round(3).to_dict('index'),'合计',round(q.p.sum(),2),'/',round(x[x.who==w].p.sum(),2))
rate={k:float(x.p[x.comp==k].sum()/x.c[x.comp==k].sum()) for k in('联赛','欧冠')}; print('每个记功进球得分（两人合并）',{k:round(v,4) for k,v in rate.items()},{w:round(float(x.p[(x.comp=='联赛')&(x.who==w)].sum()/x.c[(x.comp=='联赛')&(x.who==w)].sum()),4) for w in WHO})
sh={w:x[(x.who==w)&go&~pen].pa.mean() for w in WHO}; LC=dict(messi=['MLS','MLS Cup'],ronaldo=['Saudi Pro League']); CC=dict(messi=['Champions Cup'],ronaldo=['AFC Champions League','AFC Champions League 2']); AD={}
for w in WHO:
    d=pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']); d['season']=np.where(d.date.dt.month>=7,d.date.dt.year,d.date.dt.year-1); d['c']=(d.goals-d.pens)*(1-a*sh[w])+d.pens+a*d.assists; l,k=d[d.comp.isin(LC[w])],d[d.comp.isin(CC[w])]; AD[w]=(l.groupby('season').c.sum()*rate['联赛']).add(k.groupby('season').c.sum()*rate['欧冠'],fill_value=0)
    for n,z in(('联赛和季后赛',l),('洲际俱乐部',k)): print(NM[w],n,len(z),'场',round(z.mins.sum()/90,1),'个90分钟 进球',z.goals.sum(),'点球',z.pens.sum(),'助攻',z.assists.sum(),'每90 非点球进球+助攻',round((z.goals-z.pens+z.assists).sum()/z.mins.sum()*90,2))
    b=d[d.comp.isin(['La Liga','Premier League','Serie A','Ligue 1'])]; print('   对照：五大联赛',len(b),'场 每90 非点球进球+助攻',round((b.goals-b.pens+b.assists).sum()/b.mins.sum()*90,2),'满折扣时多得',round(AD[w].sum(),2))
B={}
for w in WHO:
    s=np.sort(r[r.who==w].season.unique()); t=x[x.who==w].groupby('season').p.sum(); u=np.union1d(s,AD[w].index); B[w]=(u,t.reindex(u).fillna(0).values,AD[w].reindex(u).fillna(0).values)
O={}
for f in(0,.1,.25,.5,1.):
    m=[(lambda v,n:(v.sum(),v[rng.integers(0,n,(40000,n))].sum(1)))(B[w][1]+f*B[w][2],len(B[w][0])) for w in WHO]; O[f]=[float(m[0][0]),float(m[1][0]),float((m[0][1]>m[1][1]).mean())]; print('折扣',f,'梅西',round(m[0][0],2),'C罗',round(m[1][0],2),'梅西更高的把握',round(O[f][2],3))
json.dump(O,open(f'{OUT}/after_europe.json','w'))
