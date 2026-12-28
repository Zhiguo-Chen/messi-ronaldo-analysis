import pandas as pd,numpy as np,json
r=pd.read_pickle('data/role_shots.pkl'); O=json.load(open('公开汇报/制作/数据.json')); print({k:v for k,v in O['fin'].items()})
print('含点球?',(r.situation=='Penalty').sum()); r['goal']=(r.result=='Goal')*1; r=r[r.result!='OwnGoal'].copy()
c=r.groupby('season').goal.sum()/r.groupby('season').xG.sum(); print('季校平',c.round(3).to_dict()); r['x']=r.xG*r.season.map(c)
r['d']=np.hypot((1-r.X)*105,(r.Y-.5)*68); r['on']=r.result.isin(['Goal','SavedShot'])*1; r['fk']=r.situation=='DirectFreekick'; r['box']=(r.X>1-16.5/105)&(abs(r.Y-.5)*68<20.16)
N={'梅西':'Lionel Messi','C罗':'Cristiano Ronaldo'}; mins={k:O['fin'][k]['分钟'] for k in N}
def row(q,m): o=q[~q.fk]; l=o[~o.box]; return dict(射门90=len(q)/m*90,xG90=q.x.sum()/m*90,每脚xG=q.x.mean(),射正率=q.on.mean(),进球=q.goal.sum(),xG=q.x.sum(),任意球=q.fk.sum(),任意球进=q.goal[q.fk].sum(),任意球xG=q.x[q.fk].sum(),运动战90=len(o)/m*90,运动战每脚xG=o.x.mean(),禁区外占比=(~o.box).mean(),禁区外90=len(l)/m*90,禁区外每脚xG=l.x.mean(),禁区外进=l.goal.sum(),禁区外xG=l.x.sum(),超25米占比=(o.d>25).mean(),超25米90=(o.d>25).sum()/m*90,超30米90=(o.d>30).sum()/m*90,超25米进=o.goal[o.d>25].sum(),超25米xG=o.x[o.d>25].sum(),禁区内进=o.goal[o.box].sum(),禁区内xG=o.x[o.box].sum())
print(pd.DataFrame({k:row(r[r.player==n],mins[k]) for k,n in N.items()}).round(3).to_string())
# 同行：非点球射门≥300 的球员
g=r[~r.fk].groupby('player').agg(n=('goal','size'),x=('x','mean'),out=('box',lambda b:1-b.mean()),far=('d',lambda v:(v>25).mean()),h=('X','mean')); g=g[g.n>=300]; print('同行',len(g),g[['x','out','far']].median().round(3).to_dict()); [print(k,(g[c].rank(pct=True)[n]).round(2),c) for k,n in N.items() for c in('x','out','far')]
s=r[r.player.isin(N.values())&~r.fk]; print(s.groupby(['player','season']).agg(n=('goal','size'),x=('x','mean'),out=('box',lambda b:1-b.mean()),far=('d',lambda v:(v>25).mean())).round(3).unstack(0).to_string())
# 单场情景
rng=np.random.default_rng(1)
for k,n in N.items():
    q=r[r.player==n]; G=q.groupby('match_id'); t=pd.DataFrame(dict(n=G.size(),x=G.x.sum(),g=G.goal.sum())); m=q.match_id.map({a:i for i,a in enumerate(t.index)}).values; S=np.zeros((4000,len(t)),int)
    B=rng.random((4000,len(q)))<np.clip(q.x.values,0,1); 
    for i in range(len(t)): S[:,i]=B[:,m==i].sum(1)
    xx=t.x.values
    for lab,f in (('机会少(xG<1)却进≥2',lambda g:(xx<1)&(g>=2)),('机会多(xG≥1)只进0-1',lambda g:(xx>=1)&(g<=1)),('xG≥1的场次',lambda g:(xx>=1)&(g>=0)),('射门≥8且进≤1',lambda g:(t.n.values>=8)&(g<=1)),('射门≥8',lambda g:(t.n.values>=8)&(g>=0))):
        a=f(t.g.values).sum(); e=np.array([f(z).sum() for z in S]); print(k,len(t),'场',lab,a,'普通射手应有',e.mean().round(1),np.percentile(e,[2.5,97.5]))
