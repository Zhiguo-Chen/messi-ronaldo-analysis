"""贡献账本，每个进球只记一份功劳：助攻分走 a，进球者得 1−a；无人助攻的进球全归进球者；点球按 p 计"""
import sys,os,json,numpy as np,pandas as pd; OUT=os.environ.get('AUD','data/audit'); rng=np.random.default_rng(101); e=pd.read_pickle(''+OUT+'/ev_fix.pkl'); r=pd.read_pickle(''+OUT+'/match_fix.pkl'); G=[]
for w in('messi','ronaldo'):
    g=pd.read_csv(f'data/ga_{w}.csv',parse_dates=['date']); g['who']=w; G.append(g)
G=pd.concat(G); G['as_']=G.desc.astype(str).str.contains('Assisted by'); G['known']=G.opta.astype(bool); G=G[G.kind=='goal']; e=e.reset_index(drop=True); e['k']=e.groupby(['who','date','kind','t']).cumcount(); G['k']=G.groupby(['who','date','min']).cumcount(); x=e.merge(G[['who','date','min','k','as_','known']].rename(columns={'min':'t'}).assign(kind='goal'),on=['who','date','t','k','kind'],how='left'); go=x.kind=='goal'; print('进球条目',int(go.sum()),'对上',float(x.known[go].notna().mean()),'有细节',float((x.known[go]==True).mean()))
q=x[go&~x.pen.astype(bool)].copy(); q['yr']=q.date.dt.year; print(q.assign(ok=q.known==True).groupby(['who',pd.cut(q.yr,[2000,2006,2009,2012,2016,2024])]).agg(n=('ok','size'),细节=('ok','mean'),有助攻=('as_',lambda v:v[q.loc[v.index,'known']==True].mean())).round(2).to_string())
sh=q[q.known==True].groupby('who').as_.mean(); print('非点球进球里有人助攻的比例',sh.round(3).to_dict()); x['pa']=np.where(go&~x.pen.astype(bool),np.where(x.known==True,x.as_.fillna(False).astype(float),x.who.map(sh)),0.)
r['cg']=r.comp.map({'联赛':'联赛','欧冠':'欧冠','世界杯':'世界杯'}).fillna('洲际'); x['season']=np.where(x.date.dt.month>=7,x.date.dt.year,x.date.dt.year-1); x['cg']=x.comp.map({'联赛':'联赛','欧冠':'欧冠','世界杯':'世界杯'}).fillna('洲际'); W={'每座一样重':(1,1,1,1),'欧冠2、世界杯3':(1,2,3,1),'只算俱乐部':(1,1,0,0),'只算欧冠':(0,1,0,0),'只算联赛':(1,0,0,0),'国家队':(0,0,1,1)}; CG=['联赛','欧冠','世界杯','洲际']
SS={w:np.sort(r[r.who==w].season.unique()) for w in('messi','ronaldo')}; IDX={w:rng.integers(0,len(SS[w]),(20000,len(SS[w]))) for w in SS}
def cr(a,p): return x.g*np.where(~go,a,np.where(x.pen.astype(bool),p,1-a*x.pa))
def run(a,p,wt):
    c=cr(a,p)*x.cg.map(dict(zip(CG,wt))); t={w:c[x.who==w].groupby(x.season[x.who==w]).sum().reindex(SS[w]).fillna(0).values for w in SS}; m,n=[t[w][IDX[w]].sum(1) for w in SS]; return round(float(t['messi'].sum()),2),round(float(t['ronaldo'].sum()),2),round(float((m>n).mean()),3)
O={}
for p in(1,.22):
    for nm,wt in W.items():
        row=[run(a,p,wt) for a in(0,.25,.33,.5)]; O[f'{p}|{nm}']=row; print('点球按',p,nm,'助攻分走 0/.25/.33/.5 →',row)
for p in(1,.22):
    d=[(a,run(a,p,(1,1,1,1))) for a in np.arange(0,.51,.01)]; z=[a for a,v in d if v[0]>v[1]]; print('点球按',p,'两人打平时助攻份额约',round(min(z),2) if z else None)
print('旧口径（进球、助攻各记满分）',round(float(x.g[x.who=='messi'].sum()),2),round(float(x.g[x.who=='ronaldo'].sum()),2)); print(x.assign(w=x.g).groupby(['who','kind',x.pen.astype(bool)]).w.sum().round(2).to_dict()); per={w:r[r.who==w].mins.sum()/90 for w in SS}; print('每 90 分钟（a=.25,p=.22）',[round(run(.25,.22,(1,1,1,1))[i]/per[w]*100,3) for i,w in enumerate(SS)],{w:round(per[w]) for w in SS}); pd.to_pickle(dict(O=O,x=x),f'{OUT}/ledger2.pkl')
