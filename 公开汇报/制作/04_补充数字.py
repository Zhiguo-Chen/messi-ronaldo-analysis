"""只读：问答和账本讲解用的小数字，并入 数据.json"""
import json,numpy as np,pandas as pd; P='公开汇报/制作/数据.json'; O=json.load(open(P)); L=pd.read_pickle('data/audit/ledger2.pkl'); x=L['x']; m=pd.read_pickle('data/audit/match_fix.pkl'); x['cr']=x.g*np.where(x.kind!='goal',.25,np.where(x.pen.astype(bool),1,1-.25*x.pa)); E={}
d=x[(x.who=='messi')&(x.date=='2022-12-18')]; E['2022决赛']=[len(d),float(d.cr.sum())]; w=x[(x.who=='messi')&(x.comp=='世界杯')]; E['世界杯']={str(k):round(float(v),3) for k,v in w.groupby(w.date.dt.year).cr.sum().items()}
c=x.groupby(['who','cg']).cr.sum().unstack().round(3); E['分赛事']=c.T.to_dict()
E['2014-03-23']=[[r.who,int(r.t),r.kind,bool(r.pen),float(r.d0),float(r.g),float(r.cr)] for r in x[x.date=='2014-03-23'].sort_values('t').itertuples()]
nl=pd.concat([pd.read_pickle(f'data/audit/nl_{i}.pkl') for i in range(3)]); E['2014-03-23分量']=[[r.club,float(r.nw),float(r.nd),float(r.nl)] for r in nl[nl.date.dt.strftime('%Y-%m-%d')=='2014-03-23'].itertuples()]
E['2009-05-06']=[[r.who,int(r.t),r.kind,float(r.g),float(r.cr)] for r in x[x.date=='2009-05-06'].itertuples()]
E['场次']={k:int(v) for k,v in m.groupby('who').size().items()}; E['每场90']={k:float(v.mins.sum()/90) for k,v in m.groupby('who')}
q=x[(x.kind=='goal')]; E['分量最小']={k:float((v.g<.001).mean()) for k,v in q.groupby('who')}
# 贴近夺冠概率 0 或 1 的比赛很多：联赛每场“胜和负”夺冠概率差的分布
lv=pd.read_pickle('data/lev_league.pkl').merge(nl,on=['league','club','season','date']); lv['who']=np.where(lv.club.isin(['Barcelona','Paris SG']),'巴萨和巴黎','C罗的球队'); lv['sw']=lv.nw-lv.nl; E['胜负差分布']={k:[float((v.sw<.01).mean()),float(v.sw.median()),float((v.sw>.2).mean()),int(len(v))] for k,v in lv.groupby('who')}
s=pd.read_pickle('data/audit/net_shots.pkl'); E['逐脚']=s.groupby(['who','role','pen'])[['g','gross','new']].sum().round(3).reset_index().values.tolist() if 'who' in s else s.groupby(['w','role','pen'])[['g','gross','new']].sum().round(3).reset_index().values.tolist(); E['逐脚合计']=s.groupby('w')[['gross','new']].sum().round(3).reset_index().values.tolist()
O['extra']=E; json.dump(O,open(P,'w'),ensure_ascii=False,default=float); [print(k,v) for k,v in E.items()]
e=O['cal']['早期']; print({k:[round(z,3) if isinstance(z,float) else z for z in v] if isinstance(v,list) else round(v,3) for k,v in e.items()}); print([g for g in O['grid'] if g[0]==.25 and g[1]==1]); print(O['crossby'],O['expected'])
