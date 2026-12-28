"""角色拆分数据：每脚非点球射门归入 喂饼/捡漏/自造，并记传出机会的人。
喂饼=有传球人且最后动作不是过人；捡漏=最后动作是补射或争顶且无传球人；自造=其余（无传球人的运动战、直接任意球、过人后射门）"""
import pandas as pd,numpy as np,pyreadr,glob,sys; from concurrent.futures import ThreadPoolExecutor
def rd(f): d=pyreadr.read_r(f)[None]; d['h_a']=d.h_a.fillna(d.home_away); return d[['match_id','minute','xG','result','situation','player','player_assisted','lastAction','h_a','season','X','Y']]
d=pd.concat([rd(f) for f in glob.glob('data/raw/ust/*.rds')]); d=d[(d.situation!='Penalty')&(d.result!='OwnGoal')]; d['season']=d.season.astype(int); d['xG']=d.xG.astype(float); lk=pd.read_pickle('data/us_link.pkl'); d=d.merge(lk,on='match_id'); as_=d.player_assisted.notna()&(d.player_assisted.astype(str).str.len()>1)&(d.player_assisted.astype(str)!='nan')
d['ty']=np.select([as_&(d.lastAction!='TakeOn'),~as_&d.lastAction.isin(['Rebound','Aerial'])],['fed','loose'],'self'); d['as_']=as_; d['side']=np.where(d.h_a=='h',1,-1); d.to_pickle('data/role_shots.pkl'); print(len(d),d.groupby('ty').xG.agg(['size','sum','mean']).round(3)); print(d.groupby('season').ty.value_counts(normalize=True).unstack().round(3).to_string()); print(d[d.ty=='self'].lastAction.value_counts().head(8).to_dict())
