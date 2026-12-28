"""射门数据按姓名匹配失败的球员：c_ap 里产出全为 0，但出场数据有进球助攻。写出名单，joint_lib.load 会把他们的 px/ga 设为缺失"""
import pandas as pd
ap=pd.read_pickle('data/c_ap.pkl'); r=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','goals','assists']); m=ap.merge(r,on=['game_id','player_id']); t=m.groupby('player_id').agg(raw=('goals','sum'),ra=('assists','sum'),npg=('npg','sum'),ast=('ast','sum'),px=('npxg','sum'),xa=('xa','sum'),mins=('minutes_played','sum'))
z=t[(t.mins>=900)&(((t[['npg','ast','px','xa']].sum(axis=1)==0))|(((t.npg+t.ast)<.6*(t.raw+t.ra))&(t.raw+t.ra>=10)))]; z.index.to_series().to_csv('data/name_mismatch.csv',index=False); print('900 分钟以上球员',(t.mins>=900).sum(),'匹配失败',len(z),'含梅罗',bool({28003,8198}&set(z.index)))
