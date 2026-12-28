"""不赢就回家：淘汰赛逐场账本。实际进球/助攻在当时比分、时间、赛制下，把夺冠概率推高了多少（全额，不收缩）；以及拿掉他的进球助攻后这一轮的结局"""
import re,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
src=open('src/22_cwpa.py').read(); src=src[:src.index("# 他自己平时的产出占比")]; n='real+=g_/S'; assert src.count(n)==1; EVL=[]
src=src.replace(n,n+'; EVL.append((a,x.date,x.cp,z.stage,z.opp,t,p,k,d0,g_/S))'); exec(src)
e=pd.DataFrame(EVL,columns='who date comp stage opp t pen kind d0 g'.split()).groupby(['who','date','comp','stage','opp','t','pen','kind'],as_index=False).agg(g=('g','sum'),d0=('d0','mean')); e.to_pickle('data/ko_ev.pkl'); r.to_pickle('data/ko_match.pkl')
o=pd.read_pickle('data/cwpa.pkl'); m=o.merge(r[['who','date','real']],on=['who','date'],suffixes=('','_n')); print('与原结果一致：场次',len(r)==len(o),'最大差',round((m.real-m.real_n).abs().max(),3),'相关',round(m.real.corr(m.real_n),4)); print('事件',len(e),e.groupby(['who','kind']).size().to_dict())
