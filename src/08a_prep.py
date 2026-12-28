"""替代水平以上价值 VAR：如果换成同档次球队的替补攻击手，期望上差多少？ 五大联赛 2014/15 起（有射门级数据）"""
import pandas as pd,numpy as np,json,unicodedata,warnings; warnings.filterwarnings('ignore')
from scipy.stats import skellam
rng=np.random.default_rng(11); O={}
nz=lambda s:unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower().replace('-',' ').strip()
s=pd.read_pickle('data/shots.pkl'); s=s[s.result!='OwnGoal'].copy(); s['goal']=(s.result=='Goal').astype(int); s['pen']=s.situation=='Penalty'; s['side']=np.where(s.h_a=='h',1,-1); s['nm']=s.player.map(nz); s['na']=s.player_assisted.map(nz)
m=pd.read_pickle('data/matches.pkl').dropna(subset=['game_id','xh']).drop_duplicates('game_id').set_index('game_id')
# ---- 1. 期望积分函数：赛前赔率 lambda x 剩余进球占比 ----
ev=pd.read_pickle('data/events.pkl'); gl=ev[(ev.type=='Goals')&ev.game_id.isin(m.index)&ev.minute.between(1,90)]
cnt=np.bincount(gl.minute.astype(int),minlength=91)[:91].astype(float); rem=1-np.cumsum(cnt)/cnt.sum()   # 该分钟之后还剩多少比例的进球
def EP(d,lf,la,t):
    r=np.maximum(rem[np.clip(np.asarray(t,int),0,90)],1e-4); a,b=lf*r,la*r; return 3*(1-skellam.cdf(-d,a,b))+skellam.pmf(-d,a,b)
# 射门当时比分（用全部进球事件，含乌龙）
s=s[s.game_id.isin(m.index)]; G={k:(q.minute.values,np.where(q.club_id==m.hid.get(k),1,-1)) for k,q in gl.groupby('game_id')}
s=s.sort_values(['game_id','minute']); s['mi']=s.minute.astype(float).clip(0,90)
def lead(g,mi):
    q=G.get(g); return 0 if q is None else int(q[1][q[0]<mi].sum())
s['ld']=[lead(a,b) for a,b in zip(s.game_id,s.mi)]; s['d']=s.ld*s.side
lh,la=s.game_id.map(m.xh).values,s.game_id.map(m.xa).values; lf=np.where(s.side==1,lh,la); lo=np.where(s.side==1,la,lh)
s['dEP']=EP(s.d.values+1,lf,lo,s.mi.values)-EP(s.d.values,lf,lo,s.mi.values)
# 校准检验：60分钟时的期望积分 vs 实际积分
gx=m.join(pd.Series({k:int(v[1][v[0]<=60].sum()) for k,v in G.items()},name='d60')).fillna({'d60':0}); ep=EP(gx.d60.values,gx.xh.values,gx.xa.values,60); pt=np.select([gx.hg>gx.ag,gx.hg==gx.ag],[3,1],0); bn=pd.qcut(ep,8); print('EP 校准(60分钟):',pd.DataFrame(dict(e=ep,p=pt)).groupby(bn).mean().round(2).values.tolist())
# ---- 2. 出场分钟 + 球队强度 ----
ap=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','player_club_id','minutes_played','player_name']); ap=ap[ap.game_id.isin(s.game_id.unique())]; ap['nm']=ap.player_name.map(nz)
cm=pd.read_pickle('data/club_matches.pkl').dropna(subset=['game_id']); cm=cm[cm.game_id.isin(s.game_id.unique())]; cm['cid']=cm.cid.astype(int); cm['side']=np.where(cm.h==1,1,-1)
strg=cm.groupby(['cid','season']).y_ms.mean().rename('str').reset_index()
np_=s[~s.pen]; tx=np_.groupby(['game_id','side']).xG.sum().rename('txg').reset_index(); cm=cm.merge(tx,on=['game_id','side'],how='left').fillna({'txg':0})
# 姓名对不上的球员（如 Son Heung-Min / Heung-min Son）：在同场同队的未匹配者里按共同出场配对，再统一姓名
_side=cm.set_index(['game_id','cid']).side; ap['_s']=[_side.get((g,c),0) for g,c in zip(ap.game_id,ap.player_club_id)]
_u=pd.concat([s[['game_id','side','nm']],s[s.player_assisted.notna()][['game_id','side','na']].rename(columns={'na':'nm'})]).drop_duplicates(); _k=set(zip(ap.game_id,ap.nm)); _u=_u[[k not in _k for k in zip(_u.game_id,_u.nm)]]; _uk=set(zip(s.game_id,s.nm))|set(zip(s.game_id,s.na)); _a=ap[[k not in _uk for k in zip(ap.game_id,ap.nm)]]
_j=_u.merge(_a[['game_id','_s','nm']].rename(columns={'_s':'side','nm':'tm'}),on=['game_id','side']); _c=_j.groupby(['nm','tm']).size().rename('k').reset_index(); _c['n']=_c.nm.map(_u.groupby('nm').size()); _tk=lambda x:{t for t in x.replace('-',' ').split() if len(t)>=3}; _c['ov']=[len(_tk(a)&_tk(b)) for a,b in zip(_c.nm,_c.tm)]; _c['r']=_c.k/_c.n
_c=_c[((_c.ov>0)&(_c.r>=.5))|((_c.r>=.9)&(_c.n>=8))].sort_values(['ov','r','k'],ascending=False).drop_duplicates('nm').drop_duplicates('tm'); _mp=dict(zip(_c.nm,_c.tm)); print('补配姓名',len(_mp),list(_mp.items())[:6])
_fix=lambda col:[_mp[n] if n in _mp and (g,n) not in _k else n for g,n in zip(s.game_id,s[col])]
s['nm']=_fix('nm'); s['na']=_fix('na'); np_=s[~s.pen]; ap=ap.drop(columns='_s')
sh=np_.groupby(['game_id','nm']).agg(npxg=('xG','sum'),npg=('goal','sum')).reset_index(); xa=np_[np_.player_assisted.notna()].groupby(['game_id','na']).agg(xa=('xG','sum'),ast=('goal','sum')).reset_index().rename(columns={'na':'nm'})
print('射门->出场 姓名匹配率',sh.merge(ap[['game_id','nm']],on=['game_id','nm']).npxg.sum()/sh.npxg.sum())
pos=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','position','sub_position']); l=pd.read_pickle('data/lineups.pkl'); l=l[(l.type=='starting_lineup')&l.game_id.isin(s.game_id.unique())][['game_id','player_id']].assign(st=1).drop_duplicates()
ap=ap.merge(sh,on=['game_id','nm'],how='left').merge(xa,on=['game_id','nm'],how='left').merge(pos,on='player_id',how='left').merge(l,on=['game_id','player_id'],how='left').fillna({'npxg':0,'npg':0,'xa':0,'ast':0,'st':0})
ap=ap.merge(cm[['game_id','cid','season','side','os','h','txg','y_ms']],left_on=['game_id','player_club_id'],right_on=['game_id','cid']).merge(strg,on=['cid','season'])
ap['att']=(ap.position=='Attack')|(ap.sub_position=='Attacking Midfield')
# ---- 3. 替补水平：强队（隐含净胜球 >=0.9）里首发占比 10%-50% 的攻击手 ----
ng=cm.groupby(['cid','season']).size().rename('ng').reset_index(); ps=ap.groupby(['player_id','cid','season']).agg(st=('st','sum'),mins=('minutes_played','sum'),npxg=('npxg','sum'),npg=('npg','sum'),xa=('xa','sum'),ast=('ast','sum'),att=('att','first'),str=('str','first'),nm=('nm','first')).reset_index().merge(ng,on=['cid','season']); ps['sh']=ps.st/ps.ng
rp=ps[ps.att&(ps.str>=.9)&ps.sh.between(.1,.5)]; RX,RA=90*rp.npxg.sum()/rp.mins.sum(),90*rp.xa.sum()/rp.mins.sum(); RF=rp.npg.sum()/rp.npxg.sum(); print(f'替补攻击手: n={len(rp)} 球员赛季, npxG90={RX:.3f}, xA90={RA:.3f}, 终结系数 进球/xG={RF:.3f}, 队伍={sorted(set(rp.cid))[:30]}')
# ---- 4. 点球：非第一主罚手命中率 ----
pk=s[s.pen].copy(); pk['cid']=np.where(pk.side==1,pk.game_id.map(m.hid),pk.game_id.map(m.aid)); ct=pk.groupby(['cid','season','nm']).size().rename('k').reset_index(); ct['r']=ct.groupby(['cid','season']).k.rank(ascending=False,method='first'); pk=pk.merge(ct,on=['cid','season','nm']); sec=pk[pk.r>1]; PB=sec.goal.mean(); print(f'点球: 全体 {pk.goal.mean():.3f} (n={len(pk)}), 第二顺位主罚手 {PB:.3f} (n={len(sec)}, se={np.sqrt(PB*(1-PB)/len(sec)):.3f})')
PWR=len(pk)/(2*pk.game_id.nunique() if False else 2*s.game_id.nunique()); print('每队每场点球',round(PWR,3))
s.to_pickle('data/c_s.pkl'); ap.to_pickle('data/c_ap.pkl'); cm.to_pickle('data/c_cm.pkl'); m.to_pickle('data/c_m.pkl'); json.dump(dict(RX=RX,RA=RA,RF=RF,rem=list(rem)),open('data/c_par.json','w'))
