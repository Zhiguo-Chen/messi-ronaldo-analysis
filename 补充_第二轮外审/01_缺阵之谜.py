"""主力缺阵时，真实比分为什么比临场赔率跌得多？换不同的“主力”定义来看。不含三位主角。
“事后”= 用整个赛季结束后才知道的首发率挑人；“事前”= 用开季前或缺阵前就知道的信息挑人。想法来自外部审查 v2，程序独立重写。
在项目根目录运行。误差按球队重抽 2000 次。"""
import json,os; H=os.path.dirname(os.path.abspath(__file__)); O={}
import numpy as np,pandas as pd,sys
src=open('src/144_closing_odds.py').read(); exec(src[:src.index('def eff(')])
rng=np.random.default_rng(1)
c=pd.read_pickle('data/club_matches.pkl'); c=c[(c.season>=2013)&c.game_id.notna()&c.cid.notna()].copy()
o=o.rename(columns={}); 
# o 以主队名为键：先取主队行得到 game_id -> clo
h=c[c.h==1].merge(o,left_on=['league','season','date','club'],right_on=['league','season','date','home'],how='inner')[['game_id','clo','pre']]
c=c.merge(h,on='game_id',how='inner').dropna(subset=['clo']); sg=np.where(c.h==1,1,-1); c['clo']*=sg; c['sur']=c.gd-c.clo
adj=c.y_ms-c.ms; c['yc']=c.clo+adj; c['game_id']=c.game_id.astype(int); c['cid']=c.cid.astype(int); c=c.sort_values(['cid','season','date'])
c['i']=c.groupby(['cid','season']).cumcount(); c['n']=c.groupby(['cid','season']).i.transform('size'); print('队次',len(c),'场均意外',round(c.sur.mean(),3))
foc={28003,8198,68290}
L=pd.read_pickle('data/lineups.pkl'); L=L[L.game_id.isin(set(c.game_id))&~L.player_id.isin(foc)].copy(); L['st']=(L.type=='starting_lineup').astype(int)
full=L.groupby(['game_id','club_id']).st.sum(); ok=set(full[full==11].index); 
F=L[L.player_id.isin(foc)]
L=L.merge(c[['game_id','cid','season','i']],left_on=['game_id','club_id'],right_on=['game_id','cid'])
P=L.groupby(['player_id','cid','season']).st.sum().rename('ns').reset_index(); P=P[P.ns>=3]
g=c[[(a,b) in ok for a,b in zip(c.game_id,c.cid)]]
D=P.merge(g[['cid','season','game_id','i','n','t','gd','clo','sur','y_gd','yc','date']],on=['cid','season'])
D=D.merge(L[['game_id','cid','player_id','st']],on=['game_id','cid','player_id'],how='left'); D['in_']=D.st.notna(); D['st']=D.st.fillna(0).astype(int); D=D.sort_values(['player_id','cid','season','i']).reset_index(drop=True)
G=D.groupby(['player_id','cid','season']); out=~D.in_; pv=G.in_.shift(1); nx=G.in_.shift(-1); D['ab']=out&((pv==False)|(nx==False)); D['share']=D.ns/D.n
D['p10']=G.st.transform(lambda s:s.shift(1).rolling(8,min_periods=8).sum())
prev=P.assign(season=P.season+1).rename(columns={'ns':'ps'}); N=c.groupby(['cid','season']).size().rename('pn').reset_index().assign(season=lambda x:x.season+1); D=D.merge(prev,on=['player_id','cid','season'],how='left').merge(N,on=['cid','season'],how='left'); D['pshare']=(D.ps/D.pn).fillna(0)
v=pd.read_csv('data/raw/tm/player_valuations.csv.gz',usecols=['player_id','date','market_value_in_eur']); v['date']=pd.to_datetime(v.date); v=v.sort_values('date')
u=[]
for s in sorted(D.season.unique()):
    k=v[(v.date<f'{s}-09-01')&(v.date>=f'{s-1}-07-01')].drop_duplicates('player_id',keep='last'); u.append(k.assign(season=s)[['player_id','season','market_value_in_eur']])
u=pd.concat(u); D=D.merge(u,on=['player_id','season'],how='left'); 
q=L.drop_duplicates(['player_id','cid','season'])[['player_id','cid','season']].merge(u,how='left').fillna(0); q['rk']=q.groupby(['cid','season']).market_value_in_eur.rank(ascending=False,method='first'); D=D.merge(q[['player_id','cid','season','rk']],how='left')

D=D.sort_values(['player_id','cid','season','i'])
rng=np.random.default_rng(3); D=D[D.i<D.n]
def run(q,nm):
    q=q[(q.st==1)|q.ab]; G=['player_id','cid','season']; g=q.groupby(G); k=(g.st.transform('sum')>=5)&(g.ab.transform('sum')>=3); q=q[k]; g=q.groupby(G)
    dm=lambda x:x-x.groupby([q.player_id,q.cid,q.season]).transform('mean')
    S=dm(q.st.astype(float)); t=dm(q.t.astype(float)); 
    a=pd.DataFrame(dict(c=q.cid.values)); Y={y:dm(q[y]).values for y in('y_gd','yc')}
    b=(S*t).sum()/(t*t).sum(); S=(S-b*t).values; a['d']=S*S; a['g']=S*Y['y_gd']; a['o']=S*Y['yc']; 
    ab=(q.st==0).values; a['sa']=np.where(ab,q.sur,0); a['na']=ab*1.; a['ss']=np.where(~ab,q.sur,0); a['nst']=(~ab)*1.
    m=a.groupby('c').sum().values; B=rng.integers(0,len(m),(2000,len(m))); T=m[B].sum(1); p=m.sum(0)
    f=lambda z:np.stack([z[...,1]/z[...,0],z[...,2]/z[...,0],(z[...,1]-z[...,2])/z[...,0],z[...,3]/z[...,4],z[...,5]/z[...,6]],-1)
    e=f(p); s=f(T).std(0); O[nm]=dict(人季=len(g),缺阵场=int(ab.sum()),比分=float(e[0]),赔率=float(e[1]),多跌=float(e[2]),误差=float(s[2])); print(f'{nm:<34} 人季{len(g):6d} 缺阵{int(ab.sum()):6d} | 比分跌 {e[0]:.3f} 赔率跌 {e[1]:.3f} 多跌 {e[2]:+.3f}±{s[2]:.3f} | 缺阵时意外 {e[3]:+.3f}±{s[3]:.3f} 首发时 {e[4]:+.3f}±{s[4]:.3f}')
ep=D.share>=.5; mv=D.rk<=11; pr=D.pshare>=.5
run(D[ep],'事后：当季首发≥50%'); run(D[D.share>=.7],'事后：当季首发≥70%')
run(D[mv],'事前：季前身价前11(他们的定义)'); run(D[pr],'事前：上季同队首发≥50%'); run(D[D.pshare>=.7],'事前：上季同队首发≥70%'); run(D[pr&mv],'事前：两者都满足')
run(D[mv&ep],'身价前11 且当季首发≥50%'); run(D[mv&~ep],'身价前11 但当季首发<50%'); run(D[pr&ep],'上季主力 且当季首发≥50%'); run(D[pr&~ep],'上季主力 但当季首发<50%')
# 逐场事前：缺阵段开始前8场至少首发6场；该段都算
D=D.sort_values(['player_id','cid','season','i']); G=D.groupby(['player_id','cid','season'])
new=D.ab&~(G.ab.shift(1)==True); q8=D.p10.where(~D.ab|new); q8=q8.groupby([D.player_id,D.cid,D.season]).ffill(); r=(q8>=6)
run(D[r],'逐场事前：此前8场首发≥6')
# 第一版报告 14.2 的真实口径：当季首发至少 10 场、2014–2024 累计至少 5000 分钟，只看他当季首次到末次进名单之间的比赛
Z=pd.read_pickle('data/br_Z.pkl'); mt=Z[Z.season.between(2014,2024)].groupby('tm').tmin.sum(); D['tot']=D.player_id.map(mt).fillna(0); past=Z.groupby(['tm','season']).tmin.sum().rename('m').reset_index(); past['cum']=past.sort_values('season').groupby('tm').m.cumsum(); past=past.assign(season=past.season+1).rename(columns={'tm':'player_id'})[['player_id','season','cum']]; D=D.merge(past,on=['player_id','season'],how='left').sort_values(['player_id','cid','season','i']).reset_index(drop=True); D['cum']=D.cum.fillna(0)
g_=[D.player_id,D.cid,D.season]; lo=D.i.where(D.in_).groupby(g_).transform('min'); hi=D.i.where(D.in_).groupby(g_).transform('max'); win=(D.i>=lo)&(D.i<=hi); yr=D.season.between(2014,2024)
run(D[yr&win&(D.ns>=10)&(D.tot>=5000)],'第一版口径'); run(D[yr&(D.ns>=10)&(D.tot>=5000)],'第一版口径，不截首末次'); run(D[yr&win&(D.ps>=10)],'改成：上季同队首发≥10（仍截首末次）'); run(D[yr&(D.ps>=10)],'改成：上季同队首发≥10，不截'); run(D[yr&win&(D.ns>=10)&(D.ps>=10)],'上季≥10 且当季≥10'); run(D[yr&win&(D.ns<10)&(D.ps>=10)],'上季≥10 但当季<10')
json.dump(O,open(f'{H}/结果/01_缺阵之谜.json','w'),ensure_ascii=False,indent=1)
