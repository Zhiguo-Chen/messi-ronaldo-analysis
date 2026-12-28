"""范戴克检验（先写规则，后看结果；示例性质，不改模型）
窗口：2018/19–2021/22（细分字段齐全）。出场门槛：窗口内 ≥5400 分钟。身价：窗口内最高估值。
对手前锋：position=Attack、身价 ≤ 范戴克的 1/3，全部入选，不点名；点名展示用其中出场最多的 8 人。
同类：窗口内身价最高的 10 名中卫（含范戴克）。
判读：尺子若能认出顶级中卫，这 10 人对各自“身价 ≤1/3 的前锋”的平均胜率应 ≥80%；50% 上下等于瞎猜；低于 50% 等于看反。
四种口径：完整模型、只用正负值（谁在场）、只用进球助攻、完整模型去掉“看不见的部分”。
天然实验：范戴克 2020/21 长期伤缺，看利物浦有他没他的每 90 分钟预期进球差与真实净胜球。"""
import sys,json; sys.path.insert(0,'src'); from importlib import import_module; import numpy as np,pandas as pd; B=import_module('67_bridge_focal'); from bridge_lib import *; k=sys.argv[1]; WN=[2018,2019,2020,2021]; YR=B.YR
P=pd.read_csv('data/raw/tm/players.csv.gz').drop_duplicates('player_id').set_index('player_id'); VD=139208
mv=pd.read_csv('data/raw/tm/player_valuations.csv.gz',parse_dates=['date']); mv=mv[mv.date.between('2018-07-01','2022-06-30')].groupby('player_id').market_value_in_eur.max(); T=Z0[Z0.season.isin(WN)].pivot_table(index='tm',columns='season',values='tmin',aggfunc='sum').reindex(PID).fillna(0); mn=T.sum(1).values; val=mv.reindex(PID).values; pos=P.position.reindex(PID).values; sub=P.sub_position.reindex(PID).values; nm=P.name.reindex(PID).values; v=IX[VD]
if k in('D','A','B'):
    F=Fit(YR,k,False); lr,lb=(200,1000); o=F.solve(lr,lb); a=np.zeros((len(PID),2))
    for t in WN: z=B.feats_in(t,YR,k)@o['beta']; a[:,0]+=.5*z*T[t].values; a[:,1]+=.5*o['r']*T[t].values
    a/=np.maximum(mn,1)[:,None]; fin=(B.f.reindex(PID)*Z0[Z0.npxg.notna()].groupby('tm').apply(lambda q:(q.npxg*q.season.map(B.T.FAC)).sum()/q.umin.sum()*90,include_groups=False).reindex(PID)).fillna(0).values if k=='D' else np.zeros(len(PID))
    el=(mn>=5400)&np.isfinite(val)&(GV!='GK'); fw=el&(pos=='Attack')&(val<=val[v]/3); cb=np.where(el&(sub=='Centre-Back'))[0]; top=cb[np.argsort(-val[cb])][:10]; S={'含看不见':a.sum(1)+fin}; 
    if k=='D': S['只看数据部分']=a[:,0]+fin
    print('==',k,'范戴克 身价',val[v]/1e6,'分钟',mn[v],'低价前锋',fw.sum(),'全部中卫',len(cb))
    for n,s in S.items():
        w=[]; print(n,'范戴克 %.3f（数据 %.3f 看不见 %.3f 把握机会 %.3f）'%(s[v],a[v,0],a[v,1],fin[v]),'全部外场百分位',round((s[el]<s[v]).mean()*100,1),'中卫中名次',int((s[cb]>s[v]).sum()+1),'/',len(cb),'高于低价前锋的比例',round((s[fw]<s[v]).mean(),3))
        for j in top: f=el&(pos=='Attack')&(val<=val[j]/3); w.append((nm[j],round(val[j]/1e6),round(float(s[j]),3),round(float((s[f]<s[j]).mean()),2),int((s[cb]>s[j]).sum()+1)))
        print('  前10中卫 对低价前锋平均胜率',round(np.mean([x[3] for x in w]),3)); print('  ',w) if n=='含看不见' else None
        hi=el&(pos=='Attack')&(val>=val[v]*.8); print('  对照：身价相当的前锋',hi.sum(),'范戴克高于的比例',round((s[hi]<s[v]).mean(),2)); ii=np.where(fw)[0]; ii=ii[np.argsort(-mn[ii])][:8]; print('  出场最多的 8 名低价前锋',[(nm[j],round(val[j]/1e6),round(float(s[j]),3)) for j in ii]); print('  位置均值',{g:round(float(np.average(s[el&(GV==g)],weights=mn[el&(GV==g)])),3) for g in GR if g!='GK'})
    if k=='D': n=names('D'); Z=np.array([B.feats_in(t,YR,'D')[v] for t in WN]); c=.5*(T.loc[VD].values/T.loc[VD].sum()@Z)*o['beta']; print('范戴克各项贡献',sorted([(x,round(float(y),3)) for x,y in zip(n,c) if abs(y)>.004],key=lambda q:-abs(q[1])))
else:
    g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','season','date','home_club_id','away_club_id','home_club_goals','away_club_goals','competition_id']); L=g[(g.competition_id=='GB1')&((g.home_club_id==31)|(g.away_club_id==31))].copy(); L['h']=L.home_club_id==31; L['gd']=np.where(L.h,1,-1)*(L.home_club_goals-L.away_club_goals); L['ga']=np.where(L.h,L.away_club_goals,L.home_club_goals); a=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','minutes_played']); m=a[a.player_id==VD].set_index('game_id').minutes_played; L['m']=L.game_id.map(m).fillna(0); L['on']=L.m>=45
    x=C0[C0.cid==31].set_index('game_id').xgd; L['xgd']=L.game_id.map(x); rng=np.random.default_rng(87)
    for n,q in(('2018/19–2021/22',L[L.season.between(2018,2021)]),('只看2020/21',L[L.season==2020])):
        d=[]; print(n,q.groupby('on').agg(场=('gd','size'),净胜球=('gd','mean'),失球=('ga','mean'),xG差=('xgd','mean')).round(2).to_dict('index'))
        for c in('gd','xgd'):
            u,w=q[q.on][c].dropna().values,q[~q.on][c].dropna().values
            if len(w)>2: b=u[rng.integers(0,len(u),(5000,len(u)))].mean(1)-w[rng.integers(0,len(w),(5000,len(w)))].mean(1); print('   ',c,'有他−没他',round(u.mean()-w.mean(),2),np.percentile(b,[2.5,97.5]).round(2))
