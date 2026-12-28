"""C罗与梅西各阶段：有他没他（真实净胜球与赔率，扣对手主客）、产出、过人与关键传球、夺冠贡献值"""
import pandas as pd,numpy as np; rng=np.random.default_rng(90)
PH={'ronaldo':[('曼联 03–06',2003,2005),('曼联 06–09',2006,2008),('皇马 09–13',2009,2012),('皇马 13–18',2013,2017),('尤文 18–21',2018,2020),('曼联 21–22',2021,2022)],'messi':[('巴萨 04–08',2004,2007),('巴萨 08–12',2008,2011),('巴萨 12–17',2012,2016),('巴萨 17–21',2017,2020),('巴黎 21–23',2021,2022)]}; r=pd.read_pickle('data/ko_match.pkl')
for w,P in PH.items():
    d=pd.read_pickle(f'data/wowy_{w}.pkl'); d=d[~((w=='ronaldo')&(d.season==2021)&(d.club=='Juventus'))]; c=pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']); c=c[c.comp.isin(['Premier League','La Liga','Serie A','Ligue 1'])]; c['y']=np.where(c.date.dt.month>=7,c.date.dt.year,c.date.dt.year-1)
    for n,a,b in P:
        q=d[d.season.between(a,b)].copy(); g=q.club+q.season.astype(str); o={}
        for y in('y_gd','y_ms'):
            v=q.dropna(subset=[y]); gg=g.loc[v.index]; s=v.s.astype(float); z=s-s.groupby(gg).transform('mean'); e=v[y]-v[y].groupby(gg).transform('mean'); bb=(z*e).sum()/(z*z).sum(); rs=e-bb*z; o[y]=f'{bb:+.2f}±{np.sqrt((z*z*rs*rs).sum())/(z*z).sum():.2f}'
        k=c[c.y.between(a,b)]; m=k.mins.sum()/90; h=k[k['Key Passes'].notna()]; hm=h.mins.sum()/90; l=r[(r.who==w)&r.season.between(a,b)]
        print(f"{n} 联赛{len(k)}场 首发/缺 {int(q.s.sum())}/{int((1-q.s).sum())} | 有他没他 真实 {o['y_gd']} 赔率 {o['y_ms']} | 每90 非点球 {(k.goals-k.pens).sum()/m:.2f} 助攻 {k.assists.sum()/m:.2f} 占本队进球 {(k.goals+k.assists).sum()/np.where(k.ha=='H',k.hg,k.ag).sum():.2f}"+(f" 过人 {h['Successful Dribbles'].sum()/hm:.1f} 关键传球 {h['Key Passes'].sum()/hm:.1f} 射门 {h['Shots'].sum()/hm:.1f}（{len(h)}场）" if hm>5 else '')+f" | 夺冠贡献值 每90 {l.real.sum()/(l.mins.sum()/90):.4f}")
