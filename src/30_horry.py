"""霍利检验：同一支球队、同样的冠军，每个人的份额。份额 = Σ逐场(拿掉他夺冠概率的降幅)；影响力统一用 RAPM 后验"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
from scipy.stats import poisson
P0=np.arange(13)
def dist(a,b): return np.convolve(poisson.pmf(P0,a),poisson.pmf(P0,b)[::-1])
def EV(V,a,b): return float((dist(a,b)*V[np.clip(np.arange(-12,13),-6,6)+6]).sum())
W0=pd.read_csv('output/wowy_all_players.csv').set_index('player_id'); sec=[c for c in W0.columns if 'ms' in c and 'se' in c]; vv=W0.y_ms.dropna(); print('列',list(W0.columns)); se=W0[sec[0]] if sec else None; t2=max(vv.var()-(se**2).median(),1e-5) if sec else None; print('先验方差',t2); EB={i:float(m*t2/(t2+s**2)+vv.mean()*s**2/(t2+s**2)) for i,m,s in zip(W0.index,W0.y_ms,se)} if sec else dict(vv); R=pd.read_csv('output/rapm_goal.csv'); idc=[c for c in R.columns if 'id' in c][0]; R=R.set_index(idc); lg=pd.read_pickle('data/lev_league.pkl'); lg['V']=[np.r_[[x.vl]*6,x.vd,[x.vw]*6] for x in lg.itertuples()]; cu=pd.read_pickle('data/lev_cup.pkl'); cu=cu[cu.comp=='欧冠']
g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','competition_id','season','date','home_club_id','away_club_id']); ap=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','player_club_id','player_name','minutes_played']); O={}
for club,tid,who,lc,y0,y1,LT,CT in (('皇马',418,'ronaldo','Real Madrid',2012,2017,[2016],[2013,2015,2016,2017]),('巴萨',131,'messi','Barcelona',2012,2020,[2012,2014,2015,2017,2018],[2014])):
    G=g[((g.home_club_id==tid)|(g.away_club_id==tid))&g.season.between(y0,y1)&g.competition_id.isin(['ES1','CL'])]; A=ap[(ap.player_club_id==tid)&ap.game_id.isin(G.game_id)]; rows=[]
    for x in G.itertuples():
        d=pd.Timestamp(x.date); z=lg[(lg.club==lc)&((lg.date-d).abs()<=pd.Timedelta(days=1))] if x.competition_id=='ES1' else cu[(cu.who==who)&((cu.date-d).abs()<=pd.Timedelta(days=1))]
        if len(z)==0: continue
        z=z.iloc[0]; V=np.asarray(z.V,float); e0=EV(V,z.lf,z.la); u=(e0-EV(V,max(z.lf-.1,.05),z.la+.1))/.2; rows.append((x.game_id,x.competition_id,x.season,u,e0,d))
    U=pd.DataFrame(rows,columns='game_id c s u e0 d'.split()); st=U.sort_values('d').groupby(['c','s']).e0.first(); M=A.merge(U,on='game_id'); M['m']=M.minutes_played.clip(upper=90)/90; al=M.groupby(['player_id','player_name']).minutes_played.sum().reset_index(); top=al[(al.minutes_played.rank(ascending=False)<=12)|al.player_name.isin(['Nacho Fernández','Lucas Vázquez','Casemiro','Pedro','Xavi'])]; L=[]
    for p,n in zip(top.player_id,top.player_name):
        q=M[M.player_id==p]; r_=dict(n=n)
        for nm,de in(('mkt',EB.get(p,0.)),('rapm',float(R.rapm.get(p,0)))):
            tit=0.;k=0
            for c,Y in(('ES1',LT),('CL',CT)):
                for s in Y: v=q[(q.c==c)&(q.s==s)]; k+=v.minutes_played.sum()>0; tit+=1-float(np.prod(1-np.clip(max(de,0)*v.u*v.m/v.e0.clip(lower=1e-6),0,1)))
            r_|={nm:float(de),'share_'+nm:tit,'titles':int(k)}
        r_['mins']=float(q[[(c=='ES1' and s in LT) or (c=='CL' and s in CT) for c,s in zip(q.c,q.s)]].minutes_played.sum()); r_['per']=r_['share_mkt']/max(r_['titles'],1); L.append(r_)
    L=sorted(L,key=lambda x:-x['share_mkt']); O[club]=L; print(club,'冠军',len(LT)+len(CT)); print(pd.DataFrame(L).round(3).to_string())
json.dump(O,open('output/horry.json','w'),ensure_ascii=False)
