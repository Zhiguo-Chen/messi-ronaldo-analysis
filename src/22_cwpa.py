import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
from scipy.stats import poisson,norm
rng=np.random.default_rng(9); REM=np.array(json.load(open('output/var.json'))['rem']); KAP=.22; K6=np.arange(-6,7)
rem=lambda t:REM[int(t)] if t<=90 else max((120-t)/90,0)*1.
P0=np.arange(13); 
def dist(a,b):
    x=poisson.pmf(P0,max(a,1e-6));y=poisson.pmf(P0,max(b,1e-6)); return np.convolve(x,y[::-1])      # 净胜 -12..12，下标 12=0
def EV(V,d,a,b): return float((dist(a,b)*V[np.clip(np.arange(-12,13)+d,-6,6)+6]).sum())
L=None; LV=('messi','ronaldo'); bd=dict(messi=pd.Timestamp('1987-06-24'),ronaldo=pd.Timestamp('1985-02-05'))
# ---- 比赛 ----
lg=pd.read_pickle('data/lev_league.pkl'); lg['V']=[np.r_[[x.vl]*6,x.vd,[x.vw]*6] for x in lg.itertuples()]; lg['comp']='联赛'; lg['stage']=''; cu=pd.read_pickle('data/lev_cup.pkl')
CL={'Barcelona':'Barcelona','Paris Saint-Germain':'Paris SG','Manchester United':'Man United','Real Madrid':'Real Madrid','Juventus':'Juventus'}; CM={'La Liga':'联赛','Premier League':'联赛','Serie A':'联赛','Ligue 1':'联赛','Champs League':'欧冠','World Cup':'世界杯','UEFA Euros':'欧洲杯','Copa America':'美洲杯'}
ev=pd.read_pickle('data/events.pkl'); ev=ev[ev.type=='Goals']; tg=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','date','home_club_id','away_club_id']); TID={'Barcelona':131,'Real Madrid':418,'Man United':985,'Juventus':506,'Paris SG':583}
gs=pd.read_csv('data/raw/intl/goalscorers.csv'); GT=dict(messi='Argentina',ronaldo='Portugal'); evg={k:q for k,q in ev.groupby('game_id')}; rows=[]; src={'实际时间线':0,'抽样':0}; miss=0
pm=-np.diff(np.r_[1,REM]); pm=np.clip(pm[1:91],0,None); pm/=pm.sum()
for a in LV:
    c=pd.read_csv(f'data/career_{a}.csv',parse_dates=['date']); c['cp']=c.comp.map(CM); c=c[c.cp.notna()&(c.mins>0)]; ga=pd.read_csv(f'data/ga_{a}.csv'); ga['date']=pd.to_datetime(ga.date); gb={k:q for k,q in ga.groupby('date')}
    for x in c.itertuples():
        club=x.home if x.ha=='H' else x.away; me_home=(CL.get(x.home) is not None and x.ha!='A') if x.cp=='联赛' else None
        if x.cp=='联赛': z=lg[(lg.club==CL.get(club,''))&((lg.date-x.date).abs()<=pd.Timedelta(days=1))]
        else: z=cu[(cu.who==a)&(cu.comp==x.cp)&((cu.date-x.date).abs()<=pd.Timedelta(days=1))]
        if len(z)==0: miss+=1; continue
        z=z.iloc[0]; V,lf,la=np.asarray(z.V,float),z.lf,z.la; gf,gc=int(z.gf),int(z.ga); age=(x.date-bd[a]).days/365.25; m=min(x.mins,90)/90
        D=m; e0=EV(V,0,lf,la); f1=lambda dl:e0-EV(V,0,max(lf-.5*dl,.05),la+.5*dl); A1=f1(.2*D)/.2     # 每 1 单位 δ 的贡献（近似线性）
        G=gb.get(x.date); my=[] if G is None else [(int(t),bool(p),k) for t,p,k in zip(G['min'],G.pen,G.kind)]; TL=None
        if x.date.year>=2012 and x.cp in('联赛','欧冠'):
            i=TID[{'Barcelona':'Barcelona','Real Madrid':'Real Madrid','Manchester United':'Man United','Juventus':'Juventus','Paris Saint-Germain':'Paris SG'}[club if club in CL else (x.home if x.home in CL else x.away)]]; y=tg[(tg.date==x.date.strftime('%Y-%m-%d'))&((tg.home_club_id==i)|(tg.away_club_id==i))]
            if len(y) and y.game_id.iloc[0] in evg: q=evg[y.game_id.iloc[0]]; TL=([int(t) for t,k in zip(q.minute,q.club_id) if k==i],[int(t) for t,k in zip(q.minute,q.club_id) if k!=i])
        elif x.cp not in('联赛','欧冠'):
            q=gs[(abs((pd.to_datetime(gs.date)-x.date).dt.days)<=1)&((gs.home_team==GT[a])|(gs.away_team==GT[a]))]
            if q.minute.notna().all(): TL=([int(t) for t,k in zip(q.minute,q.team) if k==GT[a]],[int(t) for t,k in zip(q.minute,q.team) if k!=GT[a]])
        if TL is not None and (len(TL[0]),len(TL[1]))!=(gf,gc): TL=None
        src['实际时间线' if TL else '抽样']+=bool(my); real=0.; rg_=0.
        if my:
            mt=[t for t,_,_ in my]; S=1 if TL else 40
            for _ in range(S):
                if TL: of=list(TL[0]); og=TL[1]
                else: of=mt+list(rng.choice(np.arange(1,91),max(gf-len(mt),0),p=pm)); og=list(rng.choice(np.arange(1,91),gc,p=pm))
                for t,p,k in my:
                    b=[v for v in of if v<t]; same=[v for v in of if v==t]; d0=len(b)-sum(1 for v in og if v<t); r=rem(t); g_=EV(V,d0+1,lf*r,la*r)-EV(V,d0,lf*r,la*r); real+=g_/S
        av=0.; wt=0.
        for t in range(5,91,10): r=REM[t]; s0=dist(lf*(1-r),la*(1-r)); s0=s0[6:19]/s0[6:19].sum(); dl_=np.array([EV(V,int(k)+1,lf*r,la*r)-EV(V,int(k),lf*r,la*r) for k in K6]); av+=pm[max(t-5,0):t+5].sum()*float((s0*dl_).sum()); wt+=pm[max(t-5,0):t+5].sum()
        opp=z.opp; rows.append((a,x.date,x.cp,z.stage,opp,gf,gc,x.mins,age,lf,la,e0,V[8]-V[4],A1,len(my),real,av/wt,lf*min(x.mins,120)/90,sum(1 for q in my if q[2]=='goal'),sum(1 for q in my if q[2]!='goal'),sum(1 for q in my if q[1])))
r=pd.DataFrame(rows,columns='who date comp stage opp gf ga mins age lf la p0 lev A1 k real avg exp goals ast pens'.split()); r['season']=np.where(r.date.dt.month>=7,r.date.dt.year,r.date.dt.year-1)
# 他自己平时的产出占比：同类年龄段（±2 岁滚动）
r['shr']=0.
for a,g in r.groupby('who'):
    for i,x in g.iterrows(): q=g[(g.age-x.age).abs()<=2]; r.loc[i,'shr']=q.k.sum()/q.exp.sum()
r.to_pickle('data/cwpa.pkl'); print('比赛',len(r),'未匹配',miss,src)
