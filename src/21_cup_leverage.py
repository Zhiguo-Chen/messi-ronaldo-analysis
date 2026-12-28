"""欧冠与国家队大赛：两人每场比赛的"最终净胜球 -> 夺冠概率" V(-6..6)，连同开球前的预期进球"""
import pandas as pd,numpy as np,json,itertools,collections
from scipy.stats import poisson
rng=np.random.default_rng(4); K6=np.arange(-6,7)
def lam(sup,tot=2.7): a=max((tot+sup)/2,.2); return a,max(tot-a,.2)
def pgd(a,b): x=poisson.pmf(np.arange(13),a);y=poisson.pmf(np.arange(13),b); o=np.zeros(25); [o.__setitem__(slice(12+i-12,12+i+1),o[12+i-12:12+i+1]+x[i]*y[::-1]) for i in range(13)]; return o   # 下标 12 = 平
def adv1(sup,ag=0):  # 单场/次回合：总比分领先 ag 时的晋级概率，打平按实力略偏的 50%
    p=pgd(*lam(sup)); g=np.arange(-12,13)+ag; return p[g>0].sum()+p[g==0].sum()*.5*(1+np.tanh(sup*.35))
def clipv(f): return np.array([f(int(k)) for k in K6])
# ---------------- 欧冠 ----------------
c=pd.read_pickle('data/club_matches.pkl'); st=c.groupby(['league','club','season']).y_ms.mean().reset_index(); off={'ES1':0,'GB1':.17,'IT1':-.24,'FR1':-.4,'L1':-.1}; st['r']=1.2*st.y_ms+st.league.map(off); rr={(a,b):v for a,b,v in zip(st.club,st.season,st.r)}; H=.39
MP={'AC Milan':'Milan','AS Monaco':'Monaco','AS Roma':'Roma','Bayer Leverkusen':'Leverkusen','Internazionale':'Inter','Lille OSC':'Lille','Manchester United':'Man United','Manchester City':'Man City','Olympique Lyon':'Lyon','Olympique Marseille':'Marseille','Tottenham Hotspur':'Tottenham','Valencia CF':'Valencia','VfB Stuttgart':'Stuttgart','VfL Wolfsburg':'Wolfsburg','AJ Auxerre':'Auxerre'}
q=pd.read_csv('data/raw/engsoc/champs.csv'); q=q[q.Season.between(2003,2011)&~q['round'].str.startswith('Q-')]; q=pd.DataFrame(dict(season=q.Season,date=pd.to_datetime(q.Date),round=q['round'],h=q.home.replace(MP),a=q.visitor.replace(MP),hg=q.hgoal,ag=q.vgoal))
g=pd.read_csv('data/raw/tm/games.csv.gz',parse_dates=['date']); g=g[(g.competition_id=='CL')&g.season.between(2012,2022)]; nm=c.dropna(subset=['cid']).drop_duplicates('cid').set_index('cid').club; f=lambda i,n:nm.get(i,n)
t=pd.DataFrame(dict(season=g.season,date=g.date,round=g['round'].str.replace('Group ','Group').replace(r'last 16.*','R16',regex=True).replace(r'Quarter.*','QF',regex=True).replace(r'Semi.*','SF',regex=True).replace('Final','final'),h=[f(i,n) for i,n in zip(g.home_club_id,g.home_club_name)],a=[f(i,n) for i,n in zip(g.away_club_id,g.away_club_name)],hg=g.home_club_goals,ag=g.away_club_goals)); U=pd.concat([q,t],ignore_index=True)
U.loc[(U.season==2009)&(U['round']=='SF')&(U.h=='Inter')&(U.a=='Barcelona'),'date']=pd.Timestamp('2010-04-20')   # 来源把首回合日期误记为 2009-04-20（2494 场中唯一一处不在本季范围内）
# 五大联赛以外球队：由 ±2 季欧冠成绩反推强度，向 -0.4 收缩
ob=collections.defaultdict(list)
for x in U.itertuples():
    a,b=rr.get((x.h,x.season)),rr.get((x.a,x.season)); d=np.clip(x.hg-x.ag,-4,4); hh=0 if x.round=='final' else H
    if a is not None and b is None: ob[x.a].append((x.season,a-(d-hh)))
    if b is not None and a is None: ob[x.h].append((x.season,b+(d-hh)))
def R(t,s):
    if (t,s) in rr: return rr[t,s]
    v=[r for y,r in ob.get(t,[]) if abs(y-s)<=2]; return (sum(v)-.4*5)/(len(v)+5)
AV={r:np.mean([R(t,s) for s,k in U[U['round']==r].groupby('season') for t in set(k.h)|set(k.a)]) for r in('R16','QF','SF','final')}; print('各轮对手平均强度',{k:round(v,2) for k,v in AV.items()})
tie=lambda d:sum(p*adv1(d+H*1,int(k)) for p,k in zip(pgd(*lam(d-H)),np.arange(-12,13)))
def PT(me,r):  # 已进入 r 轮时的夺冠概率（对手取该轮平均强度）
    o={'R16':['R16','QF','SF'],'QF':['QF','SF'],'SF':['SF'],'final':[]}.get(r,[]); p=adv1(me-AV['final']) if r!='won' else 1.
    for k in o: p*=tie(me-AV[k])
    return p
NX={'R16':'QF','QF':'SF','SF':'final','final':'won'}; out=[]
def club(who,cl,s,d0,d1):
    k=U[(U.season==s)&((U.h==cl)|(U.a==cl))].sort_values('date'); me=R(cl,s)
    for rd,z in k.groupby('round',sort=False):
        z=z.sort_values('date')
        if rd.startswith('Group'):
            G=U[(U.season==s)&(U['round']==rd)].sort_values('date').reset_index(drop=True); T=sorted(set(G.h)|set(G.a)); N=3000; pt=PT(me,'R16'); sm=[]
            for x in G.itertuples(): a,b=lam(R(x.h,s)-R(x.a,s)+H); sm.append((rng.poisson(a,N),rng.poisson(b,N)))
            for i,x in enumerate(G.itertuples()):
                if cl not in (x.h,x.a): continue
                sd=1 if x.h==cl else -1; P=np.zeros((N,4))
                for j,y in enumerate(G.itertuples()):
                    if j==i: continue
                    hg,ag=(np.full(N,y.hg),np.full(N,y.ag)) if y.date<x.date else sm[j]; dd=hg-ag; P[:,T.index(y.h)]+=3*(dd>0)+(dd==0)+dd*.01; P[:,T.index(y.a)]+=3*(dd<0)+(dd==0)-dd*.01
                op=x.a if sd==1 else x.h; im,io=T.index(cl),T.index(op)
                def V(gd):
                    B=P.copy(); B[:,im]+=3*(gd>0)+(gd==0)+gd*.01; B[:,io]+=3*(gd<0)+(gd==0)-gd*.01; return ((B>B[:,[im]]).sum(1)<2).mean()*pt
                sup=R(cl,s)-R(op,s)+sd*H; out.append((who,x.date,'欧冠','小组赛',op,sup,*lam(sup),clipv(V),x.hg if sd==1 else x.ag,x.ag if sd==1 else x.hg))
        else:
            nxt=PT(me,NX[rd]); L=list(z.itertuples()); agg=0
            for i,x in enumerate(L):
                sd=1 if x.h==cl else -1; op=x.a if sd==1 else x.h; base=me-R(op,s); sup=base+(0 if rd=='final' or len(L)==1 else sd*H); mg=(x.hg-x.ag)*sd
                if len(L)==2 and i==0: V=clipv(lambda gd:adv1(base-sd*H,gd))*nxt
                else: V=clipv(lambda gd,A=agg:float(gd+A>0)+(gd+A==0)*.5*(1+np.tanh(sup*.35)))*nxt
                out.append((who,x.date,'欧冠',{'R16':'十六强','QF':'八强','SF':'四强','final':'决赛'}[rd],op,sup,*lam(sup),V,x.hg if sd==1 else x.ag,x.ag if sd==1 else x.hg)); agg+=mg
for s in range(2004,2021): club('messi','Barcelona',s,0,0)
for s in(2021,2022): club('messi','Paris SG',s,0,0)
for s in(*range(2003,2009),2021): club('ronaldo','Man United',s,0,0)
for s in range(2009,2018): club('ronaldo','Real Madrid',s,0,0)
for s in range(2018,2021): club('ronaldo','Juventus',s,0,0)
# ---------------- 国家队大赛 ----------------
d=pd.read_csv('data/raw/intl/results.csv',parse_dates=['date']).dropna(subset=['home_score']); d=d[d.date>='1980'].reset_index(drop=True); E={}; eh=np.zeros(len(d));EH=np.zeros((len(d),2))
Kf=lambda t:60 if t=='FIFA World Cup' else 50 if t in('UEFA Euro','Copa América') else 40 if 'qualif' in t or 'Nations League' in t else 20
for i,(h,a,x,y,t,n) in enumerate(zip(d.home_team,d.away_team,d.home_score,d.away_score,d.tournament,d.neutral)):
    A,B=E.get(h,1500),E.get(a,1500); EH[i]=A,B; df=A-B+(0 if n else 100); eh[i]=df; W=1/(1+10**(-df/400)); z=abs(x-y); G=1 if z<2 else 1.5 if z==2 else (11+z)/8; z=Kf(t)*G*((x>y)+.5*(x==y)-W); E[h]=A+z;E[a]=B-z
d['ed']=eh;d[['eh','ea']]=EH; u=d[d.date>='2000']; pc=np.polyfit(u.ed,(u.home_score-u.away_score),3); sp=lambda e:float(np.polyval(pc,e))
TN={'FIFA World Cup':'世界杯','UEFA Euro':'欧洲杯','Copa América':'美洲杯'}
def nat(who,T,tour,yr):
    k=d[(d.tournament==tour)&(d.date.dt.year==yr)].reset_index(drop=True); ng={('Copa América',2021):4}.get((tour,yr),3); cnt=collections.Counter(); stg=[]
    for x in k.itertuples(): stg.append('G' if cnt[x.home_team]<ng and cnt[x.away_team]<ng else 'K'); cnt[x.home_team]+=1;cnt[x.away_team]+=1
    k['s']=stg; GR=k[k.s=='G']; KO=k[k.s=='K']; par={}
    def fd(a):
        while par.setdefault(a,a)!=a: a=par[a]
        return a
    for x in GR.itertuples(): par[fd(x.home_team)]=fd(x.away_team)
    e0={}; [e0.setdefault(a,b) for x in k.itertuples() for a,b in((x.home_team,x.eh),(x.away_team,x.ea))]
    kt=set(KO.home_team)|set(KO.away_team); nt=len(set(k.home_team)|set(k.away_team)); nq={48:32,32:16,24:16,16:8,12:8,10:8}[nt]; NR=int(np.log2(nq)); th=len(kt); avg=[np.mean(sorted([e0[a] for a in kt])[-max(nq//2**i,4):]) for i in range(NR)]
    me=e0[T]; pr=lambda r:float(np.prod([adv1(sp(me-avg[i])) for i in range(r,NR)])) if r<NR else 1.
    mine=[a for a in par if fd(a)==fd(T)]; ngp=nt//len(mine); third=(nq-2*ngp)/ngp if tour!='Copa América' or yr!=2021 else None; N=3000
    g=GR[GR.home_team.isin(mine)].reset_index(drop=True); sm=[tuple(rng.poisson(l,N) for l in lam(sp(x.ed))) for x in g.itertuples()]
    for i,x in enumerate(g.itertuples()):
        if T not in(x.home_team,x.away_team): continue
        sd=1 if x.home_team==T else -1; op=x.away_team if sd==1 else x.home_team; P=np.zeros((N,len(mine)))
        for j,y in enumerate(g.itertuples()):
            if j==i: continue
            hg,ag=(np.full(N,y.home_score),np.full(N,y.away_score)) if y.date<x.date else sm[j]; dd=hg-ag; P[:,mine.index(y.home_team)]+=3*(dd>0)+(dd==0)+dd*.01; P[:,mine.index(y.away_team)]+=3*(dd<0)+(dd==0)-dd*.01
        im,io=mine.index(T),mine.index(op)
        def V(gd):
            B=P.copy(); B[:,im]+=3*(gd>0)+(gd==0)+gd*.01; B[:,io]+=3*(gd<0)+(gd==0)-gd*.01; rk=(B>B[:,[im]]).sum(1)
            a=(rk<4)*1. if third is None else (rk<2)+(rk==2)*third*np.clip((B[:,im]-1.5)/2,0,1)*1.3; return np.minimum(a,1).mean()*pr(0)
        sup=sd*sp(x.ed) if sd==1 else -sp(x.ed); out.append((who,x.date,TN[tour],'小组赛',op,sup,*lam(sup),clipv(V),*( (x.home_score,x.away_score) if sd==1 else (x.away_score,x.home_score))))
    z=KO[(KO.home_team==T)|(KO.away_team==T)]; NMR={0:'决赛',1:'四强',2:'八强',3:'十六强',4:'三十二强'}; so=pd.read_csv('data/raw/intl/shootouts.csv',parse_dates=['date'])
    for i,x in enumerate(z.itertuples()):
        sd=1 if x.home_team==T else -1; op=x.away_team if sd==1 else x.home_team; sup=sp(x.ed)*sd; 
        lost=i>0 and not alive
        nx=0. if lost else pr(i+1); V=clipv(lambda gd:float(gd>0)+(gd==0)*.5)*nx; gd=(x.home_score-x.away_score)*sd; w=so[(so.date==x.date)&((so.home_team==T)|(so.away_team==T))]; alive=gd>0 or (gd==0 and len(w) and w.winner.iloc[0]==T)
        out.append((who,x.date,TN[tour],'三四名' if lost else NMR[NR-1-i],op,sup,*lam(sup),V,*((x.home_score,x.away_score) if sd==1 else (x.away_score,x.home_score))))
for y in(2006,2010,2014,2018,2022,2026): nat('messi','Argentina','FIFA World Cup',y); nat('ronaldo','Portugal','FIFA World Cup',y)
for y in(2004,2008,2012,2016,2021,2024): nat('ronaldo','Portugal','UEFA Euro',y)
for y in(2007,2011,2015,2016,2019,2021,2024): nat('messi','Argentina','Copa América',y)
o=pd.DataFrame(out,columns='who date comp stage opp sup lf la V gf ga'.split()); o.to_pickle('data/lev_cup.pkl')
o['p']=[float((pgd(a,b)*np.interp(np.arange(-12,13),K6,v)).sum()) for a,b,v in zip(o.lf,o.la,o.V)]; o['lev']=[v[8]-v[4] for v in o.V]
print(o.groupby(['who','comp','stage'],sort=False).agg(n=('p','size'),p=('p','mean'),lev=('lev','mean')).round(3).to_string())
