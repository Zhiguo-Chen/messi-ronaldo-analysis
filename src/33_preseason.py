"""真正的开季夺冠概率（只用前 8 轮赔率），以及"没有他"的版本 p(拿掉 s 个净胜球)。输出 data/pwithout.pkl"""
import pandas as pd,numpy as np,sys,re,warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
c=pd.read_pickle('data/club_matches.pkl').sort_values('date'); c['k']=c.groupby(['league','season','club']).cumcount(); E=c[c.k<8].groupby(['league','season','club']).y_ms.mean().rename('e').reset_index(); L=c[c.k>=16].groupby(['league','season','club']).y_ms.mean().rename('l').reset_index(); J=E.merge(L); SL,IC=np.polyfit(J.e,J.l,1); SD=float((J.l-SL*J.e-IC).std())
m=pd.read_pickle('data/matches.pkl'); HA=float(m.msup.mean()); TOT=float((m.hg+m.ag).mean()); er={(a,b,d):SL*e+IC for a,b,d,e in zip(E.league,E.season,E.club,E.e)}
def sim(lg,ss,N,me=None,sh=0.,seed=0):
    d=m[(m.league==lg)&(m.season==ss)]; T=sorted(set(d.home)); ix={t:i for i,t in enumerate(T)}; H=d.home.map(ix).values;A=d.away.map(ix).values; g=np.random.default_rng(seed+ss*11+len(lg)); r=np.array([er.get((lg,ss,t),-.4) for t in T])+g.standard_normal((N,len(T)))*SD
    if me: r[:,ix[me]]-=sh
    P=np.zeros((N,len(T)))
    for a,b in zip(H,A): s=HA+r[:,a]-r[:,b]; x=g.poisson(np.clip((TOT+s)/2,.15,None));y=g.poisson(np.clip((TOT-s)/2,.15,None)); z=x-y; P[:,a]+=3*(z>0)+(z==0)+z*1e-3; P[:,b]+=3*(z<0)+(z==0)-z*1e-3
    return T,np.bincount(P.argmax(1),minlength=len(T))/N
GR=[0,.1,.2,.3,.45,.6]
def cal(a): T,p=sim(*a,1500); return [(a[0],a[1],t,x) for t,x in zip(T,p)]
def foc(a): lg,ss,cl,sh=a; T,p=sim(lg,ss,12000,cl,sh); return (*a,p[T.index(cl)])
def cup(sh):   # 复用第 21 步的赛制代码；俱乐部评分改用开季赔率，并把 sh 从他的球队拿掉
    s=open('src/21_cup_leverage.py').read(); s=s[:s.index("o=pd.DataFrame(out,columns=")]+"o=pd.DataFrame(out,columns='who date comp stage opp sup lf la V gf ga'.split())\n"
    s=s.replace("rr={(a,b):v for a,b,v in zip(st.club,st.season,st.r)}","rr={(b_,a_):1.2*v_+off[l_] for (l_,a_,b_),v_ in ER.items()}"); s=s.replace("    if (t,s) in rr: return rr[t,s]\n","    if (t,s) in rr: return rr[t,s]-(SH if t in ME else 0)\n"); s=s.replace("def club(who,cl,s,d0,d1):\n","def club(who,cl,s,d0,d1):\n    ME.clear(); ME.add(cl)\n").replace("d=pd.read_csv('data/raw/intl/results.csv'","ME.clear()\nd=pd.read_csv('data/raw/intl/results.csv'")
    a="for l in lam(sp(x.ed))) for x in g.itertuples()]"; assert a in s; s=s.replace(a,"for l in lam(sp(x.ed)-SH*(x.home_team==T)+SH*(x.away_team==T))) for x in g.itertuples()]"); a="adv1(sp(me-avg[i]))"; assert a in s; s=s.replace(a,"adv1(sp(me-avg[i])-SH)"); a="sup=sd*sp(x.ed) if sd==1 else -sp(x.ed);"; assert a in s; s=s.replace(a,"sup=(sp(x.ed) if sd==1 else -sp(x.ed))-SH;").replace("print(","(lambda *z:None)(")
    G=dict(SH=sh,ME=set(),ER=er); exec(compile(s,'cup','exec'),G); o=G['o']; o['p']=[float((G['pgd'](a,b)*np.interp(np.arange(-12,13),G['K6'],v)).sum()) for a,b,v in zip(o.lf,o.la,o.V)]; o['cg']=o.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'}); o['y']=np.where(o.cg=='欧冠',np.where(o.date.dt.month>=7,o.date.dt.year,o.date.dt.year-1),o.date.dt.year); o=o.sort_values('date').groupby(['who','cg','y']).p.first().reset_index(); o['sh']=sh; return o
F=[('ES1',s,'Barcelona') for s in range(2004,2021)]+[('FR1',s,'Paris SG') for s in(2021,2022)]+[('GB1',s,'Man United') for s in(*range(2003,2009),2021,2022)]+[('ES1',s,'Real Madrid') for s in range(2009,2018)]+[('IT1',s,'Juventus') for s in(2018,2019,2020)]
if __name__=='__main__':
    print('前8轮 -> 后半程: 斜率',round(SL,3),'漂移标准差',round(SD,3),'主场',round(HA,2))
    LS=[tuple(x) for x in m[['league','season']].drop_duplicates().values]
    with ProcessPoolExecutor(5) as ex: C=[y for x in ex.map(cal,LS,chunksize=4) for y in x]; Z=list(ex.map(foc,[(*f,s) for f in F for s in GR],chunksize=3)); U=list(ex.map(cup,GR))
    d=pd.DataFrame(C,columns='l s t p'.split()); q=pd.concat([m[['league','season','home','hg','ag']].set_axis(['l','s','t','f','a'],axis=1),m[['league','season','away','ag','hg']].set_axis(['l','s','t','f','a'],axis=1)]); q['v']=np.where(q.f>q.a,3,np.where(q.f==q.a,1,0))+(q.f-q.a)*1e-3; q=q.groupby(['l','s','t']).agg(v=('v','sum'),n=('v','size')).reset_index(); q['ch']=(q.v==q.groupby(['l','s']).v.transform('max'))*1
    q.loc[(q.l=='ES1')&(q.s==2006),'ch']=(q[(q.l=='ES1')&(q.s==2006)].t=='Real Madrid')*1; d=d.merge(q); d['b']=pd.cut(d.p,[-1,.01,.05,.15,.3,.5,.7,1]); print('校准 赛季数',d.groupby(['l','s']).ngroups); print(d.groupby('b').agg(pred=('p','mean'),act=('ch','mean'),n=('p','size')).round(3))
    z=pd.DataFrame(Z,columns='l y club sh p'.split()); z['who']=np.where(z.club.isin(['Barcelona','Paris SG']),'messi','ronaldo'); z['cg']='联赛'; u=pd.concat(U); X=pd.concat([z[['who','cg','y','club','sh','p']],u],ignore_index=True); X.to_pickle('data/pwithout.pkl')
    print(z.pivot_table(index='club',columns='sh',values='p').round(3)); print(u.pivot_table(index=['who','cg'],columns='sh',values='p').round(3))
