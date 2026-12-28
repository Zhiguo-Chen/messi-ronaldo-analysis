"""用户的替补定义：当季首发其余十人的平均身价，取身价接近的五大联赛前锋来顶替。试算，不进主数字"""
import json; src=open('src/132_market_focal.py').read(); i=src.index("mb={w:"); i=src.rfind('\n',0,i)+1; import io,contextlib; buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src[:i])
SS_,D_,C_=SS,DD,C; OD={w:O[f'{w}|整场没上|全生涯'][1:3] for w in('messi','ronaldo')}
A5=['GB1','ES1','IT1','L1','FR1']; pl=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','name','position','date_of_birth']).set_index('player_id'); v=pd.read_csv('data/raw/tm/player_valuations.csv.gz',parse_dates=['date']).sort_values('date'); v=v[v.market_value_in_eur>0]; v['pos']=v.player_id.map(pl.position)
VAL={}
for s in range(2003,2025): q=v[(v.date<=f'{s+1}-01-15')&(v.date>=f'{s-1}-06-01')].groupby('player_id').tail(1).set_index('player_id'); VAL[s]=q
def big(s): return VAL[s][VAL[s].player_club_domestic_competition_id.isin(A5)]
# 首发十人
GM=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','season','competition_id']); L=pd.read_pickle('data/lineups.pkl'); L=L[L.type=='starting_lineup'].merge(GM[GM.competition_id.isin(A5+['CL'])],on='game_id')[['season','club_id','game_id','player_id']]
EX=pd.read_pickle('data/era_xi.pkl'); EX=EX[EX.s.between(2008,2012)]; PIDW=dict(messi=28003,ronaldo=8198); CL={('messi',y):131 if y<=2020 else 583 for y in range(2004,2023)}; CL.update({('ronaldo',y):985 if y<=2008 or y>=2021 else 418 if y<=2017 else 506 for y in range(2003,2023)}); XI={}
for (w,y),c in CL.items():
    if y>=2013: q=L[(L.season==y)&(L.club_id==c)].player_id
    elif y>=2008:
        me=EX[(EX.s==y)&(EX.tm==PIDW[w])]; k=me[['id','home']].drop_duplicates(); q=EX.merge(k,on=['id','home']).tm.dropna().astype(int)
    else: continue
    n=q[q!=PIDW[w]].value_counts(); XI[w,y]=n
def pct(s,x): b=big(s); f=np.log(b[b.pos=='Attack'].market_value_in_eur); return float((f<np.log(x)).mean())
T={}
for (w,y),n in XI.items():
    q=VAL[y].reindex(n.index); ok=q.market_value_in_eur.notna(); q,m=q[ok],n[ok.values]; raw=float(np.average(q.market_value_in_eur,weights=m)); b=big(y); pr=[float((b[b.pos==p].market_value_in_eur<x).mean()) for p,x in zip(q.pos,q.market_value_in_eur)]; T[w,y]=dict(cover=float(m.sum()/n.sum()),eur=raw,A=pct(y,raw),B=float(np.average(pr,weights=m)))
for w,y0,ys in(('messi',2008,range(2004,2008)),('ronaldo',2008,range(2003,2008))):
    for y in ys: T[w,y]=dict(cover=0.,eur=np.nan,A=np.mean([T[w,u]['A'] for u in(2008,2009)]) if w=='messi' else T[w,2008]['A'],B=np.mean([T[w,u]['B'] for u in(2008,2009)]) if w=='messi' else T[w,2008]['B'])
# 前锋的模型能力，2014–2024
F=pd.read_pickle(f'{OUT}/fit_full.pkl')['主版本']; from importlib import import_module; TF=import_module('64_bridge_tune'); fin=TF.fin(list(range(2014,2025)),120)[0].reindex(PID).fillna(0).values; a=pd.read_pickle('data/c_ap.pkl'); p=a.groupby(['player_id','season']).agg(mins=('minutes_played','sum'),npxg=('npxg','sum')).reset_index(); p=p[p.player_id.isin(IX)&(p.mins>=900)&p.season.between(2014,2024)&~p.player_id.isin(FOC)]; ii=p.player_id.map(IX).astype(int).values; p['ab']=[F['all'][s][k] for s,k in zip(p.season,ii)]; p['ab']+=fin[ii]*p.npxg/p.mins*90*p.season.map(TF.FAC); p['pos']=p.player_id.map(pl.position); p=p[p.pos=='Attack']; p['val']=[VAL[s].market_value_in_eur.get(k,np.nan) for s,k in zip(p.season,p.player_id)]; p=p.dropna(subset=['val']); p['q']=[pct(s,x) for s,x in zip(p.season,p.val)]; p['age']=p.season+.5-pd.to_datetime(pl.date_of_birth.reindex(p.player_id)).dt.year.values
print('前锋赛季',len(p),'身价排位与模型能力的相关',round(p.q.corr(p.ab,method='spearman'),2)); [print('  前锋身价排位',f'{lo:.0%}–{hi:.0%}','能力',round(np.average(z.ab,weights=z.mins),3),'同档里个人差异',round(z.ab.std(),3),len(z)) for lo,hi in((.3,.5),(.5,.7),(.7,.8),(.8,.9),(.9,.95),(.95,1.01)) for z in [p[p.q.between(lo,hi)]]]
def near(y,x):
    z=p[(p.season==y)] if 2014<=y else p; z=z.assign(d=abs(z.q-x)).nsmallest(25 if y>=2014 else 200,'d'); return z
R={'A':{},'B':{}}
for (w,y),t in sorted(T.items()):
    for k in 'AB': z=near(y,t[k]); R[k][w,y]=float(np.average(z.ab,weights=z.mins))
for w in PIDW:
    print(w); [print('  ',y,'十人平均身价(百万)',round(T[w,y]['eur']/1e6,1),'配上身价',round(T[w,y]['cover'],2),'| 照原话 前锋排位',round(T[w,y]['A'],2),'能力',round(R['A'][w,y],3),'| 按位置排位',round(T[w,y]['B'],2),'能力',round(R['B'][w,y],3),'例',', '.join(pl.name.reindex(near(y,T[w,y]['A']).head(4).player_id)) if y>=2014 else '') for y in sorted(u for (o,u) in T if o==w)]
av={w:(D_[w]*SS_[w].mins.values[:,None]).sum(0)/SS_[w].mins.sum() for w in PIDW}
for w in PIDW: print('十九季平均替补能力',w,{k:round(float(np.mean([x for (o,y),x in R[k].items() if o==w])),3) for k in 'AB'},'现在用的',round(float(RD.mean()),3),'本人',round(float(av[w].mean()),3))
def loss2(w,rep,sh):
    o=0
    for i in np.where(C_.who==w)[0]:
        k=int(np.argmin(abs(SS_[w].s.values-C_.ss[i])));
        if C_.cg[i] not in('联赛','欧冠'): continue
        x=D_[w][k]+sh-rep(C_.ss[i]); o=o+P[i,0]-f(i,x)
    return o
OUTP={}
for nm,rp in (('强队替补（现在）',lambda w:(lambda y:RD)),('照原话：身价等于十人平均的前锋',lambda w:(lambda y:R['A'][w,min(max(y,2004 if w=='messi' else 2003),2022)])),('按位置排位换算',lambda w:(lambda y:R['B'][w,min(max(y,2004 if w=='messi' else 2003),2022)]))):
    for rl in('模型','赔率'):
        r={}
        for w in PIDW:
            b,s=OD[w]; sh=0. if rl=='模型' else rng.normal(b,s,N)-(av[w]-RD); r[w]=loss2(w,rp(w),sh)
        x,z=r['messi'],r['ronaldo']; OUTP[f'{nm}|{rl}']=[float(x.mean()),float(z.mean()),float((x>z).mean()),*map(float,np.percentile(x,[2.5,97.5])),*map(float,np.percentile(z,[2.5,97.5]))]; print(nm,rl,'俱乐部冠军少拿 梅西/C罗',np.round(OUTP[f'{nm}|{rl}'],2).tolist())
json.dump(dict(T={f'{w}|{y}':t for (w,y),t in T.items()},R={k:{f'{w}|{y}':x for (w,y),x in r.items()} for k,r in R.items()},titles=OUTP),open('data/audit/value_repl.json','w'),ensure_ascii=False)
