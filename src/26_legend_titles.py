"""六位历史球星 + 梅罗：联赛/欧冠/世界杯/洲际 的冠军难度，外加安慰剂（同样起点的球队窗口）"""
import pandas as pd,numpy as np,json,re,warnings,importlib.util; warnings.filterwarnings('ignore')
sp=importlib.util.spec_from_file_location('d','src/25_difficulty.py'); D=importlib.util.module_from_spec(sp); sp.loader.exec_module(D); rng=np.random.default_rng(6)
# ---- 圣保罗州联赛 ----
W=json.load(open('data/raw/wiki/paulista.json')); CH={}
for l in re.sub('<[^>]+>','',open('data/raw/logs/rsssf_splchamp.html',encoding='latin1').read()).split('\n'):
    m=re.match(r'\s*(19\d\d) - (.+?) \(',l)
    if m and 1935<=int(m[1])<=1975: CH[int(m[1])]=m[2]
R=[];AB=[]
for y in range(1946,1975):
    t=W[f'{y} Campeonato Paulista']; tot={}
    for blk in re.split(r'#invoke:\s*[Ss]ports table',t)[1:]:
        nm={k:re.sub(r'.*\|','',re.sub(r'[\[\]]','',v)).strip() for k,v in re.findall(r'name_(\w+?)\s*=\s*(\[\[[^\]]+\]\])',blk)}
        for k,n in nm.items():
            g=lambda q:(lambda m:int(m[1]) if m else 0)(re.search(rf'\|\s*{q}_{k}\s*=\s*(\d+)',blk)); w,d,l=g('win'),g('draw'),g('loss')
            if w+d+l: a=tot.setdefault(n,np.zeros(5)); a+=[w,d,l,g('gf'),g('ga')]
    if len(tot)<8: AB.append((y,len(tot))); continue
    mx=max(v[:3].sum() for v in tot.values())
    for n,v in tot.items():
        if v[:3].sum()>=.45*mx: R.append((y,n,(2*v[0]+v[1])/v[:3].sum()+(v[3]-v[4])/v[:3].sum()*1e-3))
q=pd.DataFrame(R,columns='s t idx'.split()); q['z']=q.groupby('s').idx.transform(lambda x:(x-x.mean())/x.std()); q['lg']='paulista'; print('圣保罗州联赛 解析赛季',q.s.nunique(),'缺',AB); top=q.loc[q.groupby('s').idx.idxmax()].set_index('s').t; print('积分第一 vs 官方冠军不一致:',{y:(top[y],CH[y]) for y in top.index if top[y].split()[0]!=CH[y].split()[0]})
for x in q.itertuples(): D.Z['paulista',x.t,x.s]=x.z
D.first['paulista']=1946; g0={s:g for s,g in q.groupby('s')}
for s,g in g0.items(): D.SZ['paulista',s]=g.assign(ch=0)
rows=[]
for s in range(1957,1975):
    if s not in g0: print('缺',s); continue
    t='Santos'; rows.append(('贝利','paulista',t,1957,s,D.ptitle('paulista',s,t,1957),D.ptitle('paulista',s,t,s),int(CH[s].startswith('Santos')),CH[s]))
v=pd.read_pickle('data/difficulty.pkl'); v=pd.concat([v,pd.DataFrame(rows,columns=list(v.columns[:9]))],ignore_index=True); v['comp']='联赛'
# 同一个冠军，豪门来拿有多难？
print('--- 同季对比（赛季前概率）'); CMP={}
for s in (1986,1989): p=D.ptitle('italy',s,N=40000); CMP[s]={k:p[k] for k in ('Juventus','AC Milan','Inter','SSC Napoli','AS Roma') if k in p}; print(s,{k:round(float(x),3) for k,x in CMP[s].items()})
# ---- 安慰剂：历史上起点相同的球队，随后 n 季拿到 >=W 冠的比例 ----
c=pd.read_pickle('data/title_calib.pkl'); wn={(l,t):g.set_index('s').ch for (l,t),g in c.groupby(['l','t'])}; PL=[]
for (w,cl,a),g in v.groupby(['who','club','arr'],sort=False):
    n=int(g.s.max()-a+1); p1=g.p0.iloc[0]; k=c[(c.p>p1/1.5)&(c.p<p1*1.5+.005)]; o=[]
    for x in k.itertuples():
        if D.first[x.l]+4<=x.s and x.s+n-1<=2024 and not(x.t==cl and abs(x.s-a)<n): o.append(wn[x.l,x.t].reindex(range(x.s,x.s+n)).fillna(0).sum())
    o=np.array(o); W_=g.win.sum(); PL.append((w,cl,a,n,p1,W_,len(o),o.mean(),(o>=W_).mean()))
pl=pd.DataFrame(PL,columns='who club arr n p1 W windows mean share'.split()); print('--- 安慰剂窗口'); print(pl.round(3).to_string())
# ---- 欧冠：杯赛内 Elo + 条件 logit ----
e=pd.read_csv('data/raw/engsoc/champs.csv').dropna(subset=['hgoal','vgoal']); e=e.sort_values('Date')
# champs.csv 的 2016/17、2017/18 只有决赛：2016/17 起改用 Transfermarkt，队名用 2012-2015 同日同比分的比赛投票对应
tg=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['competition_id','season','round','date','home_club_id','away_club_id','home_club_name','away_club_name','home_club_goals','away_club_goals']); tg=tg[tg.competition_id=='CL'].dropna(subset=['home_club_goals'])
mm=e[e.Season.between(2012,2015)].merge(tg,left_on=['Date','hgoal','vgoal'],right_on=['date','home_club_goals','away_club_goals']); vt=pd.concat([mm[['home_club_id','home']].set_axis(['i','n'],axis=1),mm[['away_club_id','visitor']].set_axis(['i','n'],axis=1)]).value_counts().reset_index().drop_duplicates('i'); vt=vt[vt['count']>=2]; NM=dict(zip(vt.i,vt.n))
HAND={583:'Paris Saint-Germain',31:'Liverpool',281:'Manchester City',148:'Tottenham Hotspur',46:'Internazionale',6195:'SSC Napoli',12:'AS Roma'}; NM.update({k:v for k,v in HAND.items()}); nn=lambda i,n:NM.get(i,n)
ex=tg[tg.season.between(2016,2022)]; ex=pd.DataFrame(dict(Season=ex.season,Date=ex.date,round=ex['round'],home=[nn(i,n) for i,n in zip(ex.home_club_id,ex.home_club_name)],visitor=[nn(i,n) for i,n in zip(ex.away_club_id,ex.away_club_name)],hgoal=ex.home_club_goals,vgoal=ex.away_club_goals)); e=pd.concat([e[e.Season<2016],ex[~ex['round'].str.contains('ualif|Play-?off',case=False,regex=True)]],ignore_index=True); e['round']=e['round'].astype(str); print('补全后每季欧冠场次',e[e.Season>=2014].groupby('Season').size().to_dict()); A0=set(e[e.Season<2016].home); print('2016 起的新名字',sorted(set(e[e.Season>=2016].home)-A0))
ent={s:sorted(set(g[~g['round'].str.startswith('Q-')].home)|set(g[~g['round'].str.startswith('Q-')].visitor)) for s,g in e.groupby('Season')}
WN=dict(zip(range(1955,2023),'Real Madrid|Real Madrid|Real Madrid|Real Madrid|Real Madrid|SL Benfica|SL Benfica|AC Milan|Internazionale|Internazionale|Real Madrid|Celtic|Manchester United|AC Milan|Feyenoord|AFC Ajax|AFC Ajax|AFC Ajax|Bayern Munich|Bayern Munich|Bayern Munich|Liverpool|Liverpool|Nottingham Forest|Nottingham Forest|Liverpool|Aston Villa|Hamburger SV|Liverpool|Juventus|Steaua Bucuresti|FC Porto|PSV Eindhoven|AC Milan|AC Milan|Red Star Belgrade|Barcelona|Olympique Marseille|AC Milan|AFC Ajax|Juventus|Borussia Dortmund|Real Madrid|Manchester United|Real Madrid|Bayern Munich|Real Madrid|AC Milan|FC Porto|Liverpool|Barcelona|AC Milan|Manchester United|Barcelona|Internazionale|Barcelona|Chelsea|Bayern Munich|Real Madrid|Barcelona|Real Madrid|Real Madrid|Real Madrid|Liverpool|Bayern Munich|Chelsea|Real Madrid|Manchester City'.split('|'))); WN={s:w for s,w in WN.items() if s in ent}; rs=[t for t in ent[1990] if re.search('Red Star|Zvezda|Beograd|Belgrad',t)]; WN[1990]=rs[0] if rs else WN[1990]; print('1990/91 冠军在库中的名字',rs)
def run(rho,K):
    E={};snap={}
    for s,g in e.groupby('Season'):
        E={k:1450+rho*(v-1450) for k,v in E.items()}; snap[s]=dict(E)
        for x in g.itertuples():
            A,B=E.get(x.home,1450),E.get(x.visitor,1450); f=1/(1+10**(-(A-B+60)/400)); gd=abs(x.hgoal-x.vgoal); z=K*(1+.3*max(gd-1,0))*((x.hgoal>x.vgoal)+.5*(x.hgoal==x.vgoal)-f); E[x.home]=A+z;E[x.visitor]=B-z
    return snap
from scipy.optimize import minimize_scalar,minimize
def ll(b,sn): return -sum((lambda u:b*(sn[s].get(w,1450)-1450)/100-np.log(np.exp(b*(u-1450)/100).sum()))(np.array([sn[s].get(t,1450) for t in ent[s]])) for s,w in WN.items() if s>=1958 and w in ent[s])
best=min(((lambda sn:(lambda m:(m.fun,rho,K,m.x))(minimize_scalar(ll,args=(sn,),bounds=(0,6),method='bounded')))(run(rho,K)) for rho in(.4,.5,.6,.7,.8,.9,1.) for K in(24,40,60))); snap=run(best[1],best[2]); b=best[3]; print('欧冠 -logL/回归系数/K/β',np.round(best,3),' 均匀猜测 -logL',round(sum(np.log(len(ent[s])) for s in WN if s>=1958),1)); RHO=best[1]
def pe(s,t,a): u=np.array([1450+(snap[a].get(k,1450)-1450)*RHO**(s-a) if k==t else snap[s].get(k,1450) for k in ent[s]]); q=np.exp(b*(u-1450)/100); return float(q[ent[s].index(t)]/q.sum()) if t in ent[s] else None
cc=pd.DataFrame([(pe(s,t,s),t==WN[s]) for s in WN if s>=1958 for t in ent[s]],columns=['p','w']); cc['b']=pd.cut(cc.p,[-1,.02,.05,.1,.2,1]); print('欧冠校准'); print(cc.groupby('b').agg(pred=('p','mean'),act=('w','mean'),n=('p','size')).round(3)); print('皇马赛季前',{s:round(pe(s,'Real Madrid',s),3) for s in range(2009,2018)})
EC={'马拉多纳':[('SSC Napoli',1984,1990)],'克鲁伊夫':[('AFC Ajax',1964,1972),('Barcelona',1973,1977),('AFC Ajax',1981,1982),('Feyenoord',1983,1983)],'贝肯鲍尔':[('Bayern Munich',1965,1976),('Hamburger SV',1980,1981)],'齐达内':[('Juventus',1996,2000),('Real Madrid',2001,2005)],'罗纳尔多':[('Barcelona',1996,1996),('Internazionale',1997,2001),('Real Madrid',2002,2005)],'梅西':[('Barcelona',2004,2020),('Paris Saint-Germain',2021,2022)],'C罗':[('Manchester United',2003,2008),('Real Madrid',2009,2017),('Juventus',2018,2020),('Manchester United',2021,2021)]}; er=[]
for w,L in EC.items():
    for t,a,z in L:
        for s in range(a,z+1):
            p=pe(s,t,a)
            if p is not None: er.append((w,'europe',t,a,s,p,pe(s,t,s),int(WN[s]==t),WN[s]))
ev=pd.DataFrame(er,columns=list(v.columns[:9])); ev['comp']='欧冠'
# ---- 大赛 ----
d=pd.read_csv('data/raw/intl/results.csv',parse_dates=['date']).dropna(subset=['home_score']); d=d[d.date>='1920'].reset_index(drop=True); S={};T=[]
Kf=lambda t:60 if t=='FIFA World Cup' else 50 if t in('UEFA Euro','Copa América') else 40 if 'qualif' in t or 'Nations League' in t else 20
CHN={('FIFA World Cup',y):t for y,t in {1950:'Uruguay',1954:'Germany',1958:'Brazil',1962:'Brazil',1966:'England',1970:'Brazil',1974:'Germany',1978:'Argentina',1982:'Italy',1986:'Argentina',1990:'Germany',1994:'Brazil',1998:'France',2002:'Brazil',2006:'Italy',2010:'Spain',2014:'Germany',2018:'France',2022:'Argentina',2026:'Spain'}.items()}|{('UEFA Euro',y):t for y,t in {1972:'Germany',1976:'Czechoslovakia',1980:'Germany',1984:'France',1988:'Netherlands',1992:'Denmark',1996:'Germany',2000:'France',2004:'Greece',2008:'Spain',2012:'Spain',2016:'Portugal',2021:'Italy',2024:'Spain'}.items()}|{('Copa América',y):t for y,t in {1987:'Uruguay',1989:'Brazil',1991:'Argentina',1993:'Argentina',1995:'Uruguay',1997:'Brazil',1999:'Brazil',2001:'Colombia',2004:'Brazil',2007:'Brazil',2011:'Uruguay',2015:'Chile',2016:'Chile',2019:'Brazil',2021:'Argentina',2024:'Argentina'}.items()}
seen={}
for i,(dt,h,a,x,y,t,n) in enumerate(zip(d.date,d.home_team,d.away_team,d.home_score,d.away_score,d.tournament,d.neutral)):
    k=(t,dt.year)
    if k in CHN and k not in seen: seen[k]=dict(S)
    A,B=S.get(h,1500),S.get(a,1500); f=1/(1+10**(-(A-B+(0 if n else 100))/400)); g=abs(x-y); G=1 if g<2 else 1.5 if g==2 else (11+g)/8; z=Kf(t)*G*((x>y)+.5*(x==y)-f); S[h]=A+z;S[a]=B-z
prt={k:sorted(set(g.home_team)|set(g.away_team)) for k,g in d.groupby(['tournament',d.date.dt.year]) if k in CHN}; host={k:set(g[~g.neutral.astype(bool)].home_team) for k,g in d.groupby(['tournament',d.date.dt.year]) if k in CHN}; print('冠军不在名单',[k for k in CHN if CHN[k] not in prt[k]])
U={k:(np.array([seen[k].get(t,1500) for t in prt[k]]),np.array([t in host[k] for t in prt[k]])*1.) for k in CHN}
nl=lambda q:-sum((lambda u:u[prt[k].index(CHN[k])]-np.log(np.exp(u).sum()))(q[0]*(U[k][0]-1700)/100+q[1]*U[k][1]) for k in CHN); m=minimize(nl,[.5,.5]).x; print('大赛 β/100Elo, 东道主',m.round(2),'n',len(CHN))
def pn(k,t): u=np.exp(m[0]*(U[k][0]-1700)/100+m[1]*U[k][1]); return float(u[prt[k].index(t)]/u.sum())
NT={'贝利':('Brazil',{'世界杯':[1958,1962,1966,1970]}),'马拉多纳':('Argentina',{'世界杯':[1982,1986,1990,1994],'洲际':[1987,1989]}),'克鲁伊夫':('Netherlands',{'世界杯':[1974],'洲际':[1976]}),'贝肯鲍尔':('Germany',{'世界杯':[1966,1970,1974],'洲际':[1972,1976]}),'齐达内':('France',{'世界杯':[1998,2002,2006],'洲际':[1996,2000,2004]}),'罗纳尔多':('Brazil',{'世界杯':[1998,2002,2006],'洲际':[1997,1999]}),'梅西':('Argentina',{'世界杯':[2006,2010,2014,2018,2022,2026],'洲际':[2007,2011,2015,2016,2019,2021,2024]}),'C罗':('Portugal',{'世界杯':[2006,2010,2014,2018,2022,2026],'洲际':[2004,2008,2012,2016,2021,2024]})}; nr=[]
for w,(t,L) in NT.items():
    for cp,Y in L.items():
        for y in Y:
            k=('FIFA World Cup' if cp=='世界杯' else 'Copa América' if t in('Brazil','Argentina') else 'UEFA Euro',y); p=pn(k,t); nr.append((w,'intl',t,y,y,p,p,int(CHN[k]==t),CHN[k],cp))
nv=pd.DataFrame(nr,columns=list(v.columns[:9])+['comp']); A=pd.concat([v,ev,nv],ignore_index=True); A['bits']=np.where(A.win==1,-np.log2(A.p0.clip(lower=1e-4)),0)
print(nv[nv.win==1][['who','comp','s','p0']].round(3).to_string()); print(ev[ev.win==1][['who','club','s','p0','p1']].round(3).to_string())
t=A.groupby(['who','comp']).agg(n=('s','size'),W=('win','sum'),exp=('p0','sum'),bits=('bits','sum')); print(t.round(2).to_string())
WP=[np.sort([pn(k,t) for t in prt[k]])[::-1][:5].mean() for k in CHN if k[0]=='FIFA World Cup' and k[1]>=1998]; EP=[np.sort([pn(k,t) for t in prt[k]])[::-1][:5].mean() for k in CHN if k[0]!='FIFA World Cup' and k[1]>=1996]; print('世界杯前五平均',np.mean(WP).round(3),'洲际前五平均',np.mean(EP).round(3)); json.dump(dict(wc=float(np.mean(WP)),cont=float(np.mean(EP))),open('output/scar_nt.json','w'))
def poib(p,w):
    d=np.array([1.]); 
    for x in p: d=np.convolve(d,[1-x,x])
    return float(d[w:].sum())
o=A.groupby('who').apply(lambda g:pd.Series(dict(n=len(g),W=g.win.sum(),exp=g.p0.sum(),bits=g.bits.sum(),bpt=g.bits.sum()/max(g.win.sum(),1),p=poib(g.p0,int(g.win.sum()))))); o['超预期']=o.W-o.exp; print(o.sort_values('bits',ascending=False).round(4).to_string()); A.to_pickle('data/difficulty_all.pkl')
json.dump(dict(cmp={str(k):{a:float(b) for a,b in x.items()} for k,x in CMP.items()},by=[dict(who=a,comp=b,**{k:float(z) for k,z in r_.items()}) for (a,b),r_ in t.iterrows()],tot={a:{k:float(z) for k,z in r_.items()} for a,r_ in o.iterrows()},pl=pl.to_dict('records'),wins=A[A.win==1][['who','comp','club','s','p0','bits']].to_dict('records')),open('output/difficulty.json','w'),ensure_ascii=False,default=float)
