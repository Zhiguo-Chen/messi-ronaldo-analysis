# 当时直接在终端里运行的原命令（仅抹去本机路径），只作记录
cd .; S=<tmp>; sysctl -n hw.ncpu; mkdir -p data/raw/logs; cp $S/ny_neymar-intlg.html data/raw/logs/rsssf_neymar-intlg.html; shasum output/var.json output/intl.json output/output_grid.json data/cwpa.pkl data/var_matches.pkl data/lev_cup.pkl data/lev_league.pkl > $S/before.sha
cat > src/54_neymar_joint.py <<'E'
"""梅西 vs 内马尔 联合估计：设定与 38 相同，目标只能用"2013/14 以后"（内马尔此前不在欧洲）；三人都不参与拟合。用法 {week|r1|r2}"""
import sys,itertools,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from joint_lib import *
sp=sys.argv[1]; d=load(sp); FO={'梅西':28003,'内马尔':68290,'C罗':8198}; ix={k:np.where(d['ids']==v)[0][0] for k,v in FO.items()}; rng=np.random.default_rng(17); s38=open('src/38_unblind.py').read(); exec([l for l in s38.split('\n') if l.startswith('SETS=')][0]); exec('def draws'+s38.split('def draws')[1].split('def run')[0]); rows=[]
def run(P,use,npos,tail,N=4000):
    o={}
    for k,i in ix.items(): y,e,W=comb(d['Y'][:,i][:,use][:,None],d['E'][:,i][:,use][:,None]); o[k]=draws(y[0],W[:,0],np.r_[1.,d['str'][i],np.zeros(npos-1)],P,use,tail,N)[:,0]
    return o
def put(o,*t):
    for a,b in(('梅西','内马尔'),('梅西','C罗'),('C罗','内马尔')): D=o[a]-o[b]; rows.append((*t,a+'-'+b,o[a].mean(),o[b].mean(),D.mean(),D.std(),(D>0).mean()))
for (pn,pops),mn in itertools.product(POPS.items(),(60,100)):
    s=select(d,pops,mn)&~np.isin(d['ids'],list(FO.values())); Z=design(d,pops)
    for sn,use in SETS.items():
        use=list(use)
        if 0 not in use: continue
        P=fit(d['Y'][:,s],d['E'][:,s],Z[s],use); [put(run(P,use,len(pops),t),pn,mn,sn,'t4' if t else '正态') for t in(False,True)]
        if pn=='攻击手' and mn==60 and sn=='全部':
            idx=np.where(s)[0]
            for _ in range(100): q=rng.choice(idx,len(idx)); put(run(fit(d['Y'][:,q],d['E'][:,q],Z[q],use,60),use,1,False,200),pn,mn,'主设定重抽样','正态')
pd.DataFrame(rows,columns='pop mn set tl pair a b d sd p'.split()).to_pickle(f'data/ny_joint_{sp}.pkl'); print(sp,'完成',len(rows))
E
cat > src/55_neymar_reuse.py <<'E'
"""复用原脚本，只换人名和输出路径。用法 {var|out|outfull|intl}"""
import sys,re,pandas as pd,numpy as np; k=sys.argv[1]
def sub(s,*ab):
    for a,b in ab: assert a in s,a; s=s.replace(a,b)
    return s
def caps():
    t=open('data/raw/logs/rsssf_neymar-intlg.html',encoding='cp1252',errors='replace').read(); o=[]
    for l in t.split('\n'):
        m=re.match(r'\s*(\d{1,3})\s+(.*?)\s*(\d{1,2})-\s*(\d{1,2})-(\d\d)\s+(.*)',l)
        if m and int(m[1])==len(o)+1:
            z=m[2].split(); c=re.search(r'\d+-\d+\s*(?:\[\d\])?\s*(.*)$',m[6])[1].strip(); o.append((int(m[1]),int(z[0]) if len(z)==2 else 0,pd.Timestamp(2000+int(m[5]),int(m[4]),int(m[3])),c))
    c=pd.DataFrame(o,columns='cap goals date c'.split()); c['comp']=c.c.map({'World Cup Qualifier':'World Cup Qualifier','World Cup':'World Cup','Copa América':'Copa America','Confederations Cup':'Confederations Cup'}).fillna('International Friendly'); return c
if k=='var':
    s=sub(open('src/08b_var.py').read(),("('Ronaldo',8198)","('Neymar',68290)"),("('Ronaldo','cristiano ronaldo',8198)","('Neymar','neymar',68290)"),("'cristiano ronaldo'","'neymar'"),("tab['Ronaldo']","tab['Neymar']"),("allm=[]","won=won.iloc[:0]; allm=[]"),("data/var_matches.pkl","data/ny_var_matches.pkl"),("output/var.json","output/ny_var.json")); exec(s)
elif k in('out','outfull'):
    m='messitm' if k=='out' else 'messi'; s=sub(open('src/39_output_grid.py').read(),("BD=dict(messi='1987-06-24',ronaldo='1985-02-05')",f"BD=dict({m}='1987-06-24',neymar='1992-02-05')"),("'同在西甲九季':lambda c:c.ssn.between(2009,2017)","'2013/14以后':lambda c:c.ssn.between(2013,2022),'同队六季':lambda c:c.ssn.isin([2013,2014,2015,2016,2021,2022])"),("output/output_grid.json",f"output/ny_{k}.json")); exec(s)
else:
    c=caps(); print('出场',len(c),'进球',c.goals.sum(),c.groupby('comp').agg(n=('cap','size'),g=('goals','sum')).T.to_dict()); assert len(c)==130 and c.goals.sum()==80; c.to_csv('data/ny_caps.csv',index=False)
    s=sub(open('src/09_intl.py').read(),("('ronaldo','Portugal')","('neymar','Brazil')"),("pd.read_csv(f'data/career_{w}.csv',parse_dates=['date'])","pd.read_csv('data/ny_caps.csv' if w=='neymar' else f'data/career_{w}.csv',parse_dates=['date'])"),("output/intl.json","output/ny_intl.json")); exec(s)
    m=pd.read_csv('data/career_messi.csv',parse_dates=['date']); m=m[m.comp.isin(IN)]; gs=pd.read_csv('data/raw/intl/goalscorers.csv',parse_dates=['date'])
    for nm,x,bd,sc in(('梅西',m,'1987-06-24','Lionel Messi'),('内马尔',c,'1992-02-05','Neymar')):
        a=(x.date-pd.Timestamp(bd)).dt.days/365.25; of=x.comp!='International Friendly'; big=x.comp.isin(['World Cup','Copa America']); f=lambda q:(int(q.goals.sum()),len(q),round(q.goals.sum()/max(len(q),1),3)); g=gs[gs.scorer==sc]; print(nm,'全部',f(x),'正式',f(x[of]),'世界杯+美洲杯',f(x[big]),'23-32岁正式',f(x[of&(a>=23)&(a<33)]),'| 正式比赛点球',int(g.penalty.sum()),'/',len(g))
E
cat > src/56_neymar_title.py <<'E'
"""夺冠贡献：杠杆(20/21) + 逐场(22) + 年龄形状(23)，只为内马尔补算；梅西沿用原结果"""
import importlib,sys,re,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); from concurrent.futures import ProcessPoolExecutor; sys.path.insert(0,'src'); L=importlib.import_module('20_league_leverage')
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex: R=[y for x in ex.map(L.season,[('FR1',s,'Paris SG') for s in range(2017,2021)]) for y in x]
    r=pd.DataFrame(R,columns='league season club date opp side lf la gf ga vw vd vl'.split()); r['lev']=r.vw-r.vl; lg0=pd.concat([pd.read_pickle('data/lev_league.pkl'),r],ignore_index=True); lg0.to_pickle('data/ny_lev_league.pkl')
    s=open('src/21_cup_leverage.py').read(); a,b=s.split("for s in range(2004,2021): club('messi'")[0],'# ---------------- 国家队大赛'+s.split('# ---------------- 国家队大赛')[1].split("for y in(2006,2010")[0]; n={}; exec(a+b,n)
    for y in range(2013,2017): n['club']('neymar','Barcelona',y,0,0)
    for y in range(2017,2023): n['club']('neymar','Paris SG',y,0,0)
    for y in(2014,2018,2022,2026): n['nat']('neymar','Brazil','FIFA World Cup',y)
    for y in(2011,2015,2021): n['nat']('neymar','Brazil','Copa América',y)
    cu=pd.DataFrame(n['out'],columns='who date comp stage opp sup lf la V gf ga'.split()); cu.to_pickle('data/ny_lev_cup.pkl'); print(cu.groupby(['comp','stage']).size().to_dict())
    c=pd.read_csv('data/career_neymar.csv',parse_dates=['date']); k=pd.read_csv('data/ny_caps.csv',parse_dates=['date']); k=k[k.comp.isin(['World Cup','Copa America'])]; k=pd.DataFrame(dict(date=k.date,comp=k.comp,ha='N',home='Brazil',away='x',goals=k.goals,assists=0,mins=90,start=True,pens=0,pens_missed=0)); pd.concat([c,k]).to_csv('data/career_neymarall.csv',index=False)
    g=pd.read_csv('data/raw/intl/goalscorers.csv',parse_dates=['date']); g=g[(g.scorer=='Neymar')&(g.own_goal!=True)]; q=k[k.goals>0].date; o=[(('goal'),x,int(t),bool(p)) for x in q for d_,t,p in zip(g.date,g.minute,g.penalty) if abs((d_-x).days)<=1]; print('大赛进球 对上',len(o),'/',int(k.goals.sum())); pd.concat([pd.read_csv('data/ga_neymar.csv'),pd.DataFrame(o,columns=['kind','date','min','pen'])]).to_csv('data/ga_neymarall.csv',index=False)
    t=open('src/22_cwpa.py').read()
    for u,v in(("LV=('messi','ronaldo'); bd=dict(messi=pd.Timestamp('1987-06-24'),ronaldo=pd.Timestamp('1985-02-05'))","LV=('neymarall',); bd=dict(neymarall=pd.Timestamp('1992-02-05'))"),("'data/lev_league.pkl'","'data/ny_lev_league.pkl'"),("cu=pd.read_pickle('data/lev_cup.pkl')","cu=pd.read_pickle('data/ny_lev_cup.pkl'); cu['who']='neymarall'"),("GT=dict(messi='Argentina',ronaldo='Portugal')","GT=dict(neymarall='Brazil')"),("r.to_pickle('data/cwpa.pkl')","r.to_pickle('data/ny_cwpa.pkl')")): assert u in t,u; t=t.replace(u,v)
    exec(t,{'__name__':'x'})
E
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
T0=$(date +%s); for s in week r1 r2; do python3 src/54_neymar_joint.py $s > $S/n54$s.log 2>&1 & done; for k in var out outfull; do python3 src/55_neymar_reuse.py $k > $S/n55$k.log 2>&1 & done; (python3 src/55_neymar_reuse.py intl > $S/n55intl.log 2>&1 && python3 src/56_neymar_title.py > $S/n56.log 2>&1) & wait; echo 用时 $(( $(date +%s)-T0 ))s; shasum -c $S/before.sha 2>&1 | grep -v OK; for f in n54week n54r1 n54r2 n55var n55intl n56; do echo "== $f"; tail -45 $S/$f.log | cut -c1-900; done; tail -3 $S/n55out.log; tail -3 $S/n55outfull.log
