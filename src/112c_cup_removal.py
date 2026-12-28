"""杯赛：每届从第一场起整届拿掉他，开赛前夺冠概率少多少（一组影响力取值，供后面插值）。两回合用客场进球规则（到 2020/21）。用法 112c messi|ronaldo|neymar"""
import sys,os; OUT=os.environ.get('AUD','data/audit'); src=open('src/21_cup_leverage.py').read(); A=src.split('NX={')[0]; exec(A)   # 只取定义：强度、概率函数
_g=np.arange(9)
def tie2(d,rule):   # 先客后主；d=我方强度−对方
    a1,b1=lam(d-H); a2,b2=lam(d+H); P1=np.outer(poisson.pmf(_g,a1),poisson.pmf(_g,b1)); P2=np.outer(poisson.pmf(_g,a2),poisson.pmf(_g,b2)); F1,A1_=np.meshgrid(_g,_g,indexing='ij'); s=0.
    for i in range(9):
        for j in range(9): F=i+F1; A_=j+A1_; s+=P1[i,j]*(P2*np.where(F>A_,1.,np.where(F<A_,0.,np.where(rule&(i!=A1_),(i>A1_)*1.,.5*(1+np.tanh((d+H)*.35)))))).sum()
    return s
_c={}
def PT(me,r,rule=True):
    k=(round(me,4),r,rule)
    if k not in _c:
        o={'R16':['R16','QF','SF'],'QF':['QF','SF'],'SF':['SF'],'final':[]}.get(r,[]); p=adv1(me-AV['final']) if r!='won' else 1.
        for q_ in o: p*=tie2(me-AV[q_],rule)
        _c[k]=p
    return _c[k]
NX={'R16':'QF','QF':'SF','SF':'final','final':'won'}; Z=pd.read_pickle('data/cwpa_bridge.pkl'); WHO=sys.argv[1]; Z=Z[(Z.who==WHO)&(Z.cg!='联赛')].copy(); G25=np.arange(-12,13)
def EV(V,a,b): return float((pgd(max(a,.05),max(b,.05))*np.interp(G25,K6,V)).sum())
def phi(comp,d0,d1): q=Z[(Z.comp==comp)&Z.date.between(d0-pd.Timedelta(days=2),d1+pd.Timedelta(days=2))]; return q
rows=[];camp=[]; GRID=(0.,.1,.2,.3,.45,.6)
def finish(name,comp,L):
    """L: [(date, stage, lf, la, V_with, f(φ)->V_wo)]，φ=以后每场少掉的净胜球"""
    if not L: return
    q=phi(comp,L[0][0],L[-1][0]); 
    if not len(q): return
    pl={d:(m,dl) for d,m,dl in zip(q.date,q.mins,q.dl)}; get=lambda d:next((v for k,v in pl.items() if abs((k-d).days)<=1),None); dl=float(q.dl.mean()); share=sum(min(get(x[0])[0],90)/90 if get(x[0]) else 0 for x in L)/len(L); ph=dl*share; a=b=0.
    d,sg,lf,la,Vw,fV=L[0]; P=[EV(fV(g*share),lf-.5*g*share,la+.5*g*share) for g in GRID]; camp.append((WHO,name,comp,int(d.year if comp!='欧冠' else (d.year if d.month>=7 else d.year-1)),dl,share,len(L),*P))
def club(who,cl,s):
    k=U[(U.season==s)&((U.h==cl)|(U.a==cl))].sort_values('date'); me=R(cl,s); L=[]
    for rd,z in k.groupby('round',sort=False):
        z=z.sort_values('date')
        if rd.startswith('Group'):
            G=U[(U.season==s)&(U['round']==rd)].sort_values('date').reset_index(drop=True); T=sorted(set(G.h)|set(G.a)); N=1500; un=[(rng.random(N),rng.random(N)) for _ in G.itertuples()]; im=T.index(cl)
            from scipy.stats import poisson as po
            def sims(ph):
                o=[]
                for (u1,u2),x in zip(un,G.itertuples()): a,b=lam(R(x.h,s)-R(x.a,s)+H-(ph if x.h==cl else 0)+(ph if x.a==cl else 0)); o.append((po.ppf(u1,a),po.ppf(u2,b)))
                return o
            sm0=sims(0.); cache={}
            for i,x in enumerate(G.itertuples()):
                if cl not in(x.h,x.a): continue
                sd=1 if x.h==cl else -1; op=x.a if sd==1 else x.h; io=T.index(op)
                def tab(sm,pt,i=i,x=x,sd=sd,io=io):
                    P=np.zeros((N,4))
                    for j,y in enumerate(G.itertuples()):
                        if j==i: continue
                        hg,ag=(np.full(N,y.hg),np.full(N,y.ag)) if y.date<x.date else sm[j]; dd=hg-ag; P[:,T.index(y.h)]+=3*(dd>0)+(dd==0)+dd*.01; P[:,T.index(y.a)]+=3*(dd<0)+(dd==0)-dd*.01
                    def V(gd): B=P.copy(); B[:,im]+=3*(gd>0)+(gd==0)+gd*.01; B[:,io]+=3*(gd<0)+(gd==0)-gd*.01; return ((B>B[:,[im]]).sum(1)<2).mean()*pt
                    return clipv(V)
                sup=R(cl,s)-R(op,s)+sd*H
                def fV(ph,tab=tab): 
                    if round(ph,6) not in cache: cache[round(ph,6)]=sims(ph)
                    return tab(cache[round(ph,6)],PT(me-ph,'R16',s<=2020))
                L.append((x.date,'小组赛',*lam(sup),tab(sm0,PT(me,'R16',s<=2020)),fV))
        else:
            W=list(z.itertuples()); agg=0
            for i,x in enumerate(W):
                sd=1 if x.h==cl else -1; op=x.a if sd==1 else x.h; base=me-R(op,s); sup=base+(0 if rd=='final' or len(W)==1 else sd*H); mg=(x.hg-x.ag)*sd
                if len(W)==2 and i==0: fV=lambda ph,base=base,sd=sd,rd=rd:clipv(lambda gd:adv1(base-ph-sd*H,gd))*PT(me-ph,NX[rd],s<=2020)
                else: fV=lambda ph,A=agg,sup=sup,rd=rd:clipv(lambda gd:float(gd+A>0)+(gd+A==0)*.5*(1+np.tanh(sup*.35)))*PT(me-ph,NX[rd],s<=2020)
                L.append((x.date,{'R16':'十六强','QF':'八强','SF':'四强','final':'决赛'}[rd],*lam(sup),fV(0.),fV)); agg+=mg
    finish(f'{cl} {s}','欧冠',L)
if WHO=='messi': J=[('Barcelona',s) for s in range(2004,2021)]+[('Paris SG',s) for s in(2021,2022)]
elif WHO=='neymar': J=[('Barcelona',s) for s in range(2013,2017)]+[('Paris SG',s) for s in range(2017,2023)]
else: J=[('Man United',s) for s in(*range(2003,2009),2021)]+[('Real Madrid',s) for s in range(2009,2018)]+[('Juventus',s) for s in range(2018,2021)]
for cl,s in J: club(WHO,cl,s)
B_=src.split("# ---------------- 国家队大赛 ----------------")[1].split("def nat(")[0]; exec(B_)
def nat(T,tour,yr):
    k=d[(d.tournament==tour)&(d.date.dt.year==yr)].reset_index(drop=True); ng={('Copa América',2021):4}.get((tour,yr),3); cnt=collections.Counter(); stg=[]
    for x in k.itertuples(): stg.append('G' if cnt[x.home_team]<ng and cnt[x.away_team]<ng else 'K'); cnt[x.home_team]+=1;cnt[x.away_team]+=1
    k['s']=stg; GRP=k[k.s=='G']; KO=k[k.s=='K']; par={}
    def fd(a):
        while par.setdefault(a,a)!=a: a=par[a]
        return a
    for x in GRP.itertuples(): par[fd(x.home_team)]=fd(x.away_team)
    e0={}; [e0.setdefault(a,b) for x in k.itertuples() for a,b in((x.home_team,x.eh),(x.away_team,x.ea))]
    kt=set(KO.home_team)|set(KO.away_team); nt=len(set(k.home_team)|set(k.away_team)); nq={48:32,32:16,24:16,16:8,12:8,10:8}[nt]; NR=int(np.log2(nq)); avg=[np.mean(sorted([e0[a] for a in kt])[-max(nq//2**i,4):]) for i in range(NR)]
    me=e0[T]; pr=lambda r,ph:float(np.prod([adv1(sp(me-avg[i])-ph) for i in range(r,NR)])) if r<NR else 1.
    mine=[a for a in par if fd(a)==fd(T)]; ngp=nt//len(mine); third=(nq-2*ngp)/ngp if tour!='Copa América' or yr!=2021 else None; N=1500; g=GRP[GRP.home_team.isin(mine)].reset_index(drop=True); un=[(rng.random(N),rng.random(N)) for _ in g.itertuples()]; L=[]; cache={}
    from scipy.stats import poisson as po
    def sims(ph): return [tuple(po.ppf(u,l) for u,l in zip(uu,lam(sp(x.ed)-(ph if x.home_team==T else 0)+(ph if x.away_team==T else 0)))) for uu,x in zip(un,g.itertuples())]
    for i,x in enumerate(g.itertuples()):
        if T not in(x.home_team,x.away_team): continue
        sd=1 if x.home_team==T else -1; op=x.away_team if sd==1 else x.home_team; im,io=mine.index(T),mine.index(op)
        def fV(ph,i=i,x=x,im=im,io=io):
            if round(ph,6) not in cache: cache[round(ph,6)]=sims(ph)
            sm=cache[round(ph,6)]; P=np.zeros((N,len(mine)))
            for j,y in enumerate(g.itertuples()):
                if j==i: continue
                hg,ag=(np.full(N,y.home_score),np.full(N,y.away_score)) if y.date<x.date else sm[j]; dd=hg-ag; P[:,mine.index(y.home_team)]+=3*(dd>0)+(dd==0)+dd*.01; P[:,mine.index(y.away_team)]+=3*(dd<0)+(dd==0)-dd*.01
            def V(gd):
                B=P.copy(); B[:,im]+=3*(gd>0)+(gd==0)+gd*.01; B[:,io]+=3*(gd<0)+(gd==0)-gd*.01; rk=(B>B[:,[im]]).sum(1); a=(rk<4)*1. if third is None else (rk<2)+(rk==2)*third*np.clip((B[:,im]-1.5)/2,0,1)*1.3; return np.minimum(a,1).mean()*pr(0,ph)
            return clipv(V)
        sup=sp(x.ed) if sd==1 else -sp(x.ed); L.append((x.date,'小组赛',*lam(sup),fV(0.),fV))
    z=KO[(KO.home_team==T)|(KO.away_team==T)]; NMR={0:'决赛',1:'四强',2:'八强',3:'十六强',4:'三十二强'}; so=pd.read_csv('data/raw/intl/shootouts.csv',parse_dates=['date']); alive=True
    for i,x in enumerate(z.itertuples()):
        sd=1 if x.home_team==T else -1; sup=sp(x.ed)*sd; lost=i>0 and not alive; fV=lambda ph,i=i,lost=lost:clipv(lambda gd:float(gd>0)+(gd==0)*.5)*(0. if lost else pr(i+1,ph)); gd_=(x.home_score-x.away_score)*sd; w=so[(so.date==x.date)&((so.home_team==T)|(so.away_team==T))]; alive=gd_>0 or (gd_==0 and len(w) and w.winner.iloc[0]==T)
        L.append((x.date,'三四名' if lost else NMR[NR-1-i],*lam(sup),fV(0.),fV))
    finish(f'{T} {tour} {yr}',TN[tour],L)
if WHO=='messi':
    for y in(2006,2010,2014,2018,2022,2026): nat('Argentina','FIFA World Cup',y)
    for y in(2007,2011,2015,2016,2019,2021,2024): nat('Argentina','Copa América',y)
elif WHO=='neymar':
    for y in(2014,2018,2022,2026): nat('Brazil','FIFA World Cup',y)
    for y in(2011,2015,2021): nat('Brazil','Copa América',y)
else:
    for y in(2006,2010,2014,2018,2022,2026): nat('Portugal','FIFA World Cup',y)
    for y in(2004,2008,2012,2016,2021,2024): nat('Portugal','UEFA Euro',y)
K=pd.DataFrame(camp,columns=['who','camp','comp','yr','dl','share','n',*[f'p{i}' for i in range(6)]]); K.to_pickle(f'{OUT}/camp_{WHO}.pkl'); print(K.groupby('comp')[['p0','p1','p2','p3','p4','p5']].sum().round(3).to_string())
