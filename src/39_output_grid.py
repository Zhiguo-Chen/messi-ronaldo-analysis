"""追加 A：个人产出全口径。6 指标 × 5 范围 × 4 时段 + 五大联赛按本队预期进球校正；按赛季整群重抽样"""
import numpy as np,pandas as pd,json,warnings; warnings.filterwarnings('ignore')
BD=dict(messi='1987-06-24',ronaldo='1985-02-05'); LG=['La Liga','Premier League','Serie A','Ligue 1']; NT=['World Cup','World Cup Qualifier','Copa America','Finalissima','UEFA Euros','Euros Qualifier','Nations League','Confederations Cup']; X={}
ml=pd.read_pickle('data/matches.pkl')
for w in BD:
    c=pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']); c['ssn']=np.where(c.date.dt.month>=7,c.date.dt.year,c.date.dt.year-1); c['age']=(c.date-pd.Timestamp(BD[w])).dt.days/365.25; c['m']=c.mins.clip(upper=90)/90; c['ko']=~c.rest.astype(str).str.contains('Group|nan'); lam=np.full(len(c),np.nan); q=pd.read_pickle(f'data/wowy_{w}.pkl')[['date','club']]
    Q=q.merge(pd.concat([ml.assign(club=ml.home,l=ml.xh),ml.assign(club=ml.away,l=ml.xa)])[['date','club','l']],on=['date','club']).drop_duplicates('date').set_index('date').l; isl=c.comp.isin(LG).values
    for i in np.where(isl)[0]:
        for o in(0,1,-1):
            z=c.date.iloc[i]+pd.Timedelta(days=o)
            if z in Q.index: lam[i]=Q.loc[z]; break
    c['lam']=lam*c.m; print(w,'联赛场次',isl.sum(),'缺赔率',int(np.isnan(lam[isl]).sum())); X[w]=c
SC={'五大联赛':lambda c:c.comp.isin(LG),'欧冠':lambda c:c.comp=='Champs League','欧冠淘汰赛':lambda c:(c.comp=='Champs League')&c.ko,'国家队正式比赛':lambda c:c.comp.isin(NT),'合计':lambda c:c.comp.isin(LG+NT+['Champs League'])}
WD={'全生涯':lambda c:c.date.notna(),'23–32岁':lambda c:(c.age>=23)&(c.age<33),'26–35岁':lambda c:(c.age>=26)&(c.age<36),'同在西甲九季':lambda c:c.ssn.between(2009,2017)}
MT={'非点球进球':lambda c:c.goals-c.pens,'非点球进球+助攻':lambda c:c.goals-c.pens+c.assists,'进球':lambda c:c.goals,'进球+助攻':lambda c:c.goals+c.assists,'助攻':lambda c:c.assists,'点球超出预期':lambda c:c.pens-.78*(c.pens+c.pens_missed)}
rng=np.random.default_rng(39); R=[]
def cell(q,num,den):
    e=[]; 
    for w in X: g=pd.DataFrame(dict(s=q[w].ssn,a=num(q[w]),b=den(q[w]))).dropna().groupby('s').sum(); k=rng.integers(0,len(g),(2000,len(g))); a,b=g.a.values,g.b.values; e.append((a.sum()/b.sum(),a[k].sum(1)/b[k].sum(1)))
    d=e[0][1]-e[1][1]; return e[0][0],e[1][0],float((d>0).mean()+.5*(d==0).mean()),*np.percentile(d,[2.5,97.5])
for sn,sf in SC.items():
    for wn,wf in WD.items():
        q={w:c[sf(c)&wf(c)] for w,c in X.items()}; mn=[int(q[w].mins.sum()) for w in X]
        for m,f in MT.items(): 
            if min(mn)<900: R.append((sn,wn,m,'每90分钟',*[np.nan]*5,*mn)); continue
            R.append((sn,wn,m,'每场' if m=='点球超出预期' else '每90分钟',*cell(q,f,(lambda c:c.m*0+1) if m=='点球超出预期' else (lambda c:c.m)),*mn))
            if sn=='五大联赛' and m!='点球超出预期': R.append((sn,wn,m,'除以本队预期进球',*cell(q,lambda c,f=f:f(c).where(c.lam.notna()),lambda c:c.lam),*mn))
R=pd.DataFrame(R,columns='scope win metric den m r p lo hi mm mr'.split()); R.to_json('output/output_grid.json',orient='records',force_ascii=False)
ok=R.dropna(subset=['m']); print('格子',len(R),'样本不足',len(R)-len(ok)); lab=pd.cut(ok.p,[-.01,.05,.1,.25,.75,.9,.95,1],labels=['罗强','罗较强','倾向罗','分不出','倾向梅','梅较强','梅强'],right=False if False else True); print(pd.crosstab(ok.metric,lab)); print(pd.crosstab(ok.scope,lab)); print(pd.crosstab(ok.win,lab)); pd.set_option('display.width',200); print(ok[ok.metric.isin(['非点球进球','非点球进球+助攻','进球','点球超出预期'])].round(3).to_string())
