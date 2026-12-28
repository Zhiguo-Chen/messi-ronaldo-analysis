"""个人产出：同联赛同期直接对比、全联赛攻击手百分位、xG 终结与创造、队友依赖、大场面"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(7); out={}
C={w:pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']) for w in ['messi','ronaldo']}
for w,c in C.items():
    c['season']=np.where(c.date.dt.month>=7,c.date.dt.year,c.date.dt.year-1); c['npg']=c.goals-c.pens; c['npga']=c.npg+c.assists; c['ga']=c.goals+c.assists
    bd=pd.Timestamp('1987-06-24') if w=='messi' else pd.Timestamp('1985-02-05'); c['age']=(c.date-bd).dt.days/365.25
    assert (c.npg>=0).all()
    for k in ['Shots','Shots on Target','Successful Dribbles','Key Passes','Big Chances Created','xG','xA','Accurate Throughballs']: c[k]=pd.to_numeric(c[k],errors='coerce')
def boot(a,b,col,B=4000):
    def rate(d): 
        i=rng.integers(0,len(d),(B,len(d))); v=d[col].values.astype(float); m=d.mins.values; return 90*v[i].sum(1)/m[i].sum(1)
    a=a.dropna(subset=[col]);b=b.dropna(subset=[col]); x,y=rate(a),rate(b); pa,pb=90*a[col].sum()/a.mins.sum(),90*b[col].sum()/b.mins.sum()
    return dict(M=pa,R=pb,Mci=list(np.percentile(x,[2.5,97.5])),Rci=list(np.percentile(y,[2.5,97.5])),d=pa-pb,ci=list(np.percentile(x-y,[2.5,97.5])),p=float((x>y).mean()),nM=len(a),nR=len(b))
def show(t,r): print(f"{t:46s} M {r['M']:.3f} R {r['R']:.3f} diff {r['d']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] P={r['p']:.4f} n={r['nM']}/{r['nR']}")
M,R=C['messi'],C['ronaldo']; big=['La Liga','Premier League','Serie A','Ligue 1']
S={'同联赛同期 西甲09/10-17/18':(M[(M.comp=='La Liga')&M.season.between(2009,2017)],R[(R.comp=='La Liga')&R.season.between(2009,2017)]),
 '五大联赛全部':(M[M.comp.isin(big)],R[R.comp.isin(big)]),
 '五大联赛 22-34岁':(M[M.comp.isin(big)&M.age.between(22,34)],R[R.comp.isin(big)&R.age.between(22,34)]),
 '欧冠全部':(M[M.comp=='Champs League'],R[R.comp=='Champs League']),
 '国家队全部':tuple(d[d.comp.isin(['World Cup Qualifier','International Friendly','Copa America','World Cup','Finalissima','Euros Qualifier','UEFA Euros','Nations League','Confederations Cup'])] for d in (M,R))}
for k,(a,b) in S.items():
    out[k]={}
    for c in ['goals','npg','assists','npga']: out[k][c]=boot(a,b,c); show(k+' '+c,out[k][c])
a,b=S['同联赛同期 西甲09/10-17/18']
for c in ['Shots','Key Passes','Big Chances Created','Successful Dribbles','Accurate Throughballs']: out['同联赛同期 西甲09/10-17/18'][c]=boot(a,b,c); show('西甲同期 '+c,out['同联赛同期 西甲09/10-17/18'][c])
# 大场面
print(M[M.comp=='Champs League'].rest.value_counts().to_dict())
KO=lambda d:d[(d.comp=='Champs League')&~d.rest.astype(str).str.contains('Group|nan')]
LA=lambda d:d[(d.comp=='Champs League')&d.rest.astype(str).str.contains('QF|SF|^F|Final')&~d.rest.astype(str).str.contains('Play')]
TK=lambda d:d[d.comp.isin(['World Cup','UEFA Euros','Copa America'])&~d.rest.astype(str).str.contains('Group|nan')]
FN=lambda d:d[d.rest.astype(str).str.contains(r'^F(?:/|$)|^Final')]
FI=lambda d:d[d.rest.astype(str).str.contains(r'^F(?:/|$)|^Final')&~d.comp.str.contains('Super|Shield|Campeones|Troph')]
WK=lambda d:d[(d.comp=='World Cup')&~d.rest.astype(str).str.contains('Group|nan')]
for n,f in [('欧冠淘汰赛',KO),('欧冠八强后',LA),('大赛淘汰赛(世界杯/欧洲杯/美洲杯)',TK),('世界杯淘汰赛',WK),('所有决赛',FN),('决赛(不含超级杯类)',FI)]:
    x,y=f(M),f(R); out[n]={}
    for c in ['goals','npg','npga']: out[n][c]=boot(x,y,c); show(n+' '+c,out[n][c])
    print('    M:',len(x),'场',x.goals.sum(),'球',x.assists.sum(),'助; R:',len(y),'场',y.goals.sum(),'球',y.assists.sum(),'助')
# 国家队按赛季表
for w,c in C.items():
    t=c[c.comp.isin(big)|c.comp.isin(['MLS','Saudi Pro League'])].copy(); t['ageb']=np.floor(t.age).astype(int); q=t.groupby('ageb')[['npga','npg','mins','goals']].sum(); q['npga90']=90*q.npga/q.mins; q['npg90']=90*q.npg/q.mins; out[f'age_{w}']={int(k):[round(v.npga90,3),round(v.npg90,3),int(v.mins)] for k,v in q.iterrows()}
    s=c[c.comp.isin(big)].groupby('season')[['goals','npg','assists','mins']].sum(); print(w,(90*(s.npg+s.assists)/s.mins).round(2).to_dict())
json.dump(out,open('output/production.json','w'),ensure_ascii=False,default=float)
