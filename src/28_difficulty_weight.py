"""用冠军难度给逐场夺冠贡献加权：w = log2(1/p0)/平均值。多种奖杯权重 × 难度权重"""
import pandas as pd,numpy as np,json
r=pd.read_pickle('data/cwpa_final.pkl'); 
A=pd.read_pickle('data/difficulty_all.pkl'); O=json.load(open('output/cwpa.json')); rng=np.random.default_rng(8); sy=json.load(open('output/synthesis.json')); d0,dse=sy['pool'][:2]
r=r; nm={'梅西':'messi','C罗':'ronaldo'}
# 难度 = 开季时市场(赔率/评分)给球队的夺冠概率，扣掉他本人的平均影响；看得见钱，也不把他自己算进"球队底子"
r['cg']=r.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'}); r['y']=np.where(r.cg.isin(['世界杯','洲际']),r.date.dt.year,r.season); r['bits']=np.nan; r=r.sort_values('date')
from scipy.stats import skellam
def ev0(x): k=np.arange(-12,13); V=np.r_[[x.vl]*6,x.vd,[x.vw]*6] if hasattr(x,'vl') else np.asarray(x.V,float); return float((skellam.pmf(k,x.lf,x.la)*V[np.clip(k,-6,6)+6]).sum())
lg=pd.read_pickle('data/lev_league.pkl').sort_values('date'); cu=pd.read_pickle('data/lev_cup.pkl').sort_values('date'); OW={'Barcelona':'messi','Paris SG':'messi','Real Madrid':'ronaldo','Juventus':'ronaldo','Man United':'ronaldo'}; ST={}
for (c,s_),g in lg.groupby(['club','season']): ST[OW[c],'联赛',int(s_)]=(ev0(next(g.itertuples())),c)
cu['cg']=cu.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'}); cu['y']=np.where(cu.cg=='欧冠',np.where(cu.date.dt.month>=7,cu.date.dt.year,cu.date.dt.year-1),cu.date.dt.year)
clubof={(a,y):c for (a,cg,y),(p,c) in ST.items()}
for (a,cg,y),g in cu.groupby(['who','cg','y']): ST[a,cg,int(y)]=(ev0(next(g.itertuples())),clubof.get((a,int(y)),'') if cg=='欧冠' else 'NT')
AS=r.groupby(['who','cg','y']).A.sum(); mA={}
for k,(p,c) in ST.items(): mA.setdefault((k[0],k[1],c),[]).append(float(AS.get(k,0)))
PW={k:max(p-np.mean(mA[k[0],k[1],c]),.25*p) for k,(p,c) in ST.items()}; B={k:-np.log2(max(p,1e-4)) for k,p in PW.items()}
O['pw']=[[*k,ST[k][0],PW[k]] for k in sorted(PW,key=str)]; hist=A[A.who.isin(nm)]
print('市场口径: 夺冠赛季的平均概率',{(w,c):round(2**-np.mean([B[nm[w],c,int(s)] for s in g.s if (nm[w],c,int(s)) in B]),3) for (w,c),g in hist[hist.win==1].groupby(['who','comp'])})
print('市场口径: 总体',{w:(len(g),round(2**-np.mean([B[nm[w],c,int(s)] for c,s in zip(g.comp,g.s) if (nm[w],c,int(s)) in B]),3)) for w,g in hist[hist.win==1].groupby('who')})
r['bits']=[B.get((a,c,y),np.nan) for a,c,y in zip(r.who,r.cg,r.y)]; print('缺难度的比赛',r.bits.isna().sum(),r[r.bits.isna()].groupby(['who','comp','y']).size().to_dict()); r['bits']=r.bits.fillna(r.groupby(['who','cg']).bits.transform('mean'))
print('各赛事平均难度',r.groupby(['who','cg']).bits.mean().round(2).to_dict()); r['wd']=r.bits/r.bits.mean(); lv=O['lv']; N=20000; mu=rng.normal(.214,.03,N); df=rng.normal(d0,dse,N); kp=rng.uniform(.1,.4,N); CP=['联赛','欧冠','世界杯','洲际']; W0=dict(zip(CP,(1,2.5,3,2.5))); out={}
for lab,w in (('不加权',dict.fromkeys(CP,1)),('金球奖权重',W0),('稀缺度权重',dict(zip(CP,(1,4,18,14)))),('只算欧冠',dict(zip(CP,(0,1,0,0))))):
    for dn,dw in (('',np.ones(len(r))),('+难度',r.wd.values)):
        W=r.cg.map(w).values*dw; q={}
        for a,s in(('messi',1),('ronaldo',-1)): k=(r.who==a).values; u=(r.A1*r['shape']*W)[k].sum(); c=((r.real-O['rho']*r.ex)*W)[k].sum(); q[a]=np.clip(mu+s*df/2,0,None)*u+kp*c
        m,n=q['messi'],q['ronaldo']; out[lab+dn]=dict(m=float(m.mean()),r=float(n.mean()),p=float((m>n).mean()),ratio=float(m.mean()/n.mean()),pg=[float(m.mean()/813*100),float(n.mean()/866*100)]); print(lab+dn,{k:np.round(v,3) for k,v in out[lab+dn].items()})
# 随机奖杯权重 × 随机难度指数(0=不看难度, 1=按比特, 2=更看重难度)
win=[];cel=r.groupby(['who','cg'])
for _ in range(3000): w=dict(zip(CP,rng.dirichlet(np.ones(4)))); g=rng.uniform(0,2); t=(r['T']*r.cg.map(w)*r.wd**g).groupby(r.who).sum(); win.append(t.messi>t.ronaldo)
O['share_diff']=float(np.mean(win)); print('随机奖杯权重×随机难度指数 梅西领先',O['share_diff']); O['dw']=out
# 哪种情况下 C罗 反超：只算欧冠时
for g in (0,1,2): t=(r['T']*(r.cg=='欧冠')*r.wd**g).groupby(r.who).sum(); print('只算欧冠 难度指数',g,t.round(3).to_dict())
O['cl_g']=[(lambda t:[float(t.messi),float(t.ronaldo)])((r['T']*(r.cg=='欧冠')*r.wd**g).groupby(r.who).sum()) for g in(0,1,2)]
r['club']=r.y; t=r.groupby(['who','cg','y']).agg(T=('T','sum'),A=('A','sum'),bits=('bits','mean')).reset_index(); O['seasons']=t.to_dict('records'); r.to_pickle('data/cwpa_final2.pkl')
top={a:r[r.who==a].nlargest(12,'T')[['date','comp','stage','opp','gf','ga','goals','ast','T','real','lev']].assign(date=lambda d:d.date.dt.strftime('%Y-%m-%d')).to_dict('records') for a in nm.values()}; O['top']=top
z=r[['who','date','comp','stage','opp','gf','ga','goals','ast','mins','T','A','C','lev']].copy(); z['date']=z.date.dt.strftime('%Y-%m-%d'); O['all']=[[('m' if x.who=='messi' else 'r'),x.date,x.comp,x.stage,x.opp,int(x.gf),int(x.ga),int(x.goals),int(x.ast),int(x.mins),round(x.T*100,2),round(x.A*100,2),round(x.C*100,2),round(x.lev*100,1)] for x in z.rename(columns={'T':'T'}).itertuples()]
json.dump(O,open('output/cwpa.json','w'),ensure_ascii=False,default=float)
