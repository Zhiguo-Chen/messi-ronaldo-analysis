"""合成逐场夺冠贡献 = 全面影响 A + 关键兑现 C；年龄形状、权重与不确定性"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(2); r=pd.read_pickle('data/cwpa.pkl'); sy=json.load(open('output/synthesis.json')); W0=('messi','ronaldo'); bd=dict(messi=pd.Timestamp('1987-06-24'),ronaldo=pd.Timestamp('1985-02-05')); KAP=.22
CT=np.array([19,22.5,25.5,28.5,31.5,35]); b=[0,21,24,27,30,33,45]; PR=np.array([.15,.75,1.23,1.58,1.27,1.02]); SH={}
for a in W0:
    d=pd.read_pickle(f'data/wowy_{a}.pkl'); d['age']=(d.date-bd[a]).dt.days/365.25; lev={'messi':.218,'ronaldo':.170}[a]; ps=[]
    for i in range(6):
        q=d[(d.age>=b[i])&(d.age<b[i+1])]; G=(q.season.astype(str)+q.club).values; X=q[['s','t','y_ms']].astype(float); X=(X-X.groupby(G).transform('mean')).values; I=np.linalg.pinv(X[:,:2].T@X[:,:2]); c=I@X[:,:2].T@X[:,2]; e=X[:,2]-X[:,:2]@c; v=(I@(X[:,:2].T*e**2)@X[:,:2]@I)[0,0]; p0=PR[i]*lev/PR.mean(); ps.append((c[0]/v+p0/.06**2)/(1/v+1/.06**2))
    ps=np.clip(ps,.01,None); f=lambda ag,ps=np.array(ps):np.where(ag<=36,np.interp(ag,CT,ps),ps[-1]*np.clip(1-(ag-36)*.12,.3,1)); s=d[d.s==1]; SH[a]=(f,float(f(s.age.values).mean())); print(a,'分段影响力(赔率单位)',np.round(ps,3))
r['shape']=0.; 
for a in W0: k=r.who==a; r.loc[k,'shape']=SH[a][0](r.age[k].values)/SH[a][1]
d0,dse=sy['pool'][:2]; mean=.214; lv={'messi':mean+d0/2,'ronaldo':mean-d0/2}; print('δ',lv)
r['A']=r.A1*r['shape']*r.who.map(lv); r['ex']=r.shr*r.exp*r.avg; rho=r.real.sum()/r.ex.sum(); r['C']=KAP*(r.real-rho*r.ex); r['T']=r.A+r.C; print('基准比 ρ',round(rho,3)); r.to_pickle('data/cwpa_final.pkl')
CP=['联赛','欧冠','世界杯','洲际']; r['cg']=r.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'}); t=r.groupby(['who','cg'])[['A','C','T','real']].sum().join(r.groupby(['who','cg']).size().rename('n')); print(t.round(3)); print(r.groupby('who')[['A','C','T']].sum().round(3)); print('每百场',(100*r.groupby('who')['T'].mean()).round(3).to_dict())
# 不确定性
B=20000; mu=rng.normal(mean,.03,B); df=rng.normal(d0,dse,B); kp=rng.uniform(.1,.4,B); g=r.assign(u=r.A1*r['shape'],c=r.real-rho*r.ex).groupby(['who','cg'])[['u','c']].sum(); S={(a,c):g.loc[(a,c),'u']*np.clip(mu+(df/2 if a=='messi' else -df/2),0,None)+kp*g.loc[(a,c),'c'] for a in W0 for c in CP}
O=dict(rows={a:{c:{k:float(v) for k,v in t.loc[(a,c)].items()} for c in CP} for a in W0},rho=float(rho),lv=lv,shape={a:[[float(x),float(SH[a][0](np.array(float(x)))/SH[a][1]*lv[a])] for x in range(18,40)] for a in W0})
for c in CP: O.setdefault('p',{})[c]=float((S['messi',c]>S['ronaldo',c]).mean())
w0=dict(zip(CP,(1,2,3,1.5)))
for nm,w in (('不加权',dict.fromkeys(CP,1)),('预设加权',w0),('只算欧冠',{'欧冠':1}),('只算世界杯',{'世界杯':1})):
    m,q=[sum(w.get(c,0)*S[a,c] for c in CP) for a in W0]; O.setdefault('w',{})[nm]=dict(m=float(m.mean()),r=float(q.mean()),p=float((m>q).mean()),mci=list(np.percentile(m,[2.5,97.5])),rci=list(np.percentile(q,[2.5,97.5]))); print(nm,'梅',m.mean().round(2),np.percentile(m,[2.5,97.5]).round(2),'罗',q.mean().round(2),np.percentile(q,[2.5,97.5]).round(2),'P',(m>q).mean().round(3))
wr=rng.dirichlet(np.ones(4),5000); mm=np.array([t.loc[('messi',c),'T'] for c in CP]);rr=np.array([t.loc[('ronaldo',c),'T'] for c in CP]); O['share']=float(((wr@mm)>(wr@rr)).mean()); print('随机奖杯权重下梅西领先比例',O['share'])
n=r.groupby('who').size(); print('按场均:',{a:round(float(r[r.who==a]['T'].mean()*100),3) for a in W0})
# 敏感性：形状拉平 / 同等影响力
for nm,sh,lvl in (('年龄形状拉平',np.ones(len(r)),lv),('假设两人影响力完全相同',r['shape'].values,dict(messi=mean,ronaldo=mean)),('各自同形状且同影响力',np.ones(len(r)),dict(messi=mean,ronaldo=mean))): x=(r.A1*sh*r.who.map(lvl)+r.C); y=x.groupby(r.who).sum(); print(nm,y.round(2).to_dict(),'世界杯+洲际',x[r.cg.isin(['世界杯','洲际'])].groupby(r.who).sum().round(2).to_dict()); O.setdefault('sens',{})[nm]=y.to_dict()
# 关键兑现：决赛与四强
z=r[r.stage.isin(['决赛','四强'])]; print(z.groupby(['who','comp','stage']).agg(n=('C','size'),k=('k','sum'),C=('C','sum'),real=('real','sum')).round(3))
for a in W0: q=r[r.who==a]; print(a,'最高'); print(q.nlargest(6,'T')[['date','comp','stage','opp','gf','ga','goals','ast','T']].round(3).to_string()); print(q.nsmallest(4,'T')[['date','comp','stage','opp','gf','ga','T']].round(3).to_string())
json.dump(O,open('output/cwpa.json','w'),ensure_ascii=False)
