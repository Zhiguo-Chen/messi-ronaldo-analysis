"""影响力 δ 与难度联动的总账：同一个 δ 既决定贡献，也决定"没有他"的夺冠概率。多种 δ 来源全部列出"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
r=pd.read_pickle('data/cwpa_final2.pkl'); O=json.load(open('output/cwpa.json')); X=pd.read_pickle('data/pwithout.pkl'); sy=json.load(open('output/synthesis.json')); d0,dse=sy['pool'][:2]; CP=['联赛','欧冠','世界杯','洲际']; N=20000; rng=np.random.default_rng(12)
r['u']=r.A1*r['shape']; r['c']=r.real-O['rho']*r.ex; S=r.groupby(['who','cg','y']).agg(u=('u','sum'),c=('c','sum'),n=('u','size'),sh=('shape','mean')).reset_index()
# 前 8 轮他实际踢了多少（开季赔率里含了他多少）
CB={'Barcelona':'messi','Paris SG':'messi','Real Madrid':'ronaldo','Juventus':'ronaldo','Man United':'ronaldo'}; c=pd.read_pickle('data/club_matches.pkl').sort_values('date'); c['k']=c.groupby(['league','season','club']).cumcount(); c=c[(c.k<8)&c.club.isin(CB)]; l=r[r.cg=='联赛']; mp={(a,pd.Timestamp(d)+pd.Timedelta(days=k)):min(x,90)/90 for a,d,x in zip(l.who,l.date,l.mins) for k in(-1,0,1)}
c['m']=[mp.get((CB[a],d),0.) for a,d in zip(c.club,c.date)]; es=c.groupby(['club','season']).m.mean(); cl_of={}
for (a,y),g in l.groupby(['who','y']): cl_of[a,y]=('Paris SG' if a=='messi' and y>=2021 else 'Barcelona') if a=='messi' else ('Man United' if y<=2008 or y>=2021 else 'Real Madrid' if y<=2017 else 'Juventus')
S['es']=[(es.get((cl_of.get((a,y),''),y),.85) if g in('联赛','欧冠') else .9) for a,g,y in zip(S.who,S.cg,S.y)]
# log p 对 s 的二次平滑
P=X[(X.sh==0)].set_index(['who','cg','y']).p; CF={}
for k,g in X.groupby(['who','cg','y']): g=g.sort_values('sh'); lp=np.log(g.p.clip(lower=2e-4)); CF[k]=np.polyfit(g.sh,lp,2,w=np.sqrt(g.p.clip(lower=1e-3)))
K=[(a,g,y) for a,g,y in zip(S.who,S.cg,S.y)]; mis=[k for k in K if k not in CF]; print('缺',mis); B=np.array([CF.get(k,[0,0,np.log(.01)]) for k in K]); fac=(S.sh*S.es).values; U,C,NN=S.u.values,S.c.values,S.n.values; M=(S.who=='messi').values
WT={'一样重':[1,1,1,1],'金球奖':[1,2.5,3,2.5],'只算欧冠':[0,1,0,0]}; kp=rng.uniform(.1,.4,N); mu=rng.normal(.214,.03,N); df=rng.normal(d0,dse,N)
SRC={'合并估计（主口径）':(mu+df/2,mu-df/2),'只用赔率':(rng.normal(.218,.028,N),rng.normal(.170,.026,N)),'只用真实比分':(rng.normal(.673,.156,N),rng.normal(.121,.150,N)),'假设两人相同':(mu,mu)}; out={}
def tot(dm,dr,w,mode):
    D=np.clip(np.where(M[:,None],dm[None],dr[None]),0,None); s=D*fac[:,None]; lp=np.clip(B[:,[0]]*s**2+B[:,[1]]*s+B[:,[2]],np.log(1e-4),np.log(.995)) if mode=='without' else np.broadcast_to(np.clip(B[:,[2]],np.log(1e-4),np.log(.995)),s.shape) if mode=='with' else None
    b=np.ones_like(s) if lp is None else -np.log2(np.exp(lp)); b=b/((b*NN[:,None]).sum(0)/NN.sum()); q=(U[:,None]*D+kp[None]*C[:,None])*b*S.cg.map(dict(zip(CP,w))).values[:,None]; return q[M].sum(0),q[~M].sum(0)
for sn,(dm,dr) in SRC.items():
    for wn,w in WT.items():
        for mode in('none','with','without'):
            m,q=tot(dm,dr,w,mode); out[f'{sn}|{wn}|{mode}']=[float(m.mean()),float(q.mean()),float((m>q).mean()),*map(float,np.percentile(m-q,[2.5,97.5]))]
t=pd.DataFrame(out,index=['梅','罗','P','lo','hi']).T.round(3); t.index=pd.MultiIndex.from_tuples([tuple(k.split('|')) for k in out]); print(t.to_string())
# 市场对他本人的信任：开季夺冠概率里有多少来自他（赔率口径 δ）
S['pw']=np.exp(B[:,2]); 
for nm,(a,b) in (('赔率',(.218,.170)),('合并',(O['lv']['messi'],O['lv']['ronaldo'])),('真实比分',(.673,.121))): s=np.where(M,a,b)*fac; S['po_'+nm]=np.exp(np.minimum(B[:,0]*s**2+B[:,1]*s+B[:,2],0))
S['club']=[cl_of.get((a,y),'') if g in('联赛','欧冠') else '国家队' for a,g,y in zip(S.who,S.cg,S.y)]; z=S.groupby(['who','cg','club'])[['pw','po_赔率','po_合并','po_真实比分']].mean().round(3); print(z)
v=pd.DataFrame(json.load(open('output/value.json'))['rows']); v['who']=v.who.map({'梅西':'messi','C罗':'ronaldo'}); j=v[v.c=='联赛'].merge(S[S.cg=='联赛'],left_on=['who','s'],right_on=['who','y']); print('身价口径(剔除本人) 对照 没有他的开季概率: r',round(np.corrcoef(j.p,j['po_合并'])[0,1],2)); print(j.groupby(['who','club'])[['p','pf','pw','po_合并']].mean().round(3))
# 随机权重
win=0; W=rng.dirichlet(np.ones(4),4000); g=rng.uniform(0,2,4000); s=np.where(M,O['lv']['messi'],O['lv']['ronaldo'])*fac; b=-np.log2(np.clip(np.exp(np.minimum(B[:,0]*s**2+B[:,1]*s+B[:,2],0)),1e-4,.995)); b/=(b*NN).sum()/NN.sum(); T=(U*np.where(M,O['lv']['messi'],O['lv']['ronaldo'])+.25*C); ci=S.cg.map({k:i for i,k in enumerate(CP)}).values
for i in range(4000): q=T*W[i][ci]*b**g[i]; win+=q[M].sum()>q[~M].sum()
print('随机权重梅西领先',win/4000); S['b']=b*((-np.log2(np.clip(S['po_合并'],1e-4,.995))*NN).sum()/NN.sum()); json.dump(dict(t=out,club=[[*k,*map(float,x)] for k,x in zip(z.index,z.values)],share=win/4000,seasons=[[a,g_,int(y),float(p),float(q),float(bb)] for a,g_,y,p,q,bb in zip(S.who,S.cg,S.y,S.pw,S['po_合并'],b)]),open('output/joint.json','w'),ensure_ascii=False)
