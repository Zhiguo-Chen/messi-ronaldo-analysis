"""只读已有结果，补算讲解用的细节，写到 公开汇报/制作/数据.json。不写 data/ 和 output/。在项目根目录运行。"""
import sys,os,json,re,glob; sys.dont_write_bytecode=True; sys.path.insert(0,'src')
import numpy as np,pandas as pd; from importlib import import_module; from scipy.stats import poisson,skellam
from bridge_lib import *; A=import_module('93_audit_fit'); MF=import_module('67_bridge_focal'); T=MF.T; AU='data/audit'; J=lambda f:json.load(open(f)); O={}; rng=np.random.default_rng(1)
full=pd.read_pickle(f'{AU}/fit_full.pkl'); D=SETS['D']; nz=len(D); o=full['主版本']; tr=list(range(2014,2025)); fi=[IX[p] for p in FOC]; NM=['梅西','C罗','内马尔']; W=full['W']
# 1 能力从哪里来：个人数据按主题合计
FI={t:MF.feats_in(t,tr,'D') for t in tr}; Zb=np.array([(W[:,j]/W[:,j].sum())@np.array([FI[t][fi[j]] for t in tr]) for j in range(3)]); con=.5*Zb*o['beta']; TH={**{k:[D.index(x) for x in v] for k,v in A.TH.items()},'位置和年龄':list(range(nz,con.shape[1]))}
O['theme']={n:{**{k:float(con[j,v].sum()) for k,v in TH.items()},'看不见的部分':float(o['r'][j]),'造机会':float(o['m'][j]),'把握机会':float(full['fin'][0][j])} for j,n in enumerate(NM)}; O['std']={n:{d:float(Zb[j,i]) for i,d in enumerate(D)} for j,n in enumerate(NM)}
# 2 把握机会怎么算
q=Z0[Z0.tm.isin(FOC)&Z0.npxg.notna()].copy(); q['x']=q.npxg*q.season.map(T.FAC); O['fin']={}
for p,n in zip(FOC,NM): z=q[q.tm==p]; G,X=float(z.npg.sum()),float(z.x.sum()); m=float(z.umin.sum()); O['fin'][n]=dict(进球=G,xG=X,分钟=m,每90xG=X/m*90,收缩后=(G+120)/(X+120)-1,把握=((G+120)/(X+120)-1)*X/m*90)
# 3 全体外场球员的分布（创造＋把握）
f,_=T.fin(tr,120); u=Z0[Z0.npxg.notna()&(Z0.umin>0)]; i=u.tm.map(IX); k=i.notna(); u,i=u[k],i[k].astype(int).values; num=np.bincount(i,u.npxg.values*u.season.map(T.FAC).values,len(PID)); den=np.bincount(i,u.umin.values,len(PID)); fv=np.nan_to_num(f.reindex(PID).values)*num/np.maximum(den,1)*90
mn=Z0[Z0.season.isin(tr)].pivot_table(index='season',columns='tm',values='tmin',aggfunc='sum').reindex(index=tr,columns=PID).fillna(0).values; tot=mn.sum(0); al=sum(mn[a]*o['all'][t] for a,t in enumerate(tr))/np.maximum(tot,1)+fv; el=(tot>=5400)&(GV!='GK'); att=el&np.isin(GV,['AM','CF']); name=Z0.drop_duplicates('tm',keep='last').set_index('tm').name
ed=np.arange(-.225,.376,.025); O['dist']=dict(edges=ed.round(3).tolist(),全部=np.histogram(al[el],ed)[0].tolist(),攻击手=np.histogram(al[att],ed)[0].tolist(),n=int(el.sum()),n攻=int(att.sum()),均值=float(al[el].mean()),标准差=float(al[el].std()),超过={n:int((al[el]>al[j]).sum())+1 for n,j in zip(NM,fi)},值={n:float(al[j]) for n,j in zip(NM,fi)},前十五=[(str(name.get(PID[j],'?')),round(float(al[j]),3)) for j in np.where(el)[0][np.argsort(-al[el])][:15]])
# 4 正式考试：逐季、安慰剂、分档
ex={s:pd.read_pickle(f'data/br_exam_{s}.pkl') for s in range(2020,2025)}; pl={s:pd.read_pickle(f'data/br_pl_{s}.pkl') for s in range(2020,2025)}; st=lambda x,y:(float(x@y/(x@x)),float(x@y/np.sqrt((x@x)*(y@y)))); O['exam']={str(s):dict(斜率=st(*ex[s]['D'][:2])[0],相关=st(*ex[s]['D'][:2])[1],n=len(ex[s]['D'][0])) for s in ex}
x=np.concatenate([ex[s]['D'][0] for s in ex]); y=np.concatenate([ex[s]['D'][1] for s in ex]); g=np.concatenate([np.asarray(ex[s]['D'][2])+s*1e6*0 for s in ex]); b=pd.qcut(x,10,labels=False); O['examdec']=[[float(x[b==j].mean()),float(y[b==j].mean()),float(y[b==j].std()/np.sqrt((b==j).sum()))] for j in range(10)]; O['examall']=st(x,y)
cc=lambda f_:st(np.concatenate([f_(pl[s])[0] for s in pl]),np.concatenate([f_(pl[s])[1] for s in pl]))[1]; O['placebo']=dict(个人数据=cc(lambda d:d['真'][0]),位置和年龄=cc(lambda d:d['真'][1]),训练时打乱=[cc(lambda d,r=r:d['乱'][r][0]) for r in range(6)],训练和考试都打乱=[cc(lambda d,r=r:d['乱'][r][2]) for r in range(6)])
O['tier']={}
for nm_ in('前10%','前5%','前2%','前1%'):
    d=[pd.read_pickle(f'data/br_top_{s}.pkl')[nm_] for s in range(2020,2025)]; a_,b_,c_,h_=[np.concatenate([z[k] for z in d]) for k in range(4)]; S=(a_@c_)/(a_@a_); P=(a_@b_)/(a_@a_); uu,ii=np.unique(h_,return_inverse=True); B=[]
    for _ in range(2000): w=np.bincount(rng.integers(0,len(uu),len(uu)),minlength=len(uu))[ii]; B.append((w*a_@c_)/(w*a_@b_))
    O['tier'][nm_]=dict(比=float(S/P),区间=np.percentile(B,[2.5,97.5]).tolist(),人次=int(sum(z[4] for z in d)))
# 5 跨联赛考试分组
c=pd.read_pickle(f'{AU}/league.pkl')['g']; c=c.assign(q=pd.qcut(c.x_主,8,labels=False)); O['cross']=[[float(z.x_主.mean()),float(z.y.mean()),float(z.y.std()/np.sqrt(len(z))),int(len(z)),float((z.y>0).mean()),float((z.y<0).mean())] for _,z in c.groupby('q')]; O['crossn']=len(c); O['crossby']=c.groupby('season').size().to_dict()
# 6 顶尖攻击手缺阵：模型和临场赔率，分五档
s=pd.read_pickle(f'{AU}/close_stars.pkl'); print('k 种类',s.k.value_counts().to_dict()); R=[]
for lab,kk in(('确定缺阵',['已知']),('全部没首发',['已知','替补席','其他'])):
    z=s[s.k.isin(['首发']+kk)].copy(); gb=[z.p,z.s,z.c]; z['S']=(z.k=='首发')*1.; z['S']-=z.S.groupby(gb).transform('mean')
    for v in('ms','a','gd'): z['d'+v]=z[v]-z[v].groupby(gb).transform('mean')
    r=z.groupby('p').apply(lambda q:pd.Series(dict(ss=(q.S**2).sum(),b=(q.S*q.dms).sum(),m=(q.S*q.da.fillna(0)).sum(),n=(q.k!='首发').sum())),include_groups=False); r=r[r.ss>0]; r['x']=r.m/r.ss; r=r.sort_values('x'); r['q']=np.minimum((r.ss.cumsum()/r.ss.sum()*5).astype(int),4); R.append([lab,[[float(q.m.sum()/q.ss.sum()),float(q.b.sum()/q.ss.sum()),int(len(q)),int(q.n.sum())] for _,q in r.groupby('q')]])
O['starq']=R; O['m3']=J(f'{AU}/close_m3.json')
# 7 校准
O['cal']=dict(临场=J(f'{AU}/close_calib_clo.json'),早期=J(f'{AU}/ext2_calib.json'))
# 8 比赛分量实例和两人的分布
nl=pd.concat([pd.read_pickle(f'{AU}/nl_{i}.pkl') for i in range(3)]); L=pd.read_pickle('data/lev_league.pkl').merge(nl,on=['league','club','season','date']); gx=lambda cl,d:L[(L.club==cl)&(L.date.dt.strftime('%Y-%m-%d')==d)].iloc[0]; O['weight']=[[cl,d,z.opp,z.side,int(z.gf),int(z.ga),float(z.nw),float(z.nd),float(z.nl)] for cl,d in(('Barcelona','2017-04-23'),('Real Madrid','2012-04-21'),('Barcelona','2014-05-17'),('Barcelona','2012-09-02'),('Real Madrid','2017-04-23'),('Juventus','2020-07-26')) for z in[gx(cl,d)] if len(L[(L.club==cl)&(L.date.dt.strftime('%Y-%m-%d')==d)])]
m=pd.read_pickle(f'{AU}/match_fix.pkl'); O['levsum']=m.groupby(['who','comp']).lev.agg(['sum','size']).reset_index().values.tolist(); mm=m[m.comp=='联赛']; O['levq']=mm.groupby('who').lev.describe().round(4).to_dict()
# 9 记分最高的进球和助攻
X=pd.read_pickle(f'{AU}/ledger2.pkl')['x']; X['cr']=X.g*np.where(X.kind!='goal',.25,np.where(X.pen.astype(bool),1,1-.25*X.pa)); O['topcr']={w:[[str(z.date.date()),z.comp,str(z.stage),str(z.opp),int(z.t),z.kind,bool(z.pen),float(z.d0),float(z.g),float(z.cr),float(z.pa)] for z in X[X.who==w].sort_values('cr',ascending=False).head(12).itertuples()] for w in('messi','ronaldo')}; O['ev']={w:dict(条数=int((X.who==w).sum()),进球=int(((X.who==w)&(X.kind=='goal')).sum()),助攻=int(((X.who==w)&(X.kind!='goal')).sum()),点球=int(((X.who==w)&X.pen.astype(bool)).sum()),合计=float(X.cr[X.who==w].sum()),进球均值=float(X.g[(X.who==w)&(X.kind=='goal')].mean()),零头=float((X.g[(X.who==w)]<.001).mean())) for w in('messi','ronaldo')}; O['byseason']={w:X[X.who==w].groupby('season').cr.sum().round(3).to_dict() for w in('messi','ronaldo')}
z=X[X.kind=='goal'].copy(); O['cheap']={w:[float(z.g[(z.who==w)].sort_values(ascending=False).head(int(.2*(z.who==w).sum())).sum()/z.g[z.who==w].sum())] for w in('messi','ronaldo')}
# 10 168 种记法
P=J(f'{AU}/ledger_page.json'); S0=P['ss']; TT={w:np.array(P['t'][w]) for w in P['t']}; ID={w:rng.integers(0,len(S0[w]),(6000,len(S0[w]))) for w in S0}; WT={'每座一样重':(1,1,1,1),'欧冠2 世界杯3':(1,2,3,1),'欧冠2.5 世界杯3 洲际2.5':(1,2.5,3,2.5),'只算俱乐部':(1,1,0,0),'不算世界杯':(1,1,0,1),'欧冠3 其余1':(1,3,1,1)}; G=[]
for a in(0,.1,.2,.25,.33,.4,.5):
    for p in(1,.5,.22,0):
        for n,wt in WT.items(): v={w:sum(k*(TT[w][i][0]-a*TT[w][i][1]+p*TT[w][i][2]+a*TT[w][i][3]) for i,k in enumerate(wt)) for w in TT}; a1,c1=[v[w][ID[w]].sum(1) for w in('messi','ronaldo')]; G.append([a,p,n,round(float(v['messi'].sum()),2),round(float(v['ronaldo'].sum()),2),round(float((a1>c1).mean()),3)])
O['grid']=G; O['ledger']=P; O['pens']=J(f'{AU}/ledger_pens.json')
# 11 夺冠概率五档
C=pd.concat([pd.read_pickle(f'{AU}/camp_{w}.pkl') for w in('messi','ronaldo')]+[pd.read_pickle(f'{AU}/lgr_{i}.pkl') for i in range(3)],ignore_index=True); C=C[C.who!='neymar'].copy(); src=open('src/117_expected_titles.py',encoding='utf8').read(); exec(src[src.index('LG={'):src.index("C['won']")]); C['won']=[((w,y_) in LG) if c_=='联赛' else ((w,y_) in CL) if c_=='欧冠' else ((w,c_,y_) in NT) for w,c_,y_ in zip(C.who,C.comp,C.yr)]; bb=pd.cut(C.p0,[0,.1,.25,.45,.65,1]); O['bins']=[[str(k),int(len(q)),float(q.p0.sum()),int(q.won.sum()),float(q.p0.mean()),float(np.sqrt((q.p0*(1-q.p0)).sum()))] for k,q in C.groupby(bb)]; O['expected']=J(f'{AU}/expected.json')
O['season_ex']=[[z.who,z.comp,int(z.yr),z.camp,float(z.dl),float(z.share),float(z.p0),*[float(getattr(z,f'p{i}')) for i in range(1,6)],bool(z.won)] for z in C[C.comp=='联赛'].sort_values(['who','yr']).itertuples()]
# 12 0.15 个净胜球值几分：用真实联赛的赔率换算
M=pd.read_pickle('data/matches.pkl'); M=M.dropna(subset=['xh','xa']); mu=M.xh-M.xa; to=M.xh+M.xa; pt=lambda s_,t_:3*(1-skellam.cdf(0,np.maximum((t_+s_)/2,.05),np.maximum((t_-s_)/2,.05)))+skellam.pmf(0,np.maximum((t_+s_)/2,.05),np.maximum((t_-s_)/2,.05)); O['pts']={str(b_):[float(38*(pt(np.r_[b_+.35,b_-.35]+d,2.9)-pt(np.r_[b_+.35,b_-.35],2.9)).mean()) for d in(.05,.10,.153,.304,.151)] for b_ in(0.,.5,1.,1.5,2.)}
# 13 其他原始结果原样带上
for k,v in(('audit','output/audit.json'),('pooled',f'{AU}/pooled.json'),('closing',f'{AU}/closing.json'),('final',f'{AU}/final_titles.json'),('odds',f'{AU}/odds_pricing.json'),('after',f'{AU}/after_europe.json'),('ext2',f'{AU}/ext2.json'),('ext4',f'{AU}/ext_m4.json'),('examj','output/bridge_exam.json'),('since2012',f'{AU}/since2012.json'),('age',f'{AU}/age_same.json'),('blind',f'{AU}/blind/results.json')): O[k]=J(v)
sen=pd.read_csv('output/bridge_sens.csv'); O['sens']=[[r_['设定'],float(r_['含把握']),float(r_['P含'])] for _,r_ in sen.iterrows()]
json.dump(O,open('公开汇报/制作/数据.json','w'),ensure_ascii=False,default=float)
for k in('theme','fin','exam','examdec','examall','placebo','tier','cross','crossby','starq','weight','levsum','ev','cheap','bins','pts','sens'): print('##',k,json.dumps(O[k],ensure_ascii=False,default=float)[:1900])
print('dist',{k:v for k,v in O['dist'].items()}); [print(w,*r_) for w in O['topcr'] for r_ in O['topcr'][w][:9]]; print('记法',len(G),min(r_[5] for r_ in G),max(r_[5] for r_ in G)); [print(r_) for r_ in O['season_ex']]
