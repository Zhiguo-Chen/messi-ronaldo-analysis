"""对手强弱与比赛分量（探索性）。80 inter：影响力是否随对手变化；80 rel：个人“遇强更强”能否重复；80 two：两人按对手分档、按夺冠杠杆加权"""
import sys,json; import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); k=sys.argv[1]; LG=['ES1','GB1','IT1','L1','FR1']
if k=='inter':
    sys.path.insert(0,'src'); from bridge_lib import *; X_=[];Y_=[];Q_=[];G_=[]
    for s in range(2018,2025):
        F=Fit(list(range(2014,s)),'D',False); d=.5*F.delta(F.solve(200,1000),s); m=(C0.season==s).values; x,y=resid(LX[m]@d,m)[:,0],resid(C0.xgd[m].values.astype(float),m)[:,0]; o=C0.os[m].values; o=(o-o.mean())/o.std(); X_.append(x);Y_.append(y);Q_.append(o);G_.append((C0.cid[m]*10000+s).values)
    x,y,o,g=map(np.concatenate,(X_,Y_,Q_,G_)); A_=np.c_[x,x*o]; u,ix=np.unique(g,return_inverse=True); rng=np.random.default_rng(80); XX=np.zeros((len(u),2,2)); XY=np.zeros((len(u),2)); np.add.at(XX,ix,A_[:,:,None]*A_[:,None,:]); np.add.at(XY,ix,A_*y[:,None]); b=np.linalg.solve(XX.sum(0),XY.sum(0)); bs=[]
    for _ in range(2000): w=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)); bs.append(np.linalg.solve(np.tensordot(w,XX,1),w@XY))
    print('影响力斜率',round(b[0],3),'对手每强 1 个标准差，斜率变化',round(b[1],3),np.percentile(np.array(bs)[:,1],[2.5,97.5]).round(3)); q=np.quantile(o,[1/3,2/3])
    for n,z in(('弱对手',o<=q[0]),('中',(o>q[0])&(o<=q[1])),('强对手',o>q[1])): print('  ',n,'斜率',round(x[z]@y[z]/(x[z]@x[z]),2),'±',round(np.sqrt((y[z]**2).mean()/(x[z]@x[z])),2))
elif k=='rel':
    m=pd.read_pickle('data/matches.pkl').dropna(subset=['game_id','xh']); a=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','player_club_id','goals','assists','minutes_played']); a=a.merge(m[['game_id','season','hid','aid','xh','xa']],on='game_id'); a['h']=a.player_club_id==a.hid; a['lf']=np.where(a.h,a.xh,a.xa); a['la']=np.where(a.h,a.xa,a.xh); a['sup']=a.lf-a.la; a['e']=a.lf*a.minutes_played/90; a['ga']=a.goals+a.assists; P=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','position']).set_index('player_id').position; a=a[a.player_id.map(P)=='Attack']; a=a[a.minutes_played>0]
    # 每人以自己的比赛难度中位数分强弱
    a['hard']=a['sup']<a.groupby('player_id')['sup'].transform('median'); a['half']=a.season%2; t=a.groupby(['player_id','half','hard'])[['ga','e','minutes_played']].sum().unstack([1,2]); ok=(t['minutes_played']>=1500).all(axis=1); t=t[ok]; r=lambda h:(t['ga'][h][True]/t['e'][h][True])/(t['ga'][h][False]/t['e'][h][False]).replace(0,np.nan); x,y=np.log(r(0).replace(0,np.nan)),np.log(r(1).replace(0,np.nan)); z=x.notna()&y.notna(); print('攻击手',int(z.sum()),'“遇强更强”单双数赛季相关',round(np.corrcoef(x[z],y[z])[0,1],3),'±',round(1/np.sqrt(z.sum()),3)); tot=a.groupby('hard')[['ga','e']].sum(); print('一般攻击手 占本队预期进球 难/易',(tot.ga/tot.e).round(3).to_dict())
else:
    Z=pd.read_pickle('data/cwpa_bridge.pkl'); Z=Z[(Z.who!='neymar')&(Z.mins>0)].copy(); Z['sup']=Z.lf-Z.la; q=np.quantile(Z['sup'],[1/3,2/3]); Z['tier']=np.select([Z['sup']<=q[0],Z['sup']<=q[1]],['强敌','中等'],'弱旅'); Z['m']=Z.mins/90; Z['np']=Z.goals-Z.pens; Z['ga']=Z.np+Z.ast; Z['e']=Z.lf*Z.m; rng=np.random.default_rng(8); O={}; print('分档线（本队净胜球优势）',q.round(2))
    def c(f,num,den,w):
        e=[]
        for p in('messi','ronaldo'): v=f[f.who==p]; g=pd.DataFrame(dict(s=v.ss,a=v[num]*w(v),b=v[den]*w(v))).groupby('s').sum(); i=rng.integers(0,len(g),(4000,len(g))); e.append((g.a.sum()/g.b.sum(),g.a.values[i].sum(1)/g.b.values[i].sum(1)))
        return round(e[0][0],3),round(e[1][0],3),round(float((e[0][1]>e[1][1]).mean()),3)
    one=lambda v:1.; lev=lambda v:v.A1.clip(lower=0)
    for n,f in(('强敌',Z[Z.tier=='强敌']),('中等',Z[Z.tier=='中等']),('弱旅',Z[Z.tier=='弱旅']),('全部',Z)):
        for mt,l in(('ga','非点球进球+助攻'),('np','非点球进球'),('goals','进球')):
            O[f'{n}|{l}']=dict(每90=c(f,mt,'m',one),占本队预期=c(f,mt,'e',one)); print(n,(f.who=='messi').sum(),(f.who=='ronaldo').sum(),l,O[f'{n}|{l}'])
    print('--- 按夺冠杠杆加权（越关乎冠军，分量越大）')
    for mt,l in(('ga','非点球进球+助攻'),('np','非点球进球'),('goals','进球')): O[f'加权|{l}']=dict(每90=c(Z,mt,'m',lev),占本队预期=c(Z,mt,'e',lev)); print(l,O[f'加权|{l}'])
    print(Z.groupby(['who','tier']).A1.agg(['mean','sum']).round(3).to_string()); g=Z.groupby('who').apply(lambda v:pd.Series(dict(等权=np.average(v.dl,weights=v.m),按杠杆=np.average(v.dl,weights=v.A1.clip(lower=0))))); print('影响力 等权 vs 按杠杆加权\n',g.round(3)); O['delta']=g.to_dict(); json.dump(O,open('output/opponent.json','w'),ensure_ascii=False,default=float)
