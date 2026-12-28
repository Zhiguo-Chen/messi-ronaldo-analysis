"""D8 各种测量之间有多重叠：在其他攻击手身上算相关矩阵和有效独立维度"""
import sys,os; sys.path.insert(0,'src'); from bridge_lib import *; OUT=os.environ.get('AUD','data/audit'); full=pd.read_pickle(f'{OUT}/fit_full.pkl')['主版本']; yrs=list(range(2014,2025)); q=Z0[Z0.season.isin(yrs)].copy(); from importlib import import_module; T=import_module('64_bridge_tune')
a=q.groupby('tm').agg(tmin=('tmin','sum'),umin=('umin','sum'),goals=('goals','sum'),assists=('assists','sum'),npxg=('npxg','sum'),npg=('npg','sum'),xa=('xa','sum'),ast=('ast','sum'),kp=('kp','sum'),fmin=('fmin','sum')); a=a[(a.umin>=6000)&pd.Series(a.index.map(GP),index=a.index).isin(['AM','CF'])]; idx=[IX[p] for p in a.index if p in IX]; a=a[a.index.isin(IX)]
W=q.pivot_table(index='tm',columns='season',values='tmin',aggfunc='sum').reindex(a.index).fillna(0); D=np.array([full['all'][t][[IX[p] for p in a.index]] for t in yrs]).T; J=import_module('67_bridge_focal'); c0=.5; FI=np.array([(J.feats_in(t,yrs,'D')[[IX[p] for p in a.index]]@full['beta'])*c0 for t in yrs]).T
M=pd.DataFrame(index=a.index); M['非点球进球']=a.npg/a.umin*90; M['助攻']=a.ast/a.umin*90; M['进球+助攻']=M.非点球进球+M.助攻; M['xG+xA']=(a.npxg+a.xa)/a.umin*90; M['影响力(造机会)']=(D*W.reindex(columns=yrs,fill_value=0).values).sum(1)/W.sum(1).values; M['其中数据部分']=(FI*W.reindex(columns=yrs,fill_value=0).values).sum(1)/W.sum(1).values; M['其中看不见的部分']=M['影响力(造机会)']-M['其中数据部分']; f,_=T.fin(yrs,120); M['把握机会']=f.reindex(M.index)*a.npxg/a.umin*90
w=pd.read_csv('output/wowy_all_players.csv').set_index('player_id'); M['有他没他(比分)']=w.y_gd.reindex(M.index); M['有他没他(赔率)']=w.y_ms.reindex(M.index)
r=pd.read_csv('output/rapm_goal.csv') if os.path.exists('output/rapm_goal.csv') else None
import glob; print([x for x in glob.glob('output/*rapm*')+glob.glob('data/*rapm*')][:8])
M=M[~M.index.isin(FOC)]; X=M.dropna(); print('其他攻击手',len(M),'齐全',len(X)); C=X.corr(method='pearson'); print(C.round(2).to_string())
def eff(cols): ev=np.linalg.eigvalsh(X[cols].corr().values); return round(ev.sum()**2/(ev**2).sum(),2),ev[::-1].round(2).tolist()
A=['非点球进球','助攻','进球+助攻','xG+xA','影响力(造机会)','把握机会','有他没他(比分)','有他没他(赔率)']; print('八种测量的有效独立维度',eff(A)); print('产出类五种',eff(A[:5])); print('不重叠的四种',eff(['影响力(造机会)','把握机会','有他没他(比分)','助攻']))
pd.to_pickle(dict(C=C,n=len(X),eff=eff(A)),f'{OUT}/measures.pkl')
# 影响力（造机会）有多少来自进球、助攻、xG、xA 五项本身
from numpy.linalg import lstsq
Y=X['影响力(造机会)'].values
for nm,cols in(('进球+助攻',['进球+助攻']),('xG+xA',['xG+xA']),('进球+助攻、xG+xA',['进球+助攻','xG+xA'])): H=np.c_[np.ones(len(X)),X[cols].values]; e=Y-H@lstsq(H,Y,rcond=None)[0]; print('影响力能被',nm,'解释的比例',round(1-e.var()/Y.var(),2))
