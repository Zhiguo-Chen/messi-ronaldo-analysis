"""K1 旁证：模型里是否已经带有联赛差距；换联赛的球员，数据变化说明什么"""
import sys,os; sys.path.insert(0,'src'); from bridge_lib import *; OUT=os.environ.get('AUD','data/audit'); rng=np.random.default_rng(97); F={s:pd.read_pickle(f'{OUT}/fit_{s}.pkl') for s in range(2016,2025)}; LG=['ES1','GB1','IT1','L1','FR1']
lg=C0.league.values; T=[]
for s in range(2016,2025): k=C0.season.values==s; T.append(pd.DataFrame(dict(lg=lg[k],s=s,x=LX[k]@F[s]['主版本'],f=LX[k]@F[s]['fin'])))
T=pd.concat(T); m=T.groupby(['s','lg'])[['x','f']].mean().unstack(); a=m['x'].sub(m['x'].mean(axis=1),axis=0); print('首发十一人影响力之和，各联赛与五联赛平均之差：'); print(a.round(3).to_string()); print('平均',a.mean().round(3).to_dict(),'2020年后',a.loc[2020:].mean().round(3).to_dict())
# 转会：相邻两季、都 ≥900 分钟、换了联赛；用 (npxg+xa)/90 的标准分变化
ap=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','minutes_played','competition_id','player_club_id']); gm=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','season']); ap=ap[ap.competition_id.isin(LG)].merge(gm,on='game_id'); mn=ap.groupby(['player_id','season','competition_id']).minutes_played.sum().reset_index().sort_values('minutes_played',ascending=False).drop_duplicates(['player_id','season']).rename(columns={'player_id':'tm','competition_id':'lg'})
Q=Z0[(Z0.season>=2014)&Z0.npxg.notna()&(Z0.umin>=900)&(Z0.g!='GK')].merge(mn[['tm','season','lg']],on=['tm','season']); Q['v']=(Q.npxg+Q.xa)/Q.umin*90; Q=Q[~Q.tm.isin(FOC)]; mu=Q.groupby(['g','season']).v.agg(['mean','std']); Q['z']=(Q.v-mu['mean'].reindex(pd.MultiIndex.from_arrays([Q.g,Q.season])).values)/mu['std'].reindex(pd.MultiIndex.from_arrays([Q.g,Q.season])).values
N=Q.merge(Q[['tm','season','lg','z','v','age']].assign(season=lambda d:d.season-1),on=['tm','season'],suffixes=('','2')); M=N[N.lg!=N.lg2]; print('相邻两季',len(N),'换联赛',len(M)); att=M[M.g.isin(['AM','CF'])]
def fit(M,lab):
    X=np.c_[np.ones(len(M)),M.z,*[(M.lg2==k)*1.-(M.lg==k)*1. for k in LG[1:]]].astype(float); y=(M.z2-M.z).values; y=M.z2.values; b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b; I=np.linalg.inv(X.T@X); se=np.sqrt(np.diag(I)*e.var()); print(lab,len(M),'上季系数',b[1].round(2),'去到该联赛后标准分的变化（相对西甲）',{k:(round(b[2+i],2),round(se[2+i],2)) for i,k in enumerate(LG[1:])})
fit(M,'全部换联赛的外场球员'); fit(att,'其中攻击手')
