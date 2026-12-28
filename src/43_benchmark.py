"""基准题：各把尺子能不能认出公认的高下。公认地位的替代指标 = Transfermarkt 历史最高身价（2013/14 以后五大联赛，首发≥60 场）。
规则（运行前写定）：只取两人最高身价相差 3 倍以上、出生年份相差 ≤3 年的球员对；分同位置 / 跨位置；命中率 50% 等于瞎猜。身价本身受进球影响，对产出类尺子偏宽松。"""
import sys,json,numpy as np,pandas as pd; sys.path.insert(0,'src'); from joint_lib import *
P=pd.read_csv('data/raw/tm/players.csv.gz').set_index('player_id'); d=load('week'); y,e,_=comb(d['Y'],d['E']); D=pd.DataFrame(y,columns=MS,index=d['ids']); D['str']=d['str']; D=D.join(P[['name','position','highest_market_value_in_eur','date_of_birth']]); D['by']=pd.to_datetime(D.date_of_birth).dt.year; D=D.dropna(subset=['highest_market_value_in_eur','by']); D=D[D.position.isin(['Attack','Midfield','Defender'])]
nm=dict(gd='首发对比：真实比分',ms='首发对比：赔率',rg='正负值：进球',rx='正负值：预期进球',px='预期进球+助攻',ga='进球+助攻'); _a=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['player_id','competition_id','goals','assists','minutes_played']); _a=_a[_a.competition_id.isin(['ES1','GB1','IT1','L1','FR1'])].groupby('player_id')[['goals','assists','minutes_played']].sum(); D['ga']=((_a.goals+_a.assists)/_a.minutes_played*90).reindex(D.index); D=D.drop(columns='px'); MS=[m for m in MS if m!='px']   # px 依赖姓名匹配（有缺失），不用；ga 改用原始出场数据，含点球
v=D.highest_market_value_in_eur.values; by=D.by.values; pos=D.position.values; rng=np.random.default_rng(43); i,j=rng.integers(0,len(D),(2,3000000)); k=(v[i]>=3*v[j])&(abs(by[i]-by[j])<=3); i,j=i[k],j[k]; print('球员',len(D),'球员对',len(i)); O={}
def z(c): s=D[c]; g=D.groupby('position')[c]; return ((s-g.transform('mean'))/g.transform('std')).values
def acc(x,m): a,b=x[i[m]],x[j[m]]; o=np.isfinite(a)&np.isfinite(b); return float((a[o]>b[o]).mean()),int(o.sum())
same=pos[i]==pos[j]; dv=(pos[i]=='Defender')&(pos[j]=='Attack')
for c in MS:
    x=D[c].values; O[nm[c]]=[acc(x,same)[0],acc(x,~same)[0],acc(x,dv)[0],acc(z(c),dv)[0]]
print(pd.DataFrame(O,index=['同位置','跨位置','名后卫 对 普通前锋','同左,先按位置标准化']).T.round(2).to_string())
ap=pd.read_pickle('data/c_ap.pkl')
json.dump(O,open('output/benchmark.json','w'),ensure_ascii=False)
# ---- 补充：强队光环对照、同队队友对、武磊原始数据 ----
def tab(ii,jj):
    r={}
    for c in ['str']+MS: x=D[c].values; a,b=x[ii],x[jj]; o=np.isfinite(a)&np.isfinite(b); r['只看球队强弱' if c=='str' else nm[c]]=round(float((a[o]>b[o]).mean()),2)
    return r
print('全部球员对（含只看球队强弱）',tab(i,j)); _dv=tab(i[dv],j[dv]); print('名后卫对普通前锋（全部）',_dv); O['后卫对前锋']=_dv
ix={p:n for n,p in enumerate(D.index)}; g=ap[ap.player_id.isin(D.index)].groupby(['player_club_id','season','player_id']).minutes_played.sum().reset_index(); g=g[g.minutes_played>=1200]; S=set()
for _,q in g.groupby(['player_club_id','season']):
    n=[ix[p] for p in q.player_id]
    for a in n:
        for b in n:
            if v[a]>=3*v[b] and abs(by[a]-by[b])<=3: S.add((a,b))
S=np.array(sorted(S)); print('同队同季队友对',len(S)); T=tab(S[:,0],S[:,1]); print(T); m=(pos[S[:,0]]=='Defender')&(pos[S[:,1]]=='Attack'); print('同队 名后卫对普通前锋',m.sum(),tab(S[m,0],S[m,1])); c_=D.index.values; print('梅罗不在内重算',tab(*S[~np.isin(c_[S],FOCAL).any(1)].T)); O['队友']=T; json.dump(O,open('output/benchmark.json','w'),ensure_ascii=False)
a=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['player_id','competition_id','goals','assists','minutes_played']); a=a[a.competition_id.isin(['ES1','GB1','IT1','L1','FR1'])]; t=a.groupby('player_id')[['goals','assists','minutes_played']].sum().join(P[['name','position']]); t=t[t.minutes_played>=1500]; t['r']=t.goals/t.minutes_played*90; w=t.loc[140436]; print('武磊',w.to_dict()); print('高于五大联赛后卫比例',round((t[t.position=='Defender'].r<w.r).mean(),3),{n:round(t[t.name==n].r.iloc[0],3) for n in('Sergio Ramos','Virgil van Dijk','Thiago Silva') if (t.name==n).any()})
