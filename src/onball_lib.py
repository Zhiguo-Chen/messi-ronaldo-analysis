"""触球价值：姓名匹配、尺子、考题。试跑和正式考试共用"""
import json,os,re,unicodedata,numpy as np,pandas as pd
from difflib import SequenceMatcher as SM
from scipy.optimize import linear_sum_assignment
PS=['Defender','Midfield','Attack']; C=['传球','带球','防守','射门']; TM={'2_27':'GB1','12_27':'IT1','9_27':'L1','7_27':'FR1','liga':'ES1'}
CA='data/onball_tm.pkl'
nz=lambda s:re.sub(r'[^a-z ]',' ',unicodedata.normalize('NFKD',str(s).replace('ø','o').replace('ł','l').replace('ı','i').replace('đ','d').replace('ß','ss')).encode('ascii','ignore').decode().lower()).split()
def matches(l):
    if l=='liga': m=[g for x,m in json.load(open('data/raw/sb/sb_matches.json')) if x['competition_name']=='La Liga' and x['season_name']=='2015/2016' for g in m]
    else: m=json.load(open(f'data/raw/sb/m_{l}.json'))
    return pd.DataFrame([dict(mid=g['match_id'],date=g['match_date'],h=g['home_team']['home_team_name'],a=g['away_team']['away_team_name'],hs=g['home_score'],as_=g['away_score']) for g in m])
def tm():
    if os.path.exists(CA): return pd.read_pickle(CA)
    r=_tm(); pd.to_pickle(r,CA); return r
def _tm():
    G=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','competition_id','season','date','home_club_id','away_club_id','home_club_goals','away_club_goals'],low_memory=False); G=G[(G.season==2015)&G.competition_id.isin(TM.values())]
    A=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','player_club_id','player_name','goals','assists','minutes_played']); A=A[A.game_id.isin(G.game_id)]; P=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','name','position','date_of_birth']).set_index('player_id')
    V=pd.read_csv('data/raw/tm/player_valuations.csv.gz',usecols=['player_id','date','market_value_in_eur'],parse_dates=['date']); V=V[V.date.between('2016-04-01','2016-12-31')]; V['d']=(V.date-pd.Timestamp('2016-07-01')).abs(); P['mv']=V.sort_values('d').drop_duplicates('player_id').set_index('player_id').market_value_in_eur; P['age']=(pd.Timestamp('2016-07-01')-pd.to_datetime(P.date_of_birth)).dt.days/365.25; return G,A,P
def link(M,G,comp):
    """赛程对赛程：队名不参与，只用日期和比分投票"""
    g=G[G.competition_id==comp]; m=M.merge(g,left_on=['date','hs','as_'],right_on=['date','home_club_goals','away_club_goals']); v=pd.concat([m[['h','home_club_id']].set_axis(['t','c'],axis=1),m[['a','away_club_id']].set_axis(['t','c'],axis=1)]); T=v.groupby(['t','c']).size().reset_index(name='n').sort_values('n').drop_duplicates('t',keep='last').set_index('t').c
    x=M.assign(hc=M.h.map(T),ac=M.a.map(T)).merge(g,left_on=['hc','ac'],right_on=['home_club_id','away_club_id'],how='left'); return T,dict(zip(x.mid,x.game_id))
def names(L,M,G,A,comp):
    """每队一对一匹配：姓名相似度 + 每场出场分钟吻合度"""
    T,g=link(M,G,comp); L=L.assign(gid=L.mid.map(g),club=L.team.astype(str).map(T)); out={}
    for t,q in L.groupby('club'):
        b=A[(A.player_club_id==t)&A.game_id.isin(q.gid)]
        if not len(b): continue
        X=q.pivot_table(index='pid',columns='gid',values='mins',aggfunc='sum',fill_value=0); Y=b.pivot_table(index='player_id',columns='game_id',values='minutes_played',aggfunc='sum',fill_value=0).reindex(columns=X.columns,fill_value=0); nx=q.drop_duplicates('pid').set_index('pid').name.reindex(X.index).map(nz); ny=b.drop_duplicates('player_id').set_index('player_id').player_name.reindex(Y.index).map(nz)
        x,y=X.values.clip(0,90),Y.values.clip(0,90); on=(x[:,None]>0)|(y[None]>0); ag=1-(np.abs(x[:,None]-y[None])*on).sum(2)/90/np.maximum(on.sum(2),1); s=np.array([[np.mean([max([SM(None,u,w).ratio() for w in n1] or [0]) for u in n2]) if n2 else 0 for n2 in ny] for n1 in nx]); i,j=linear_sum_assignment(-(s+ag))
        for a,c in zip(i,j):
            if s[a,c]>=.8 or (s[a,c]>=.55 and ag[a,c]>=.6) or (ag[a,c]>=.93 and on[a,c].sum()>=6): out[(X.index[a],t)]=Y.index[c]
    L['tm']=[out.get((p,c),-1) for p,c in zip(L.pid,L.club)]; return L
def rates(X,P,k=900.):
    """X: 逐场逐人(tm,mins,各类价值) -> 每90分钟，向同位置平均收缩 k 分钟"""
    g=X.groupby('tm')[C+['ga','mins']].sum(); g['pos']=P.position.reindex(g.index); g=g[g.pos.isin(PS)]; mu=g.groupby('pos')[C+['ga']].sum().div(g.groupby('pos').mins.sum(),axis=0); m=mu.reindex(g.pos).values; r=pd.DataFrame((g[C+['ga']].values+m*k)/(g.mins.values[:,None]+k)*90,index=g.index,columns=C+['ga']); r['raw']=g[C].sum(axis=1)/g.mins*90; r['ga_raw']=g.ga/g.mins*90; r['mins'],r['pos']=g.mins,g.pos; r['S1']=r[C].sum(axis=1); r['S2']=r.S1-r.pos.map(mu[C].sum(axis=1)*90); return r
def pairs(R,ratio=2.,same=True):
    v,a,m,c=R.mv.values,R.age.values,R.mins.values,R.club.values; q=(v[:,None]>=ratio*v[None])&(abs(a[:,None]-a[None])<=3)&(np.minimum(m[:,None],m[None])>=.75*np.maximum(m[:,None],m[None])); q&=(c[:,None]==c[None]) if same else True; return np.where(q)
def hit(s,i,j): return (s[i]>s[j])+.5*(s[i]==s[j])
def boot(i,j,h,n,reps=1000,seed=1):
    rng=np.random.default_rng(seed); o=[]
    for _ in range(reps):
        w=np.bincount(rng.integers(0,n,n),minlength=n); q=w[i]*w[j]
        if q.sum(): o.append((q@h)/q.sum())
    return np.array(o)
def ask(R,nm,i,j,cols,show=True):
    o={'n':len(i)}
    for c in cols: h=hit(R[c].values.astype(float),i,j); b=boot(i,j,h,len(R)) if len(i) else np.array([np.nan]); o[c]=[round(float(x),3) for x in (h.mean() if len(i) else np.nan,b.std(),*np.percentile(b,[2.5,97.5]))]
    if show: print(nm,o)
    return o
# ---- 第二版考题 ----
def strength(G):
    a=pd.concat([G[['home_club_id','home_club_goals','away_club_goals']].set_axis(['c','f','g'],axis=1),G[['away_club_id','away_club_goals','home_club_goals']].set_axis(['c','f','g'],axis=1)]); return (a.f-a.g).groupby(a.c).mean()
def pool(X,P,G):
    R=rates(X,P); cl=X.groupby(['tm','club']).mins.sum().reset_index().sort_values('mins').drop_duplicates('tm',keep='last').set_index('tm').club; R=R.join(P[['name','mv','age']]).join(cl); R=R[(R.mins>=900)&R.mv.notna()&R.age.notna()].copy(); R['str']=R.club.map(strength(G)); R['ga2']=R.ga-R.pos.map(R.groupby('pos').ga.mean()); R['ord']=R.pos.map({'Defender':0,'Midfield':1,'Attack':2}); return R
def exam2(R,cols=('S2','ga2','str','mins','ord'),reps=1000,seed=2,show=True):
    v,a,m,s,o=(R[c].values.astype(float) for c in('mv','age','mins','str','ord')); q=(v[:,None]>=2*v[None])&(abs(a[:,None]-a[None])<=3)&(np.minimum(m[:,None],m[None])>=.75*np.maximum(m[:,None],m[None]))&(abs(s[:,None]-s[None])<=.3); i,j=np.where(q); H=np.stack([hit(R[c].values.astype(float),i,j) for c in cols],1); oi,oj=o[i],o[j]
    K={'甲':oi==oj,'后卫内':(oi==0)&(oj==0),'中场内':(oi==1)&(oj==1),'前锋内':(oi==2)&(oj==2),'高价靠后':oi<oj,'高价靠前':oi>oj,'高价后卫对低价前锋':(oi==0)&(oj==2)}; n=len(R); rng=np.random.default_rng(seed); B={k:[] for k in K}; mean=lambda w,k:(w[k]@H[k])/w[k].sum() if w[k].sum() else np.full(len(cols),np.nan)
    for _ in range(reps):
        w=np.bincount(rng.integers(0,n,n),minlength=n); w=(w[i]*w[j]).astype(float)
        for k in K: B[k].append(mean(w,K[k]))
    B={k:np.array(x) for k,x in B.items()}; E={k:mean(np.ones(len(i)),K[k]) for k in K}; E['乙']=(E['高价靠后']+E['高价靠前'])/2; B['乙']=(B['高价靠后']+B['高价靠前'])/2; O={}
    for k in('甲','后卫内','中场内','前锋内','乙','高价靠后','高价靠前','高价后卫对低价前锋'):
        O[k]={'n':int(K[k].sum()) if k in K else int((oi!=oj).sum())}|{c:[round(float(x),3) for x in(E[k][u],np.nanstd(B[k][:,u]),*np.nanpercentile(B[k][:,u],[2.5,97.5]))] for u,c in enumerate(cols)}
        if show: print(k,'题数',O[k]['n'],{c:O[k][c] for c in cols})
    b=max(('str','mins'),key=lambda c:E['甲'][cols.index(c)]); d=B['甲'][:,0]-B['甲'][:,cols.index(b)]; O['甲_减对照']=[b,round(float(E['甲'][0]-E['甲'][cols.index(b)]),3),*[round(float(x),3) for x in np.nanpercentile(d,[2.5,97.5])]]
    if show: print('甲卷 S2 减',O['甲_减对照'])
    return O
