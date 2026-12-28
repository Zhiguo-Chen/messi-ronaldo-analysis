"""首发 vs 未首发（ITT），同赛季内比较，控制对手/主客场/赛季内趋势/其他主力轮换。对全体球员跑同一流程作安慰剂分布。"""
import pandas as pd,numpy as np,warnings; warnings.filterwarnings('ignore')
m=pd.read_pickle('data/matches.pkl').reset_index(drop=True)
# 每联赛每季：赔率隐含强度  msup = home + s_h - s_a
st={}
for (l,s),d in m.dropna(subset=['msup']).groupby(['league','season']):
    T=sorted(set(d.home)|set(d.away)); ix={t:i for i,t in enumerate(T)}
    X=np.zeros((len(d)+1,len(T)+1)); r=np.arange(len(d)); X[r,d.home.map(ix)]=1; X[r,d.away.map(ix)]=-1; X[r,-1]=1; X[-1,:-1]=1
    b=np.linalg.lstsq(X,np.r_[d.msup.values,0],rcond=None)[0]
    for t in T: st[l,s,t]=(b[ix[t]],b[-1])
a=pd.concat([m.assign(club=m.home,opp=m.away,h=1,cid=m.hid,gd=m.hg-m.ag,ms=m.msup),m.assign(club=m.away,opp=m.home,h=0,cid=m.aid,gd=m.ag-m.hg,ms=-m.msup)],ignore_index=True)
a['os']=[st.get((l,s,o),(np.nan,))[0] for l,s,o in zip(a.league,a.season,a.opp)]; a['hm']=[st.get((l,s,o),(0,np.nan))[1] for l,s,o in zip(a.league,a.season,a.opp)]
sg=np.where(a.h==1,1,-1); a['y_gd']=a.gd-sg*a.hm+a.os; a['y_ms']=a.ms-sg*a.hm+a.os
a['pts']=np.select([a.gd>0,a.gd==0],[3,1],0)
a=a.dropna(subset=['y_ms']); a['t']=a.groupby(['league','season','club']).date.rank()/38-.5
a[['league','season','date','club','opp','cid','game_id','h','gd','pts','ms','os','y_gd','y_ms','t']].to_pickle('data/club_matches.pkl')
def est(d,y,x='s',rot=False):
    """d: 一名球员的俱乐部比赛；赛季-俱乐部固定效应 + 线性趋势"""
    g=(d.season.astype(str)+d.club).values; Z=[d[x].values.astype(float),d[y].values.astype(float)]; C=[d.t.values.astype(float)]
    if rot: C.append(d.rot.values.astype(float))
    M=pd.DataFrame(np.c_[np.array(Z).T,np.array(C).T]); M=(M-M.groupby(g).transform('mean')).values
    X=np.c_[M[:,0],M[:,2:]]; XtX=X.T@X
    if XtX[0,0]<1e-9: return np.nan,np.nan
    I=np.linalg.pinv(XtX); b=I@X.T@M[:,1]; e=M[:,1]-X@b; k=X.shape[1]+len(set(g)); V=I@(X.T*(e**2)@X)@I*len(e)/max(len(e)-k,1); return b[0],np.sqrt(V[0,0])
if __name__=='__main__':
    # ---------- 两位主角：全生涯联赛（五大联赛） ----------
    CL={'La Liga':'ES1','Premier League':'GB1','Serie A':'IT1','Ligue 1':'FR1'}; NM={'Man Utd':'Man United'}
    res=[];keep={}
    for w in ['messi','ronaldo']:
        c=pd.read_csv(f'data/career_{w}.csv',parse_dates=['date']); c=c[c.comp.isin(CL)]; c['league']=c.comp.map(CL)
        c['club0']=np.where(c.ha=='H',c.home,c.away); c['club']=c.club0.map({'Barcelona':'Barcelona','Paris Saint-Germain':'Paris SG','Manchester United':'Man United','Real Madrid':'Real Madrid','Juventus':'Juventus'})
        assert c.club.notna().all(), c.club0.unique()
        P=[]
        for (l,k),q in c.groupby(['league','club']):
            for sp,qq in q.groupby((q.date.diff().dt.days>400).cumsum()):   # 两段曼联分开
                d=a[(a.league==l)&(a.club==k)&a.date.between(qq.date.min(),qq.date.max())].copy()
                dt=qq.set_index('date'); 
                def f(x,col):
                    for o in (0,1,-1):
                        z=x+pd.Timedelta(days=o)
                        if z in dt.index: return dt.loc[z,col]
                    return 0
                d['s']=d.date.map(lambda x:int(f(x,'start'))); d['mins']=d.date.map(lambda x:f(x,'mins')); d['spell']=f'{k}{sp}'; P.append(d)
                print(w,k,'team games',len(d),'starts',d.s.sum(),'/',int(qq.start.sum()),'sub',((d.s==0)&(d.mins>0)).sum(),'out',(d.mins==0).sum())
        d=pd.concat(P); keep[w]=d; d.to_pickle(f'data/wowy_{w}.pkl')
        for nm,dd in [('ALL',d)]+list(d.groupby('spell')):
            r=dict(who=w,spell=nm,n=len(dd),nstart=int(dd.s.sum()),nout=int((1-dd.s).sum()),raw_with=dd[dd.s==1].gd.mean(),raw_wo=dd[dd.s==0].gd.mean(),ppg_with=dd[dd.s==1].pts.mean(),ppg_wo=dd[dd.s==0].pts.mean(),opp_with=dd[dd.s==1].os.mean(),opp_wo=dd[dd.s==0].os.mean())
            for y in ['y_gd','y_ms']: r[y],r[y+'_se']=est(dd,y)
            r['share_fs']=(dd[dd.s==1].mins.mean()-dd[dd.s==0].mins.mean())/90
            res.append(r)
    R=pd.DataFrame(res); pd.set_option('display.width',250); print(R.round(3).to_string()); R.to_csv('output/wowy_main.csv',index=False)
    # ---------- 安慰剂分布：2013/14 起五大联赛所有球员 ----------
    l=pd.read_pickle('data/lineups.pkl'); l=l[l.game_id.isin(a.game_id.dropna())]
    g=a.dropna(subset=['game_id','cid']).drop_duplicates(['game_id','cid']); g=g[g.season>=2013]; g['cid']=g.cid.astype(int)
    l=l.merge(g[['game_id','cid','date','season']],left_on=['game_id','club_id'],right_on=['game_id','cid']); l['s']=(l.type=='starting_lineup').astype(int)
    l=l.drop_duplicates(['game_id','cid','player_id'])
    reg=l.groupby(['player_id','cid','season']).s.sum().reset_index(name='ns'); reg=reg[reg.ns>=20]
    ls=l[l.s==1].merge(reg,on=['player_id','cid','season']); nreg=ls.groupby(['game_id','cid']).size().rename('nreg').reset_index(); g=g.merge(nreg,on=['game_id','cid'],how='left').fillna({'nreg':0})
    regset=set(zip(reg.player_id,reg.cid,reg.season))
    by={k:v.sort_values('date') for k,v in g.groupby('cid')}; out=[]
    names=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','name','position']).set_index('player_id')
    for p,q in l.groupby('player_id'):
        if q.s.sum()<60: continue
        P=[]
        for (c,ss),qq in q.groupby(['cid','season']):
            d=by[c]; d=d[(d.season==ss)&d.date.between(q[q.cid==c].date.min(),q[q.cid==c].date.max())].copy(); S=set(qq[qq.s==1].game_id); d['s']=d.game_id.isin(S).astype(int)
            d['rot']=d.nreg-d.s*((p,c,ss) in regset); P.append(d)
        d=pd.concat(P)
        n1=d.s.sum(); n0=len(d)-n1
        if n0<20: continue
        r=dict(player_id=p,n1=n1,n0=n0)
        for y in ['y_gd','y_ms']:
            r[y],r[y+'_se']=est(d,y); r[y+'_rot'],r[y+'_rot_se']=est(d,y,rot=True)
        r['str']=d.y_ms.mean(); out.append(r)
    P=pd.DataFrame(out).join(names,on='player_id'); P.to_csv('output/wowy_all_players.csv',index=False); print('placebo players',len(P))
    for y in ['y_gd','y_ms','y_gd_rot','y_ms_rot']:
        v=P.dropna(subset=[y]); tau2=max(v[y].var()-(v[y+'_se']**2).mean(),1e-6); mu=np.average(v[y],weights=1/(v[y+'_se']**2+tau2)); P[y+'_eb']=(P[y]/P[y+'_se']**2+mu/tau2)/(1/P[y+'_se']**2+1/tau2)
        print(f'\n{y}: mean {v[y].mean():.3f} sd {v[y].std():.3f} tau {tau2**.5:.3f}')
        for pid in [28003,8198,27992,31909,18922,25557,44352,28396,3109,7607,15951,38253,342229,418560]:
            z=P[P.player_id==pid]
            if len(z): z=z.iloc[0]; print(f"  {z['name']:20s} n1={z.n1} n0={z.n0} b={z[y]:.3f} se={z[y+'_se']:.3f} pct={(v[y]<z[y]).mean()*100:.1f} eb={z[y+'_eb']:.3f} ebpct={(P[y+'_eb']<z[y+'_eb']).mean()*100:.1f}")
    P.to_csv('output/wowy_all_players.csv',index=False)
