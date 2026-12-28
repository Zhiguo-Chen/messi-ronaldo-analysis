"""联合估计的数据面板：所有球员 × 6 种测量 × 两半比赛（周次奇偶/随机一/随机二/2018-19前后）"""
import sys,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from scipy import sparse; from scipy.sparse.linalg import cg
sp,part=sys.argv[1],sys.argv[2]
g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','date','season'],parse_dates=['date']).drop_duplicates('game_id'); wk=((g.date-pd.Timestamp('2000-01-03')).dt.days//7).values
if sp=='week': h=wk%2
elif sp in('r1','r2'): h=np.random.default_rng(dict(r1=101,r2=202)[sp]).integers(0,2,wk.max()+2)[wk]
else: h=(g.season.values>=2019)*1
HF=pd.Series(h,index=g.game_id.values)
if part=='rapm':
    X0=sparse.load_npz('data/seg_X.npz').astype(np.float64).tocsr(); R0=pd.read_pickle('data/seg.pkl').reset_index(drop=True); pid=pd.read_pickle('data/seg_pid.pkl').sort_values().index.values; hh=R0.game_id.map(HF).values; out=[]
    for nm,col,lam in(('rg','gd',120.),('rx','xgd',480.)):
        for q in(0,1):
            k=(R0[col].notna()&(R0.mins>0)).values&(hh==q); X=X0[k];R=R0[k]; mn=np.asarray(abs(X).multiply(R.mins.values[:,None]).sum(0)).ravel(); kp=mn>=300; X=X[:,kp]; w=R.mins.values/90.; y=R[col].values/w; F=np.c_[np.ones(len(R)),R.red.values,np.sign(R.lead.values),(abs(R.lead.values)>1)*np.sign(R.lead.values)]
            Z=sparse.hstack([X,sparse.csr_matrix(F)]).tocsr(); G=(Z.T@sparse.diags(w)@Z).tocsr()+sparse.diags(np.r_[np.full(X.shape[1],lam),np.full(4,1e-3)]); x,i=cg(G,Z.T@(w*y),rtol=1e-6,maxiter=3000,M=sparse.diags(1/G.diagonal())); assert i==0; out.append(pd.DataFrame(dict(player_id=pid[kp],m=nm,h=q,v=x[:X.shape[1]],e=mn[kp]/90)))
    pd.concat(out).to_pickle(f'data/pan_{sp}_rapm.pkl')
elif part=='wowy':
    a=pd.read_pickle('data/club_matches.pkl').dropna(subset=['game_id','cid']).drop_duplicates(['game_id','cid']); a=a[a.season>=2013]; a['cid']=a.cid.astype(int); a['game_id']=a.game_id.astype(int); a['h']=a.game_id.map(HF); l=pd.read_pickle('data/lineups.pkl'); l=l[l.game_id.isin(a.game_id)].drop_duplicates(['game_id','club_id','player_id']); l['s']=(l.type=='starting_lineup')*1
    l=l.merge(a[['game_id','cid','date','season']],left_on=['game_id','club_id'],right_on=['game_id','cid']); ls=l[l.s==1]; reg=ls.groupby(['player_id','cid','season']).size().rename('ns').reset_index(); reg=reg[reg.ns>=20]; rs=set(zip(reg.player_id,reg.cid,reg.season)); nr=ls.merge(reg,on=['player_id','cid','season']).groupby(['game_id','cid']).size().rename('nreg').reset_index(); a=a.merge(nr,on=['game_id','cid'],how='left').fillna({'nreg':0}).sort_values('date')
    by={k:v for k,v in a.groupby(['cid','season'])}; n1=ls.groupby('player_id').size(); ps=n1[n1>=60].index; W=l[l.player_id.isin(ps)]; rg_=W.groupby(['player_id','cid']).date.agg(['min','max']); rows=[]
    for p,q in W.groupby('player_id'):
        A=[]
        for (c,s),qq in q.groupby(['cid','season']):
            d=by[c,s]; lo,hi=rg_.loc[(p,c)]; k=(d.date.values>=np.datetime64(lo))&(d.date.values<=np.datetime64(hi)); S=np.isin(d.game_id.values[k],qq.game_id.values[qq.s.values==1])*1.; A.append(np.c_[S,d.t.values[k],d.nreg.values[k]-S*((p,c,s) in rs),d.y_gd.values[k],d.y_ms.values[k],d.h.values[k],np.full(k.sum(),c*100+s-2000)])
        A=np.vstack(A)
        if len(A)-A[:,0].sum()<20: continue
        for q_ in(0,1):
            D=A[A[:,5]==q_]; 
            if len(D)<15: continue
            u,ix=np.unique(D[:,6],return_inverse=True); ct=np.bincount(ix); M=D[:,:5].copy(); 
            for j in range(5): M[:,j]-=(np.bincount(ix,M[:,j])/ct)[ix]
            C=M[:,1:3]; pj=np.linalg.pinv(C.T@C)@C.T; s=M[:,0]-C@(pj@M[:,0]); e=s@s
            if e<1.5: continue
            for nm,j in(('gd',3),('ms',4)): rows.append((p,nm,q_,s@M[:,j]/e,e))
        rows.append((p,'str',-1,A[:,4].mean(),A[:,0].sum())); rows.append((p,'n0',-1,len(A)-A[:,0].sum(),0))
    pd.DataFrame(rows,columns='player_id m h v e'.split()).to_pickle(f'data/pan_{sp}_wowy.pkl')
else:
    p=pd.read_pickle('data/c_ap.pkl'); p['h']=p.game_id.map(HF); q=p.groupby(['player_id','h'])[['npxg','xa','npg','ast','minutes_played']].sum().reset_index(); q=q[q.minutes_played>=450]; e=q.minutes_played/90
    pd.concat([pd.DataFrame(dict(player_id=q.player_id,m='px',h=q.h,v=(q.npxg+q.xa)/e,e=e)),pd.DataFrame(dict(player_id=q.player_id,m='ga',h=q.h,v=(q.npg+q.ast)/e,e=e))]).to_pickle(f'data/pan_{sp}_prod.pkl')
