"""外部审查 M3、M4：顶尖攻击手（非三位主角）缺阵时赔率掉多少，与模型说的差多少；同一把尺子量梅西、C罗、内马尔"""
import sys,json; sys.path.insert(0,'src'); from bridge_lib import *
OUT='data/audit'; rng=np.random.default_rng(131); CM=pd.read_pickle('data/c_cm.pkl'); CM=CM[CM.season<=2024].dropna(subset=['game_id','y_ms']).copy(); CM['cid']=CM.cid.astype(int); X=pd.read_pickle('data/br_C.pkl')[['game_id','cid','xgd']].drop_duplicates(['game_id','cid']); CM=CM.merge(X,on=['game_id','cid'],how='left')
GA=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','date','home_club_id','away_club_id'],parse_dates=['date']); LN=pd.read_pickle('data/lineups.pkl'); hasl=set(zip(LN.game_id,LN.club_id)); full=pd.read_pickle(f'{OUT}/fit_full.pkl'); MF=None
ALLG=pd.concat([GA[['game_id','date',c]].rename(columns={c:'cid'}) for c in('home_club_id','away_club_id')]); ALLG=ALLG[[k in hasl for k in zip(ALLG.game_id,ALLG.cid)]].sort_values('date'); PRV={c:(q.date.values,q.game_id.values) for c,q in ALLG.groupby('cid')}
FT={s:(lambda f:f['主版本']+np.nan_to_num(f['fin']))(pd.read_pickle(f'{OUT}/fit_{s}.pkl')) for s in range(2016,2025)}
ST=LN[LN.type=='starting_lineup']; SG={k:v.values for k,v in ST[ST.game_id.isin(CM.game_id)].groupby(['game_id','club_id']).player_id}
def rows(pid,seasons,val):
    """他所在球队每场：首发 / 替补席 / 事先已知缺阵（本场和上一场都不在名单）/ 其他缺阵"""
    me=LN[LN.player_id==pid]; t=dict(zip(me.game_id,me.type)); o=[]
    for s in seasons:
        q=CM[CM.season==s]; st=me[(me.type=='starting_lineup')&me.game_id.isin(q.game_id)]
        for c,n in st.groupby('club_id').size().items():
            if n<10: continue
            z=q[q.cid==c].sort_values('date'); ds=z[z.game_id.isin(me[me.club_id==c].game_id)].date; z=z[z.date.between(ds.min(),ds.max())]; pd_,pg=PRV[c]
            for r in z.itertuples():
                ty=t.get(r.game_id); i=np.searchsorted(pd_,np.datetime64(r.date)-np.timedelta64(1,'D')); prev=t.get(pg[i-1]) if i>0 else 'x'; k='首发' if ty=='starting_lineup' else '替补席' if ty=='substitutes' else ('已知' if prev is None else '其他'); L=SG.get((r.game_id,c)); a=np.nan
                if val is not None and L is not None: a=sum(val[s][IX[p]] for p in L if p in IX)
                o.append((pid,s,c,k,r.y_ms,r.y_gd,r.xgd,r.os,r.h,r.t,a))
    return pd.DataFrame(o,columns=['p','s','c','k','ms','gd','xgd','os','h','t','a'])
def diffs(d,kinds):
    """同队同季：首发场均值 − 缺阵场均值（ms、gd 已扣对手和主客场）；权重 n1n0/(n1+n0)"""
    o=[]
    for (p,s,c),q in d.groupby(['p','s','c']):
        a,b=q[q.k=='首发'],q[q.k.isin(kinds)]
        if len(a)>=5 and len(b)>=1: o.append((p,s,len(a)*len(b)/(len(a)+len(b)),len(b),a.ms.mean()-b.ms.mean(),a.gd.mean()-b.gd.mean(),a.a.mean()-b.a.mean()))
    return pd.DataFrame(o,columns=['p','s','w','n0','dm','dg','da'])
O={}; tab=[]
for s in range(2016,2025):
    q=Z0[Z0.season.isin([s-1,s-2])].groupby('tm').tmin.sum().reindex(PID).fillna(0).values; el=np.where((q>=900)&np.isin(GV,['AM','CF'])&~np.isin(PID,FOC))[0]; v=FT[s][el]; tab+=[(PID[i],s,x) for i,x in zip(el,v) if x>=np.quantile(v,.95)]
T5=pd.DataFrame(tab,columns=['p','s','v']); T5['r']=T5.groupby('s').v.rank(ascending=False,pct=True); print('顶尖攻击手赛季',len(T5),'人数',T5.p.nunique(),'模型评分均值',round(T5.v.mean(),3))
d=pd.concat([rows(p,q.s.tolist(),FT) for p,q in T5.groupby('p')]); d.to_pickle(f'{OUT}/ext_stars.pkl'); print(d.k.value_counts().to_dict()); ps=T5.p.unique()
def boot(e,f,n=4000):
    u=e.p.unique(); G={p:e[e.p==p] for p in u}; b=[f(pd.concat([G[p] for p in rng.choice(u,len(u))])) for _ in range(600)]; return np.percentile(b,[2.5,97.5])
sl=lambda y:(lambda e:(e.w*e[y]*e.da).sum()/(e.w*e.da**2).sum()); mn=lambda y:(lambda e:(e.w*e[y]).sum()/e.w.sum())
for nm,kk in (('已知',['已知']),('替补席',['替补席']),('全部未首发',['已知','替补席','其他'])):
    e=diffs(d,kk).dropna(); r=dict(n=len(e),缺阵场=int(e.n0.sum()),赔率=mn('dm')(e),赔率区间=boot(e,mn('dm')).tolist(),模型=mn('da')(e),真实比分=mn('dg')(e),真实比分区间=boot(e,mn('dg')).tolist(),斜率=sl('dm')(e),斜率区间=boot(e,sl('dm')).tolist()); O[nm]=r; print(nm,{k:np.round(v,3).tolist() if not isinstance(v,int) else v for k,v in r.items()})
# 三位主角：同一套分类，2014 年后（模型值用全样本版）
VF={s:full['主版本']['all'][s] for s in range(2014,2025)}
for p,n in zip(FOC,('梅西','C罗','内马尔')):
    x=rows(p,range(2014,2025),None); r={}
    for nm,kk in (('已知',['已知']),('替补席',['替补席']),('全部未首发',['已知','替补席','其他'])):
        e=diffs(x.assign(a=0),kk); n0=int(e.n0.sum())
        if not n0: continue
        # 误差：同队同季内残差
        z=x[x.k.isin(['首发']+kk)]; g=z.groupby(['s','c']); R=z.ms-g.ms.transform('mean'); S=(z.k=='首发')*1.; S=S-S.groupby([z.s,z.c]).transform('mean'); b=(S*R).sum()/(S**2).sum(); se=np.sqrt((S**2*(R-b*S)**2).sum())/(S**2).sum(); RG=z.gd-g.gd.transform('mean'); bg=(S*RG).sum()/(S**2).sum(); sg=np.sqrt((S**2*(RG-bg*S)**2).sum())/(S**2).sum(); r[nm]=[n0,float(b),float(se),float(bg),float(sg)]
    O[n]=r; print(n,{k:np.round(v,3).tolist() for k,v in r.items()})
json.dump(O,open(f'{OUT}/ext_m3.json','w'),ensure_ascii=False)
