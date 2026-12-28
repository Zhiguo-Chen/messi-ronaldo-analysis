"""替代价值 VAR（续）：估计机会留存率、点球替补水平，逐场计算两人 VAR"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(11); O={}
s=pd.read_pickle('data/c_s.pkl');ap=pd.read_pickle('data/c_ap.pkl');cm=pd.read_pickle('data/c_cm.pkl');m=pd.read_pickle('data/c_m.pkl'); c_=json.load(open('data/c_par.json')); RX,RA,RF,rem=c_['RX'],c_['RA'],c_['RF'],np.array(c_['rem'])
# ---- 点球替补水平：球员在数据中"第一次主罚"(2015/16 起，且此前赛季已在联赛出场) —— 不受"罚丢就失去主罚权"的选择影响 ----
pk=s[s.pen].sort_values(['season','date','mi']); fs=ap.groupby('nm').season.min(); fp=pk.drop_duplicates('nm'); fp=fp[(fp.season>fp.nm.map(fs))]; PB=fp.goal.mean(); PSE=np.sqrt(PB*(1-PB)/len(fp)); oth=pk[~pk.nm.isin(['lionel messi','cristiano ronaldo'])]
print(f'首次主罚命中率 {PB:.3f}±{PSE:.3f} (n={len(fp)}); 其余全体 {oth.goal.mean():.3f}'); PWR=len(pk)/(2*s.game_id.nunique())
# ---- 机会留存率：首发十一人"跨赛季个人产出之和"每多1，球队当场 npxG 多多少（俱乐部-赛季内） ----
ap['prod']=ap.npxg+ap.xa; tot=ap.groupby('nm')[['prod','minutes_played']].sum(); se=ap.groupby(['nm','season'])[['prod','minutes_played']].sum().join(tot,on='nm',rsuffix='_t')
K=1350; posm=ap.groupby('position')[['prod','minutes_played']].sum(); posr=(posm['prod']/posm.minutes_played); ppos=ap.drop_duplicates('nm').set_index('nm').position.map(posr).fillna(posr.mean())
o=se.reset_index(); mo=o.minutes_played_t-o.minutes_played; o['rate']=90*((o.prod_t-o['prod'])+K*o.nm.map(ppos).values)/(mo+K)
st=ap[ap.st==1].merge(o[['nm','season','rate']],on=['nm','season']); ls=st.groupby(['game_id','cid']).agg(lsum=('rate','sum'),k=('rate','size')).reset_index(); d=cm.merge(ls,on=['game_id','cid']); d=d[d.k==11]
def slope(d,y,sg=1):
    g=d.cid.astype(str)+'_'+d.season.astype(str); Z=d[['lsum','os','h','t',y]].astype(float); Z=(Z-Z.groupby(g).transform('mean')).values; b=np.linalg.lstsq(Z[:,:4],Z[:,4],rcond=None)[0]; return b[0]
KEEP=slope(d,'txg'); U=d.groupby(['cid','season']).ngroup().values; ix=pd.Series(np.arange(len(d))).groupby(U).apply(np.array); bs=[slope(d.iloc[np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))])],'txg') for _ in range(60)]; KSE=float(np.std(bs)); print(f'机会留存率 {KEEP:.3f}±{KSE:.3f} (球队-场 n={len(d)})')
top=d[d.y_ms.groupby([d.cid,d.season]).transform('mean')>=.9]; print('  仅强队:',round(slope(top,'txg'),3),'n',len(top))
# 两人本人：首发 vs 未首发 时球队 npxG
for nm,pid in [('Messi',28003),('Ronaldo',8198)]:
    q=ap[ap.player_id==pid]; S=set(q[q.st==1].game_id); D=cm.merge(q[['cid','season']].drop_duplicates(),on=['cid','season']); w0=q.merge(m.reset_index()[['game_id','date']],on='game_id').groupby('cid').date.agg(['min','max']); D=D[(D.date>=D.cid.map(w0['min']))&(D.date<=D.cid.map(w0['max']))]; D['lsum']=D.game_id.isin(S).astype(int); print('  ',nm,'首发时球队npxG变化',round(slope(D,'txg'),3),'未首发场次',int((1-D.lsum).sum())); O['dteam_'+nm]=float(slope(D,'txg'))
O['params']=dict(RX=RX,RA=RA,RF=RF,PB=PB,PBse=PSE,PBn=len(fp),PWR=PWR,KEEP=KEEP,KSE=KSE,pen_all=float(oth.goal.mean())); O['rem']=[round(float(x),4) for x in rem]
# ---- 6. 两人逐场 VAR ----
won=pd.read_csv('data/pens_won.csv'); won=won[(won.scope=='League')&won.per.str.contains('/')]; won['season']=won.per.str[:4].astype(int)
allm=[]
for who,nm,pid in [('Messi','lionel messi',28003),('Ronaldo','cristiano ronaldo',8198)]:
    a=ap[ap.player_id==pid].copy(); ss=s[(s.nm==nm)]; aa=s[(s.na==nm)&~s.pen]
    k=ss[~ss.pen]; a=a.set_index('game_id'); a['fin']=(( k.goal-k.xG*RF)*k.dEP).groupby(k.game_id).sum(); a['fin_g']=(k.goal-k.xG*RF).groupby(k.game_id).sum()
    a['sv']=(k.xG*k.dEP).groupby(k.game_id).sum(); a['cv']=(aa.xG*aa.dEP).groupby(aa.game_id).sum()
    q=ss[ss.pen]; a['pt']=((q.goal-PB)*q.dEP).groupby(q.game_id).sum(); a['pt_g']=(q.goal-PB).groupby(q.game_id).sum(); a['pg']=q.groupby('game_id').goal.sum(); a['pn']=q.groupby('game_id').size(); a=a.fillna(0)
    # 场均杠杆：把每 90 分钟的替补产出按本场平均 dEP 折价
    lev=s[~s.pen].assign(cid=lambda d:np.where(d.side==1,d.game_id.map(m.hid),d.game_id.map(m.aid))); lev=lev.merge(a.reset_index()[['game_id','cid']],on=['game_id','cid']); L=(lev.dEP*lev.xG).groupby(lev.game_id).sum()/lev.groupby('game_id').xG.sum(); a['L']=L; a['L']=a.L.fillna(a.L.mean())
    f=a.minutes_played/90
    a['vol']=KEEP*(a.sv-RX*f*a.L); a['cre']=KEEP*(a.cv-RA*f*a.L); a['vol_g']=KEEP*(a.npxg-RX*f); a['cre_g']=KEEP*(a.xa-RA*f)
    pw=won[won.who==who].set_index('season').n; a['pw_g']=0.; 
    for ss_,qq in a.groupby('season'): a.loc[qq.index,'pw_g']=(pw.get(ss_,0)-PWR*.6/3*qq.minutes_played.sum()/90)*PB*qq.minutes_played/qq.minutes_played.sum()
    a['pw']=a.pw_g*a.L; a['VAR']=a[['vol','cre','fin','pt','pw']].sum(1); a['VAR_g']=a[['vol_g','cre_g','fin_g','pt_g','pw_g']].sum(1); a['who']=who; allm.append(a.reset_index())
A=pd.concat(allm); comp=['vol','cre','fin','pt','pw']
for u,sfx in [('积分',''),('净胜球','_g')]:
    tab={}
    for who,q in A.groupby('who'):
        n=len(q); i=rng.integers(0,n,(4000,n)); mi=q.minutes_played.values; kk=rng.normal(1,KSE/KEEP,4000)
        r={c:90*q[c+sfx].sum()/mi.sum() for c in comp}; r['VAR']=90*q['VAR'+sfx].sum()/mi.sum()
        V=90*((q.vol+q.cre if not sfx else q.vol_g+q.cre_g).values[i].sum(1)*kk+(q.fin+q.pt+q.pw if not sfx else q.fin_g+q.pt_g+q.pw_g).values[i].sum(1))/mi[i].sum(1); r['ci']=list(np.percentile(V,[2.5,97.5])); r['mins']=int(mi.sum()); r['n']=n; r['total']=float(q['VAR'+sfx].sum()); tab[who]=(r,V)
    d=tab['Messi'][1]-tab['Ronaldo'][1]; print(u,{k:{a:(round(b,3) if not isinstance(b,list) else np.round(b,3).tolist()) for a,b in v[0].items()} for k,v in tab.items()},'diff',round(d.mean(),3),np.percentile(d,[2.5,97.5]).round(3),'P',(d>0).mean()); O[u]={k:v[0] for k,v in tab.items()}|dict(diff=float(d.mean()),ci=list(np.percentile(d,[2.5,97.5])),p=float((d>0).mean()))
# 每赛季
print(A.groupby(['who','season']).apply(lambda q:pd.Series(dict(VAR90=90*q.VAR.sum()/q.minutes_played.sum(),VARg90=90*q.VAR_g.sum()/q.minutes_played.sum(),mins=q.minutes_played.sum()))).round(3).unstack(0).to_string())
for w,q in A.groupby('who'):
    print(w,'点球 罚',int(q.pn.sum()),'进',int(q.pg.sum()),'替补预期进',round(q.pn.sum()*PB,1),'多进',round(q.pt_g.sum(),1),'| 运动战进球',int(q.npg.sum()),'总VAR净胜球',round(q.VAR_g.sum(),1),'总VAR积分',round(q.VAR.sum(),1)); O['pen_'+w]=dict(taken=int(q.pn.sum()),scored=int(q.pg.sum()),extra=float(q.pt_g.sum()),npg=int(q.npg.sum()))
# ---- 7. 进球含金量 ----
gd=s[(s.goal==1)&~s.pen].groupby('nm').agg(n=('dEP','size'),lev=('dEP','mean')); gd=gd[gd.n>=50]; allg=s[(s.goal==1)]
for nm in ['lionel messi','cristiano ronaldo']:
    p=s[(s.nm==nm)&(s.goal==1)&s.pen].dEP; r=gd.loc[nm]; pc=(gd.lev<r.lev).mean()*100; print('含金量',nm,'运动战每球',round(r.lev,3),'pct',round(pc,1),'n',int(r.n),'点球每球',round(p.mean(),3),len(p)); O['lev_'+nm]=dict(np=float(r.lev),pct=float(pc),pen=float(p.mean()),npen=len(p))
print('联赛平均每球',round(allg.dEP.mean(),3),'≥50球攻击手均值',round(gd.lev.mean(),3)); O['lev_all']=float(allg.dEP.mean())
# ---- 8. 用户举的例子：C罗打满、罚进点球、3-1 ----
g=A.merge(m.reset_index()[['game_id','date','home','away','hg','ag']],on='game_id'); g['gf']=np.where(g.side==1,g.hg,g.ag); g['gc']=np.where(g.side==1,g.ag,g.hg)
e=g[(g.who=='Ronaldo')&(g.gf==3)&(g.gc==1)&(g.minutes_played==90)&(g.pg>=1)]; print(e[['date','home','away','hg','ag','npg','ast','pg','pn','npxg','xa','vol','cre','fin','pt','pw','VAR','VAR_g']].round(2).to_string())
g['date']=g.date.dt.strftime('%Y-%m-%d'); g.to_pickle('data/var_matches.pkl'); json.dump(O,open('output/var.json','w'),ensure_ascii=False,default=float)
