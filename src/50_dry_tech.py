"""试跑·技术：四个联赛各抽 10 场，只查下载、解析、匹配，不算任何球员成绩"""
import sys,os,time,json,importlib,numpy as np,pandas as pd; sys.path.insert(0,'src'); from onball_lib import *; from concurrent.futures import ProcessPoolExecutor; sb=importlib.import_module('18_statsbomb')
if __name__=='__main__':
    G,A,P=tm(); J=[]; MM={}; rng=np.random.default_rng(50)
    for l in('2_27','12_27','9_27','7_27'): MM[l]=matches(l); J+=[(int(m),l,'2015/2016') for m in rng.choice(MM[l].mid.values,10,replace=False)]
    t=time.time()
    with ProcessPoolExecutor(6) as ex: r=list(ex.map(sb.one,J))
    dt=time.time()-t; bad=sum(x is None for x in r); a=pd.DataFrame([z for x in r if x for z in x[0]],columns='mid period t poss team pid type x y ex ey ok xg goal sp'.split()); L=pd.DataFrame([z for x in r if x for z in x[1]],columns='mid comp season pid name team on off pos'.split()); L['mins']=(L.off-L.on).clip(0,120)
    for c in('type','team'): a[c]=a[c].astype('category')
    a.to_pickle('data/sb_dry40.pkl'); mb=os.path.getsize('data/sb_dry40.pkl')/1e6; N=sum(map(len,MM.values())); print(f'下载 {len(J)} 场 失败 {bad} 用时 {dt:.0f}s 动作 {len(a)} 文件 {mb:.1f}MB | 全量 {N} 场推算 {dt/len(J)*N/60:.1f} 分钟 {mb/len(J)*N:.0f}MB'); print('每场动作',a.groupby('mid').size().describe()[['min','50%','max']].tolist(),'每场出场人数',L.groupby('mid').size().describe()[['min','max']].tolist())
    for l in MM:
        q=names(L[L.comp==l].copy(),MM[l],G,A,TM[l]); T,g=link(MM[l],G,TM[l]); print(l,'场次对上',sum(pd.notna(list(g.values()))),'/',len(g),'球队',len(T),'分钟匹配',round(float(q.mins[q.tm>0].sum()/q.mins.sum()),4),'未匹配',q[q.tm<0].name.tolist()[:6])
    # 四个联赛的主考题数量（只用身价、年龄、出场，不碰触球数据）
    tot=0; np_=0
    for l in MM:
        T,g=link(MM[l],G,TM[l]); q=A[A.game_id.isin([x for x in g.values() if pd.notna(x)])&A.player_club_id.isin(T.values)]; z=q.groupby(['player_id','player_club_id']).minutes_played.sum().reset_index(name='mins').sort_values('mins').drop_duplicates('player_id',keep='last').set_index('player_id'); z=z.join(P); z=z[(z.mins>=900)&z.position.isin(PS)&z.mv.notna()&z.age.notna()].rename(columns={'player_club_id':'club','position':'pos'}); i,j=pairs(z); k=(z.pos.values[i]=='Defender')&(z.pos.values[j]!='Defender'); print(l,'合格球员',len(z),'主考题',len(i),'其中名后卫对中前场',int(k.sum())); tot+=len(i); np_+=len(z)
    json.dump(dict(n=N,bad=bad,min=dt/len(J)*N/60,mb=mb/len(J)*N,pairs=tot,players=np_),open('output/dry_tech.json','w'))
