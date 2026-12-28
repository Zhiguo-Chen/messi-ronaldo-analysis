"""转会冲击：球员离开/加盟后，球队下一季(相对均值回归预期)的净胜球变化；对照=身价前列的其他攻击手"""
import pandas as pd,numpy as np,json
c=pd.read_pickle('data/club_matches.pkl'); t=c.groupby(['league','club','season']).agg(gd=('gd','mean'),n=('gd','size'),ms=('y_ms','mean'),cid=('cid','first')).reset_index(); nx=t.copy(); nx['season']-=1; z=t.merge(nx,on=['league','club','season'],suffixes=('','2'))
Xf=lambda d:np.c_[np.ones(len(d)),d.gd,d.ms]; b=np.linalg.lstsq(Xf(z),z.gd2,rcond=None)[0]; z['chg']=z.gd2-Xf(z)@b; z['chg_ms']=z.ms2-np.polyval(np.polyfit(z.ms,z.ms2,1),z.ms); print('均值回归系数',b.round(2),'残差sd',z.chg.std().round(3))
ap=pd.read_csv('data/raw/tm/appearances.csv.gz',usecols=['game_id','player_id','player_club_id','goals','assists','minutes_played','competition_id']); g=pd.read_csv('data/raw/tm/games.csv.gz',usecols=['game_id','season']); ap=ap[ap.competition_id.isin(['ES1','GB1','IT1','FR1','L1'])].merge(g,on='game_id')
p=ap.groupby(['player_id','player_club_id','season'])[['goals','assists','minutes_played']].sum().reset_index(); p['ga']=p.goals+p.assists; A=p[(p.minutes_played>=1500)&(p.ga>=18)]
have=set(zip(p.player_id,p.player_club_id,p.season)); maxs=p.season.max(); nm=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','name']).set_index('player_id').name
lv=A[(A.season<maxs)&[(a,b_,s+1) not in have for a,b_,s in zip(A.player_id,A.player_club_id,A.season)]].merge(z,left_on=['player_club_id','season'],right_on=['cid','season']); lv['name']=lv.player_id.map(nm)
ot=lv[~lv.player_id.isin([28003,8198])]; print('对照：18+进球助攻的攻击手离队 n=',len(ot),'平均变化',ot.chg.mean().round(3),'se',(ot.chg.std()/len(ot)**.5).round(3),'sd',ot.chg.std().round(3))
O={'ctrl':dict(n=len(ot),mean=ot.chg.mean(),sd=ot.chg.std(),vals=ot.chg.round(3).tolist()),'ev':[]}
E=[('Ronaldo','离开','曼联 2009','Man United',2008),('Ronaldo','加盟','皇马 2009','Real Madrid',2008),('Ronaldo','离开','皇马 2018','Real Madrid',2017),('Ronaldo','加盟','尤文 2018','Juventus',2017),('Ronaldo','离开','尤文 2021','Juventus',2020),('Ronaldo','加盟','曼联 2021','Man United',2020),('Messi','离开','巴萨 2021','Barcelona',2020),('Messi','加盟','巴黎 2021','Paris SG',2020),('Messi','离开','巴黎 2023','Paris SG',2022)]
for w,k,l,cl,s in E:
    r=z[(z.club==cl)&(z.season==s)].iloc[0]; sg=1 if k=='加盟' else -1; pc=(ot.chg<r.chg).mean()*100; O['ev'].append(dict(who=w,kind=k,label=l,gd=r.gd,gd2=r.gd2,exp=r.gd2-r.chg,chg=r.chg,val=sg*r.chg,val_ms=sg*r.chg_ms)); print(w,k,l,f'净胜球/场 {r.gd:.2f}->{r.gd2:.2f} 回归预期 {r.gd2-r.chg:.2f} 他的价值={sg*r.chg:+.2f} (赔率版 {sg*r.chg_ms:+.2f})',f'离队对照百分位 {pc:.0f}' if k=='离开' else '')
for w in ['Messi','Ronaldo']: v=[e['val'] for e in O['ev'] if e['who']==w]; vm=[e['val_ms'] for e in O['ev'] if e['who']==w]; print(w,'平均',np.mean(v).round(3),'se',(z.chg.std()/len(v)**.5).round(3),'赔率版',np.mean(vm).round(3),'se',(z.chg_ms.std()/len(v)**.5).round(3)); O[w]=dict(mean=np.mean(v),se=z.chg.std()/len(v)**.5,mean_ms=np.mean(vm),se_ms=z.chg_ms.std()/len(v)**.5)
json.dump(O,open('output/transfers.json','w'),ensure_ascii=False,default=float)
