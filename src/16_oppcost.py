"""机会成本：让他首发，队友少了多少射门/预期进球；不让他首发，球队损失多少"""
import pandas as pd,numpy as np,json
s=pd.read_pickle('data/c_s.pkl');ap=pd.read_pickle('data/c_ap.pkl');cm=pd.read_pickle('data/c_cm.pkl');m=pd.read_pickle('data/c_m.pkl'); V=json.load(open('output/var.json')); K=V['params']; O={}
n=s[~s.pen]; T=n.groupby(['game_id','side']).agg(tsh=('xG','size'),tg=('goal','sum')).reset_index(); cm=cm.merge(T,on=['game_id','side'],how='left').fillna({'tsh':0,'tg':0})
def fe(D,y):
    g=D.cid.astype(str)+'_'+D.season.astype(str); Z=D[['st','os','h','t',y]].astype(float); Z=(Z-Z.groupby(g).transform('mean')).values; X=Z[:,:4]; I=np.linalg.inv(X.T@X); b=I@X.T@Z[:,4]; e=Z[:,4]-X@b; k=4+g.nunique(); return float(b[0]),float(np.sqrt((I@(X.T*e**2)@X@I)[0,0]*len(e)/(len(e)-k)))
for w,nm,pid in [('Messi','lionel messi',28003),('Ronaldo','cristiano ronaldo',8198)]:
    q=ap[ap.player_id==pid]; w0=q.merge(m.reset_index()[['game_id','date']],on='game_id').groupby('cid').date.agg(['min','max']); D=cm.merge(q[['cid','season']].drop_duplicates(),on=['cid','season']); D=D[(D.date>=D.cid.map(w0['min']))&(D.date<=D.cid.map(w0['max']))].copy(); D['st']=D.game_id.isin(set(q[q.st==1].game_id)).astype(int)
    own=n[n.nm==nm].groupby('game_id').agg(osh=('xG','size'),oxg=('xG','sum'),og=('goal','sum')); D=D.join(own,on='game_id').fillna({'osh':0,'oxg':0,'og':0}); D['msh']=D.tsh-D.osh; D['mxg']=D.txg-D.oxg
    r={k:fe(D,y) for k,y in dict(team_shots=('tsh'),own_shots='osh',mate_shots='msh',team_xg='txg',own_xg='oxg',mate_xg='mxg').items()}; r['n1']=int(D.st.sum()); r['n0']=int((1-D.st).sum())
    G=n[n.game_id.isin(q.game_id)].merge(q[['game_id','side']],on=['game_id','side']); a=G[G.nm==nm]; b=G[G.nm!=nm]; op=lambda x:x[x.situation!='DirectFreekick']; r['xgps']=[float(a.xG.mean()),float(b.xG.mean())]; r['gps']=[float(a.goal.mean()),float(b.goal.mean())]; r['share']=len(a)/len(G); f=a[a.situation=='DirectFreekick']; r['fk']=[len(f),int(f.goal.sum()),float(f.xG.sum())]
    mins=q.minutes_played.sum(); r['gross_xg90']=float(90*(q.npxg.sum()+q.xa.sum())/mins); O[w]=r
    print(w,'首发/未首发',r['n1'],r['n0']); [print('  ',k,f'{v[0]:+.2f}±{v[1]:.2f}') for k,v in r.items() if isinstance(v,tuple)]; print('   射门占比',round(r['share'],3),'每脚xG 本人/队友',np.round(r['xgps'],3),'每脚进球 本人/队友',np.round(r['gps'],3),'直接任意球 次/进/xG',r['fk'],'个人 xG+xA/90',round(r['gross_xg90'],3))
O['repl']=K['RX']+K['RA']; print('替补 xG+xA/90',O['repl']); json.dump(O,open('output/oppcost.json','w'))
