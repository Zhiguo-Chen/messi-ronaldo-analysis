"""把握机会（按射门次数预期）：用 2014/15–2019/20 定收缩量 k；每季用其他赛季预测。不看考试赛季"""
import sys; sys.path.insert(0,'src'); import pandas as pd,numpy as np
AY,BY=.21,.048
def table(D):   # D: 列 id,s,g(非点球进球),on(射正含进球),off(其他射门)
    D=D.copy(); D['x0']=AY*D.on+BY*D.off; D['x']=D.x0*D.s.map(D.groupby('s').g.sum()/D.groupby('s').x0.sum()); return D
def pred(D,k,rec=.75):
    X=[];Y=[]
    for s in sorted(D.s.unique()):
        q=D[D.s!=s]; w=rec**(abs(q.s-s)-1); a=pd.DataFrame(dict(id=q.id,g=q.g*w,x=q.x*w)).groupby('id').sum(); f=(a.g+k)/(a.x+k)-1; t=D[(D.s==s)&D.id.isin(f.index)]; v=np.sqrt(np.maximum(t.x,.3)); X.append((f.reindex(t.id).values*t.x/v).values); Y.append(((t.g-t.x)/v).values)
    x,y=np.concatenate(X),np.concatenate(Y); b=x@y/(x@x); return b,np.sqrt(((y-b*x)**2).mean()/(x@x)),len(x)
if __name__=='__main__':
    s=pd.read_pickle('data/shots.pkl'); pen=s.situation.eq('Penalty') if 'situation' in s else s.pen; s=s[~pen&s.season.between(2014,2019)&(s.result!='OwnGoal')]; nm='player_id' if 'player_id' in s else ('pid' if 'pid' in s else 'player'); s=s[~s.player.isin(['Lionel Messi','Cristiano Ronaldo','Neymar'])] if 'player' in s else s
    D=table(s.assign(on=s.result.isin(['Goal','SavedShot'])*1,g=(s.result=='Goal')*1).assign(off=lambda q:1-q.on).groupby([nm,'season'])[['g','on','off']].sum().reset_index().set_axis(['id','s','g','on','off'],axis=1))
    for k in(10,20,30,40,60,80,120,200): print('k',k,'斜率 %.3f ± %.3f 样本 %d'%pred(D,k))
