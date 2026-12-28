"""收缩量 k 细调；净额系数：首发者“把握机会”之和，能多大程度变成球队（进球差 − 机会差）。只用开发赛季"""
import sys; sys.path.insert(0,'src'); from era_lib import *; from importlib import import_module; T=import_module('74_era_fin')
def etab(): q=Q[(Q.g!='GK')]; return T.table(pd.DataFrame(dict(id=q.i,s=q.s,g=q.goals,on=q.son+q.goals,off=q.soff+q.blocked,n=q.n)))
def fin_rate(D,s,k,rec=.75,incl=False):
    """每人每场首发的“把握机会”净胜球：f × 场均预期进球"""
    q=D if incl else D[D.s!=s]; w=rec**np.maximum(abs(q.s-s)-(0 if incl else 1),0); a=pd.DataFrame(dict(id=q.id,g=q.g*w,x=q.x*w,n=q.n*w)).groupby('id').sum(); f=(a.g+k)/(a.x+k)-1; v=np.zeros(len(PID)); v[a.index.values]=(f*(a.x+.1*5)/(a.n+5)).values; return v
def sc2(v,s):
    global Y; import era_lib as L; old=L.Y; L.Y=np.where(OK,(M.hg-M.ag).values-old,0.); r=L.score(v,s); L.Y=old; return r
if __name__=='__main__':
    s=pd.read_pickle('data/shots.pkl'); s=s[(s.situation!='Penalty')&s.season.between(2014,2019)&(s.result!='OwnGoal')&~s.player.isin(['Lionel Messi','Cristiano Ronaldo','Neymar'])]; D=T.table(s.assign(on=s.result.isin(['Goal','SavedShot'])*1,g=(s.result=='Goal')*1).assign(off=lambda q:1-q.on).groupby(['player','season'])[['g','on','off']].sum().reset_index().set_axis(['id','s','g','on','off'],axis=1))
    for k in(4,6,7,8,9): print('k',k,'斜率 %.3f ± %.3f'%T.pred(D,k)[:2])
    # 只看攻击量大的球员，避免后卫主导
    big=D.groupby('id').x.sum(); D2=D[D.id.isin(big[big>=15].index)]
    for k in(8,15,25,40): print('  射门多的球员 k',k,'斜率 %.3f ± %.3f 样本 %d'%T.pred(D2,k))
    Et=etab(); D3=Et[Et.s.isin([2014,2015])]
    for k in(8,15,25,40):
        a=summ([sc2(fin_rate(Et,t,k),t) for t in(2014,2015)],B=1000); print('  净额系数 k',k,'斜率',round(a['slope'],3),np.percentile(a['sl'],[2.5,97.5]).round(2),'相关',round(a['corr'],4))
