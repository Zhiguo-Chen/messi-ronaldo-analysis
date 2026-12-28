"""D4 参照：强队替补攻击手的影响力有多高；K2 梅西对内马尔：年龄项、同龄对照、总量"""
import sys,os,io,contextlib; sys.path.insert(0,'src'); from bridge_lib import *; OUT=os.environ.get('AUD','data/audit'); full=pd.read_pickle(f'{OUT}/fit_full.pkl')['主版本']; YR=list(range(2014,2025)); from importlib import import_module; MF=import_module('67_bridge_focal'); T=MF.T
f=T.fin(YR,120)[0].reindex(PID).fillna(0).values; a=pd.read_pickle('data/c_ap.pkl'); ng=pd.read_pickle('data/c_cm.pkl').groupby(['cid','season']).size().rename('ng').reset_index()
p=a.groupby(['player_id','cid','season']).agg(st=('st','sum'),mins=('minutes_played','sum'),npxg=('npxg','sum'),att=('att','first'),str=('str','first')).reset_index().merge(ng,on=['cid','season']); p['sh']=p.st/p.ng; p=p[p.player_id.isin(IX)&p.season.isin(YR)]; p['i']=p.player_id.map(IX); p['ch']=[full['all'][s][i] for s,i in zip(p.season,p.i)]; p['fi']=f[p.i]*p.npxg/p.mins.clip(lower=1)*90*p.season.map(T.FAC)
def lev(q): w=q.mins/q.mins.sum(); return round((q.ch*w).sum(),3),round((q.fi*w).sum(),3),len(q)
N=~p.player_id.isin(FOC); rp=p[p['att']&N&(p.str>=.9)&p.sh.between(.1,.5)]; print('强队替补攻击手 造机会/把握/人数',lev(rp)); print('强队主力攻击手(>70%)',lev(p[p['att']&N&(p.str>=.9)&(p.sh>.7)])); print('全部攻击手',lev(p[p['att']&N]),'全部外场',lev(p[N&(GV[p.i]!='GK')]))
for s0,s1 in((.7,9),(.9,9),(1.1,9)): print('  球队强度≥',s0,lev(p[p['att']&N&(p.str>=s0)&p.sh.between(.1,.5)]))
g=(rp.ch+rp.fi); w=rp.mins/rp.mins.sum(); mu=(g*w).sum(); print('替补合计',round(mu,3),'标准误',round(float(np.sqrt((w**2*(g-mu)**2).sum())),4)); pd.to_pickle(dict(ch=lev(rp)[0],fi=lev(rp)[1],n=len(rp)),f'{OUT}/repl.pkl')
# 位置、年龄两项给三人加减了多少
W=MF.MIN[FOC].values; nm=['梅西','C罗','内马尔']; nz=len(SETS['D']); 
for j in range(3):
    Zp=np.array([MF.feats_in(t,YR,'D')[IX[FOC[j]]] for t in YR]); z=(W[:,j]/W[:,j].sum())@Zp; print(nm[j],'位置+年龄项',round(.5*z[nz:]@full['beta'][nz:],3),'其中年龄',round(.5*z[-2:]@full['beta'][-2:],3),'出场加权平均年龄',round(float((W[:,j]/W[:,j].sum())@(np.array(YR)+.6-DOB[IX[FOC[j]]])),1),'联赛分钟',int(W[:,j].sum()))
src=open('src/69_bridge_career.py').read().split('# 夺冠贡献')[0]; buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src)
for a_,b_,lo,hi in(('messi','neymar',21.5,31.5),('messi','neymar',22,28),('messi','ronaldo',21.5,31.5),('messi','ronaldo',27,36)):
    for lab,fa in((f'同龄 {lo}–{hi}',lambda q:q.age.between(lo,hi)),): cmp(a_,b_,fa,lab)
print({w:S[w].query('21.5<=age<=31.5')[['s','mins']].sum().mins for w in S})
