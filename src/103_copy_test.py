"""复制测试：同一字段多复制几份，合计会不会被抬高；“进球”出现在两步里，去掉或换成非点球进球差多少"""
import sys,os; sys.path.insert(0,'src'); sys.path.insert(0,os.environ.get('AUD','src')); from importlib import import_module; A=import_module('93_audit_fit'); from bridge_lib import *; import bridge_lib as B; from scipy.stats import norm
tr=list(range(2014,2025)); MF=import_module('67_bridge_focal'); fi=[IX[p] for p in FOC]; J=A.Base(tr); G=A.Base(tr,nofoc=False); W=MF.MIN[FOC].values; ks=[int(np.where(G.kp==j)[0][0]) for j in fi]; E=np.zeros((len(G.kp),3)); E[ks,range(3)]=1; IG=cho_solve(G.c,E)[ks]; D=SETS['D']; I=np.eye(len(D))
EXJ={s:A.Base(list(range(2014,s))) for s in range(2020,2025)}; FEX={s:{t:feats(t,list(range(2014,s)),'D') for t in range(2014,s+1)} for s in EXJ}
def go(nm,M,FT,FI,FX=None):
    r_=A.rot; o=J.fit({t:r_(FT[t],M) for t in tr}); g=G.fit({t:r_(FT[t],M) for t in tr}); r=np.zeros(len(PID)); r[G.kp]=G.kb-cho_solve(G.c,g['GrF']@o['f']); nz=o['nz']; Vb=o['s2']*cho_solve(o['cf'],np.eye(nz+4)[:,:nz])[:nz]; Zb=np.array([(W[:,j]/W[:,j].sum())@np.array([r_(FI[t],M)[fi[j]] for t in tr]) for j in range(3)]); m=.5*(Zb@o['beta']+r[fi]); V=.25*(Zb@Vb@Zb.T+o['s2']*IG)+.04*np.outer(m,m); d=m[0]-m[1]; sd=np.sqrt(V[0,0]+V[1,1]-2*V[0,1]); x=[];y=[]
    for s in EXJ: tt=list(range(2014,s)); F_=(FX or FEX)[s]; q=EXJ[s].fit({t:r_(F_[t],M) for t in tt}); a,b,_=score({s:.5*(r_(F_[s],M)@q['beta']+q['r'])}); x.append(a);y.append(b)
    print(f'{nm:22s}','造机会 梅/罗/内',np.round(m,3),'梅−罗',round(d,3),'±',round(sd,3),'把握',round(norm.cdf(d/sd),3),'| 考试相关',round(stat(np.concatenate(x),np.concatenate(y))[1],4))
FT={t:feats(t,tr,'D') for t in tr}; FI={t:MF.feats_in(t,tr,'D') for t in tr}; ix=D.index
go('主版本',I,FT,FI); go('xG 复制成 3 份',np.c_[I,I[:,[ix('npxg')]*2]],FT,FI); go('射门类 5 项各复制 3 份',np.c_[I,np.repeat(I[:,[ix(k) for k in('goals','npxg','sh','scash','tbox')]],2,axis=1)],FT,FI); go('传球类 8 项各复制 3 份',np.c_[I,np.repeat(I[:,[ix(k) for k in('assists','xa','kp','prgp','pf3','ppa','pdist','scapass')]],2,axis=1)],FT,FI)
go('去掉进球',np.delete(I,ix('goals'),1),FT,FI); go('去掉进球和助攻',np.delete(I,[ix('goals'),ix('assists')],1),FT,FI)
# 非点球进球代替进球
Zs=B.ZS; old=Zs['goals'].copy(),Zs['m_goals'].copy(); m=Z0.umin.fillna(0).values; v=Z0.npg.values/np.maximum(m,1)*90; ok=np.isfinite(v)&(m>0)&(Z0.g!='GK').values; out=np.full(len(Z0),np.nan)
for s in Z0.season.unique():
    k=ok&(Z0.season==s).values
    if k.sum()<300: continue
    mu=np.average(v[k],weights=m[k]); kk=k&(m>=900); out[k]=(v[k]-mu)/np.sqrt(np.average((v[kk]-np.average(v[kk],weights=m[kk]))**2,weights=m[kk]))
Zs['goals']=np.clip(out,-8,12); Zs['m_goals']=np.where(np.isfinite(out),m,0); FX={s:{t:feats(t,list(range(2014,s)),'D') for t in range(2014,s+1)} for s in EXJ}; go('进球改为非点球进球',I,{t:feats(t,tr,'D') for t in tr},{t:MF.feats_in(t,tr,'D') for t in tr},FX)
