"""G4 复查：正文写的是“个人数据部分”，65 的实现把没有打乱的位置和年龄也算了进去。这里拆开"""
import sys; sys.path.insert(0,'src'); from bridge_lib import *
s=int(sys.argv[1]); tr=list(range(2014,s)); n=len(SETS['D']); O={}
def parts(F,o,g=None): Z=feats(s,tr,'D',shuffle=g); return score({s:Z[:,:n]@o['beta'][:n]}),score({s:Z[:,n:]@o['beta'][n:]})
F=Fit(tr,'D',False); O['真']=parts(F,F.solve(200,1000)); O['乱']=[]
for q in range(6): F=Fit(tr,'D',False,shuffle=np.random.default_rng(1000*s+q)); o=F.solve(200,1000); O['乱'].append((*parts(F,o),parts(F,o,np.random.default_rng(q))[0]))
pd.to_pickle(O,f'data/br_pl_{s}.pkl')
