import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'src'); from bridge_lib import *
import json; Y=list(range(2014,2023))
for fs,lb in (('C',1000),('C',50),('D',1000)):
    F=Fit(Y,fs,False); o=F.solve(200,lb); n=names(fs); b=pd.Series(o['beta'],n); V=cho_solve(o['cf'],np.eye(F.nF))[:F.nz,:F.nz]*o['s2']; se=pd.Series(np.sqrt(np.diag(V)),n); Z=sum(feats(t,Y,fs)[[IX[28003],IX[8198]]] for t in Y)/len(Y); print(fs,lb); print(pd.DataFrame(dict(价=b,误差=se,梅西z=Z[0],C罗z=Z[1],梅西分=.5*b*Z[0],C罗分=.5*b*Z[1])).loc[['goals','npxg','sh','assists','xa']+(['tbox','scash'] if fs=='D' else [])].round(4).to_string())
