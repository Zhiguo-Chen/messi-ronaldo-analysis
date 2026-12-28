import warnings; warnings.filterwarnings('ignore'); src=open('oc.py').read().split("for w in (15,30,45):")[0].replace("print('射门'","(lambda *a:0)('射门'"); exec(src)
own,opp,go=fut(I,30); f=z.assign(s=s,v=own-opp,go=go); f=f[f.d>25]
pts=e[e.ev=='Shot'].groupby('team').xg.sum()/e.groupby('team').m.nunique(); top=pts.sort_values().index[-10:]
for n,k in (('皇马',f.team==675),('巴萨',f.team==676),('射门xG最高的10队',f.team.isin(top)),('全部',f.team>0)):
    a,b=f.v[k&f.s],f.v[k&~f.s]; print(n,'射',len(a),round(a.mean(),4),'±',round(a.std()/len(a)**.5,4),' 传',len(b),round(b.mean(),4),'±',round(b.std()/len(b)**.5,4),'净进球 射',round(f.go[k&f.s].mean(),4),'传',round(f.go[k&~f.s].mean(),4))
