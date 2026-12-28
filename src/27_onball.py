"""触球价值汇总：2015/16 西甲(同联赛同赛季)、近年大赛、历史名局里的百分位"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
a=pd.read_pickle('data/vaep_actions.pkl'); L=pd.concat([pd.read_pickle(f'data/sb_{k}_lu.pkl') for k in('hist','liga15')],ignore_index=True); L['mins']=(L.off-L.on).clip(0,120); a['v']=a.v.fillna(0)
P=a.pivot_table(index=['mid','pid'],columns='cat',values='v',aggfunc='sum',fill_value=0).reset_index(); X=L.merge(P,on=['mid','pid'],how='left').fillna(0); C=['传球','带球','防守','射门','点球']; X['open']=X[['传球','带球','防守','射门']].sum(axis=1); X['nonshot']=X[['传球','带球','防守']].sum(axis=1); O={}
def tab(q,mn):
    g=q.groupby(['pid','name'])[C+['open','nonshot','mins']].sum(); g['n']=q.groupby(['pid','name']).size(); g=g[g.mins>=mn]; 
    for c in C+['open','nonshot']: g[c]=g[c]/g.mins*90
    return g.reset_index()
WHO={'梅西':'Lionel Andr','C罗':'Cristiano Ronaldo dos','马拉多纳':'Diego Armando Maradona','贝肯鲍尔':'Franz.*Beckenbauer','克鲁伊夫':'Johan Cruyff','贝利':'son Arantes do Nascimento'}
g=tab(X[X.comp=='La Liga'],900); print('2015/16 西甲 人数',len(g))
for w in('梅西','C罗'):
    r=g[g.name.str.contains(WHO[w])].iloc[0]; O['liga_'+w]={c:float(r[c]) for c in C+['open','nonshot','mins']}|{'rk_'+c:int((g[c]>r[c]).sum()+1) for c in ['传球','带球','防守','射门','open','nonshot']}; print(w,{k:(round(v,3)) for k,v in O['liga_'+w].items()})
print(g.nlargest(10,'open')[['name','open','nonshot','射门','mins']].round(3).to_string())
# 逐场自助法：梅-罗 差值
q=X[X.comp=='La Liga']; rng=np.random.default_rng(1); M=[q[q.name.str.contains(WHO[w])] for w in('梅西','C罗')]
for c in('open','nonshot'):
    B=[]; 
    for _ in range(4000): s=[(lambda z:z[c].sum()/z.mins.sum()*90)(m.iloc[rng.integers(0,len(m),len(m))]) for m in M]; B.append(s[0]-s[1])
    O['liga_diff_'+c]=[float(np.mean(B)),*map(float,np.percentile(B,[2.5,97.5])),float((np.array(B)>0).mean())]; print('差值',c,np.round(O['liga_diff_'+c],3))
b=X[X.comp.isin(['FIFA World Cup','Copa America','UEFA Euro'])&X.season.isin(['2018','2022','2020','2024'])]; g=tab(b,270); print('近年大赛 人数',len(g))
for w in('梅西','C罗'): r=g[g.name.str.contains(WHO[w])].iloc[0]; O['intl_'+w]={c:float(r[c]) for c in C+['open','nonshot','mins','n']}|{'rk_open':int((g.open>r.open).sum()+1),'rk_nonshot':int((g.nonshot>r.nonshot).sum()+1),'N':len(g)}; print(w,{k:round(v,3) for k,v in O['intl_'+w].items()})
# 历史名局：同场所有首发(>=60')里的百分位
H=X[(X.comp!='La Liga')&~((X.comp.isin(['FIFA World Cup','Copa America','UEFA Euro']))&X.season.isin(['2018','2022','2020','2024']))&(X.mins>=60)&(X.pos!='Goalkeeper')].copy()
for c in('open','nonshot'): H['r_'+c]=H[c]/H.mins*90; H['pc_'+c]=H.groupby('mid')['r_'+c].rank(pct=True); H['k_'+c]=H.groupby('mid')['r_'+c].rank(ascending=False)
print('历史场次',H.mid.nunique(),sorted(H[H.season.isin(['1958','1962','1970'])&H.team.eq('Brazil')].name.unique()))
for w,p in WHO.items():
    q=H[H.name.str.contains(p)]; q=q[q.comp!='FIFA U20 World Cup']
    if len(q)==0: print(w,'无'); continue
    n=len(q); rr=np.random.default_rng(0).random((20000,n)).mean(1); O['hist_'+w]=dict(n=n,open=float(q.pc_open.mean()),nonshot=float(q.pc_nonshot.mean()),p=float((rr>=q.pc_open.mean()).mean()),top3=int((q.k_open<=3).sum()),passv=float(q['传球'].sum()/q.mins.sum()*90),carry=float(q['带球'].sum()/q.mins.sum()*90),dfn=float(q['防守'].sum()/q.mins.sum()*90),shot=float(q['射门'].sum()/q.mins.sum()*90)); print(w,{k:round(v,3) for k,v in O['hist_'+w].items()}); print(q[['comp','season','team','r_open','k_open','k_nonshot']].round(2).to_string(header=False))
json.dump(O,open('output/onball.json','w'),ensure_ascii=False)
