"""外部审查补充：把三位主角放到其他顶尖攻击手的“模型—赔率”关系里，看偏离多少（2014 年后，参照都是他自己的替补）"""
import sys; sys.path.insert(0,'src'); src=open('src/131_market_stars.py').read().split("O={}; tab=[]")[0]; exec(src)
S0=pd.read_pickle(f'{OUT}/ext_stars.pkl'); fi=np.nan_to_num(pd.read_pickle(f'{OUT}/fit_2024.pkl')['fin']); fi[[IX[p] for p in FOC]]=full['fin'][0] if 'fin' in full else 0; V={s:full['主版本']['all'][s]+fi for s in range(2014,2025)}
kk=['已知','替补席','其他']; e=diffs(S0,kk).dropna(); k=(e.w*e.dm*e.da).sum()/(e.w*e.da**2).sum(); hi=e[e.da>=.15]; print('其他顶尖攻击手：斜率',round(k,2),'；模型差 ≥.15 的',len(hi),'人季，模型',round((hi.w*hi.da).sum()/hi.w.sum(),3),'赔率',round((hi.w*hi.dm).sum()/hi.w.sum(),3))
for p,n in zip(FOC,('梅西','C罗','内马尔')):
    for lab,q in (('全部未首发',kk),('已知',['已知'])):
        f=diffs(rows(p,range(2014,2025),V),q).dropna(); a,b=(f.w*f.da).sum()/f.w.sum(),(f.w*f.dm).sum()/f.w.sum(); print(n,lab,'模型说的差',round(a,3),'赔率',round(b,3),'按规律应为',round(a*(k if lab=='全部未首发' else .73),3))
