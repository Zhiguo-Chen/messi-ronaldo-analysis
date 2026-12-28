"""29–35 岁：模型口径下，两人比强队替补多多少（和 132 的“模型比替补”同一算法，只换年龄窗口）"""
import re,io,contextlib,json; src=open('src/132_market_focal.py').read(); i=src.index("mb={w:"); i=src.rfind('\n',0,i)+1; buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src[:i])
S_,D_=SS,DD; O={}
for nm,fa in (('全生涯',lambda q:q.mins>=0),('29.5–35.7 岁',lambda q:(~q.pre)&q.age.between(29.4,35.7))):
    for w in('messi','ronaldo'):
        k=fa(S_[w]).values; v=(D_[w][k]*S_[w].mins[k].values[:,None]).sum(0)/S_[w].mins[k].sum(); O[f'{nm}|{w}']=[float(v.mean()),float((v-RD).mean()),int(k.sum())]; print(nm,w,'相对普通球员',round(v.mean(),3),'相对强队替补',round((v-RD).mean(),3),'赛季数',int(k.sum()))
json.dump(O,open('data/audit/ext2_age_sub.json','w'),ensure_ascii=False)
