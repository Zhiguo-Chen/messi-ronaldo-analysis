"""2012 年后，模型口径下两人比强队替补多多少（和临场赔率同一时段）"""
import json; src=open('src/132_market_focal.py').read(); i=src.index("mb={w:"); i=src.rfind('\n',0,i)+1; import io,contextlib; buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src[:i])
o={}
for w in('messi','ronaldo'): k=SS[w].s.between(2012,2022).values; v=(DD[w][k]*SS[w].mins[k].values[:,None]).sum(0)/SS[w].mins[k].sum(); o[w]=float((v-RD).mean()); print(w,round(o[w],3),int(k.sum()))
json.dump(o,open('data/audit/since2012.json','w'))
