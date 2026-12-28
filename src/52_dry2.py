"""第二轮试跑：西甲，规则见 触球价值方案_第二版.md"""
import sys,json; sys.path.insert(0,'src'); from onball_lib import *
G,A,P=tm(); X=pd.read_pickle('data/dry_liga.pkl'); R=pool(X,P,G); O=exam2(R); n4=json.load(open('output/dry_tech.json'))['players']; k=(len(R)/n4)**.5; se={c:round(O[c]['S2'][1]*k,4) for c in('甲','乙')}; print('西甲',len(R),'人 四联赛',n4,'人 推算标准误',se)
g={'对照都≤60%':all(O[c][b][0]<=.6 for c in('甲','乙') for b in('str','mins','ord')),'甲≥55%':O['甲']['S2'][0]>=.55,'乙≥55%':O['乙']['S2'][0]>=.55,'高价后卫对低价前锋≥55%':O['高价后卫对低价前锋']['S2'][0]>=.55,'标准误≤3点':max(se.values())<=.03}; print('放行条件',g,'=> 放行' if all(g.values()) else '=> 不放行'); json.dump(dict(O=O,se=se,gate=g),open('output/dry2.json','w'),ensure_ascii=False)
