"""复核审查意见：F1 逐脚净值、F11 2014 年前的来源、F12 在场证据方向、同龄且都有射门数据的比较"""
import sys,os,io,contextlib,json; sys.path.insert(0,'src'); OUT=os.environ.get('AUD','data/audit'); src=open('src/69_bridge_career.py').read().split('# 夺冠贡献')[0]; buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src)
O1={}
# F12：个人数据部分与“看不见的部分”
V=Fit(YR,'D',False); od_=V.solve(200,1000); FT=feats(2018,YR,'D') if False else None
print('focal 输出键',[k for k in O.keys()]); print({k:(np.round(O[k],3).tolist() if not isinstance(O[k],dict) else '…') for k in O if k in('ch','zb','r','fin','per_split','split')})
# F11：2014 年以前差距的来源
for w in('messi','ronaldo'):
    q=S[w][S[w].pre]; m=q.mins.values; print(w,'2014 前 创造',round(np.average(q.ch,weights=m),3),'把握',round(np.average(q.fin,weights=m),3))
def cmp2(fa):
    x,y=[(D[w][fa(S[w]).values]*S[w].mins[fa(S[w])].values[:,None]).sum(0)/S[w].mins[fa(S[w])].sum() for w in('messi','ronaldo')]; d=x-y; c=[np.average(S[w].ch[fa(S[w])],weights=S[w].mins[fa(S[w])]) for w in('messi','ronaldo')]; return [round(float(v),3) for v in(x.mean(),y.mean(),d.mean(),d.std(),(d>0).mean(),c[0],c[1])]
for nm,fa in(('同龄且都有射门数据 29.5–35.7 岁',lambda q:(~q.pre)&q.age.between(29.4,35.7)),('27–36 岁（含少量推算）',lambda q:q.age.between(27,36.3)),('同在西甲且都有射门数据 2014–2017',lambda q:q.s.between(2014,2017))): O1[nm]=cmp2(fa); print(nm,'梅/罗/差/sd/把握/创造梅/创造罗',O1[nm])
json.dump(O1,open(f'{OUT}/age_same.json','w'),ensure_ascii=False)
