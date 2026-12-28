"""探索（看过考试结果之后）：为什么名后卫答错；改成“在自己位置里排第几”会怎样"""
import io,contextlib,json
with contextlib.redirect_stdout(io.StringIO()): exec(open('src/48_exam_historic_run.py').read().split("def duel")[0])
print('榜单里各位置 上榜/人数',{p:(int(A[(A.pos==p)].L.sum()),int((A.pos==p).sum())) for p in PS}); A['s']=M['L2'].decision_function(A[F['L2']]); A['s1']=M['L1'].decision_function(A[F['L1']]); A['s0']=M['L0'].decision_function(A[F['L0']]); ref=A[A.tr&A.use]
for c in('s0','s1','s'): A['q'+c]=[(ref[ref.pos==p][c]<x).mean() for p,x in zip(A.pos,A[c])]
t=A.loc[te.index]; res={}
for c,nm in(('qs0','只看球队'),('qs1','加出场'),('qs','加进球')):
    x=t[c].values; h=lambda m:round(float((x[i[m]]>x[j[m]]).mean()+.5*(x[i[m]]==x[j[m]]).mean()),3); res[nm]=dict(全部=h(np.ones(len(i),bool)),名后卫对前锋=h((pos[i]=='DF')&(pos[j]=='FW')),同国家队=h(tm[i]==tm[j]))
print('位置内名次作分数:',res)
for k in HO[:2]:
    r=A[A.key==k].iloc[0]; print(r['name'],r.pos,{nm:f"{(1-(ref[ref.pos==r.pos][c]<r[c]).mean())*100:.1f}%" for c,nm in(('s0','只看球队'),('s1','加出场'),('s','加进球'))},'（在同位置球员里排前百分之几）')
b=A[A.key==HO[0]].copy(); b['pos']='DF'; b=feat(b); print('贝肯鲍尔按后卫',{nm:f"{(1-(ref[ref.pos=='DF'][c]<M[L].decision_function(b[F[L]])[0]).mean())*100:.1f}%" for c,L,nm in(('s0','L0','只看球队'),('s1','L1','加出场'),('s','L2','加进球'))})
json.dump(res,open('output/exam_explore.json','w'),ensure_ascii=False)
