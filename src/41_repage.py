"""用联合估计重算页面上依赖影响力的数字：没有他的夺冠概率、随机权重、2012 年后三种难度、单场榜"""
import json,re,io,contextlib,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
J=json.load(open('output/joint_est.json')); lv=dict(messi=J['m'],ronaldo=J['r'])
def patch(s):
    n=s.replace("d0,dse=sy['pool'][:2]",f"d0,dse={J['d']},{J['dse']}").replace("rng.normal(.214,.03,N)",f"rng.normal({J['mu']},{J['muse']},N)").replace("O=json.load(open('output/cwpa.json'))",f"O=json.load(open('output/cwpa.json'));O['lv']={lv}"); assert n!=s; return n
s34=patch(open('src/34_joint.py').read()).replace("open('output/joint.json','w')","open('output/joint_new.json','w')"); s35=open('src/35_joint_check.py').read().replace("open('src/34_joint.py').read()","S34").replace("rng.normal(.214,.03,N)",f"rng.normal({J['mu']},{J['muse']},N)").replace("output/joint_value.json","output/joint_value_new.json").replace("output/joint_rows.json","output/joint_rows_new.json")
for nm,s in(('34',s34),('35',s35)):
    b=io.StringIO(); 
    with contextlib.redirect_stdout(b): exec(s,dict(S34=s34,__name__='x'))
    print(nm,b.getvalue()[-1500:])
a,b=json.load(open('output/joint_rows.json')),json.load(open('output/joint_rows_new.json')); print('页面行数据是否不变',a==b)
z=pd.read_pickle('data/cwpa_final2.pkl'); O=json.load(open('output/cwpa.json')); z['u']=z.A1*z['shape']; z['c']=z.real-O['rho']*z.ex; T=[c for c in z.columns if c in('T','tot','A','C','kappa')]; print(T,O.keys()); print(z.columns.tolist())
old=z.u*z.who.map(O['lv'])+.22*z.c
if 'T' in z: print('复现旧单场值 最大差',float((old-z['T']).abs().max()))
z['T']=z.u*z.who.map(lv)+.22*z.c; z.to_pickle('data/cwpa_joint.pkl')
