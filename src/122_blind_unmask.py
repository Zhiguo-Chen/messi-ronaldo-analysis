"""揭盲：读盲审者交回的抽样，对照代号，按《总审查方案》K3 判定。用法 122 盲审结果目录"""
import sys,json,numpy as np,pandas as pd; W=sys.argv[1]; K=pd.read_pickle('data/blind_key.pkl'); Z=np.load(f'{W}/draws.npz',allow_pickle=True); print({k:Z[k].shape for k in Z.files}); codes=[str(c) for c in Z['codes']]; inv={str(v):k for k,v in K['players'].items()}; tm=[inv[c] for c in codes]; nm=pd.read_csv('data/raw/tm/players.csv.gz',usecols=['player_id','name']).set_index('player_id').name; T=dict(zip(tm,range(len(tm)))); M,R,N=T[28003],T[8198],T[68290]
def ax(d): return d if d.shape[1]==len(codes) else d.T
D={k:ax(Z[k]) for k in('draws','creation','finishing') if k in Z.files}; O={}
t=pd.DataFrame({'球员':[nm.get(i,i) for i in tm],**{k:v.mean(0).round(3) for k,v in D.items()},'sd':D['draws'].std(0).round(3)}).sort_values('draws',ascending=False).reset_index(drop=True); print(t.to_string()); O['table']=t.values.tolist()
for l,(a,b) in {'梅西-C罗':(M,R),'梅西-内马尔':(M,N),'C罗-内马尔':(R,N)}.items():
    for k,d in D.items(): x=d[:,a]-d[:,b]; O[f'{l}|{k}']=[float(x.mean()),float(x.std()),float((x>0).mean()),*map(float,np.percentile(x,[2.5,97.5]))]; print(l,k,np.round(O[f'{l}|{k}'],3).tolist())
p=O['梅西-C罗|draws'][2]; O['K3']='方向相反或把握低于 75%：改为“分不出”' if p<.75 else '把握 75%–95%：说成“倾向”' if p<.95 else '把握不低于 95%：不影响（只能降级，不能升级）'; print('K3 判定',round(p,3),O['K3'])
rk=(-D['draws']).argsort(1).argsort(1)+1; O['rank']={n:[float(rk[:,j].mean()),*map(float,np.percentile(rk[:,j],[5,95]))] for n,j in(('梅西',M),('C罗',R),('内马尔',N))}; print('15 人里的名次',O['rank'])
try:
    r=json.load(open(f'{W}/results.json')); print('results.json 键',list(r)[:20])
except Exception as e: print(e)
json.dump(O,open('output/blind_review.json','w'),ensure_ascii=False,indent=0)
