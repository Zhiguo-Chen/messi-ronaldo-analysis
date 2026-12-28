"""把 output/audit.json 填进 src/page_template.html，生成 output/index.html。旧版见 src/superseded/"""
import json
D=json.load(open('output/audit.json')); D['gap']=[g+[c] for g,c in zip(D['gap'],('0.069','0.069','0.068','0.064','0.060'))]; D.pop('corr',None)   # 末列：考试赛季预测准度，来自 94_overlap.py
X=json.load(open('data/audit/ext_m4.json')); Y=json.load(open('data/audit/ext2_calib.json')); D['gap']=[g+[sorted(Y[f'把握|{l}|{k}'] for l in('已知','全部未首发'))] for g,k in zip(D['gap'],('主版本','主成分','去高相关','七主题','五项'))]; Q=json.load(open('data/audit/pooled.json')); ix=[i for i,g in enumerate(Q['G']) if -3.001<=g<=16.001 and i%2==0]; D['pool']=dict(g=[round(Q['G'][i],2) for i in ix],**{w:dict(r=[round(Q['R']['三把合并（主）|'+w][k],3) for k in(2,4,5,6,7)],c=[[round(Q['C'][n+'|'+w][i],3) for i in ix] for n in('三把合并（主）','模型','赔率','比分')]) for w in('messi','ronaldo')})   # 外部审查：按赔率校准后的把握（135）、冠军数附注（151）
D.pop('title',None)
for k in('expected','pens','age'): D.pop(k,None)
t=open('src/page_template.html',encoding='utf8').read(); assert t.count('/*DATA*/null')==1 and '@@' not in t; open('output/index.html','w',encoding='utf8').write(t.replace('/*DATA*/null',json.dumps(D,ensure_ascii=False,separators=(',',':')))); print('output/index.html',len(t))
