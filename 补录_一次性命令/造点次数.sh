# 当时直接在终端里运行的原命令（仅抹去本机路径），只作记录
cd .
python3 - <<'E'
s=open('src/01_parse_history.py').read()
s=s.replace("pens=tag('pen(?:alty|alties|s)?(?: scored)?')","pens=(lambda x:int(x.group(1)) if x else 0)(re.search(r'\\|(\\d+)\\|pens?\\|goals?\\|',txt)),pens_missed=(lambda x:int(x.group(1)) if x else 0)(re.search(r'\\|(\\d+)\\|pens?\\|(?:missed|miss)',txt))")
open('src/01_parse_history.py','w').write(s)
E
python3 src/01_parse_history.py | grep -E "^(messi|ronaldo)"
python3 - <<'E'
import pandas as pd,re,collections
for w in ['messi','ronaldo']:
    c=pd.read_csv(f'data/career_{w}.csv'); k=collections.Counter()
    for t in c.tags.dropna(): k.update(re.findall(r'\|([^|\d]*(?:pen|miss|won)[^|]*)\|',t))
    print(w,k.most_common(8), 'bad',(c.pens>c.goals).sum(), c.pens_missed.sum())
P='<tmp>/probe/'
import html
h=open(P+'d_penalties-won.html',encoding='utf8').read(); h=re.sub(r'<(script|style).*?</\1>','',h,flags=re.S); t=re.sub(r'<[^>]+>','|',h); t=re.sub(r'(\|\s*)+','|',html.unescape(t))
for lab in sorted(set(re.findall(r'\|([^|]*)\|Penalties won\|\d{4}',t))): print(lab)
r=re.findall(r'\|(Messi|Ronaldo) \|([^|]*)\|Penalties won\|([^|]*)\|(\d+)',t); d=pd.DataFrame(r,columns=['who','scope','per','n']); d['n']=d.n.astype(int); print(d.groupby(['who','scope']).n.agg(['sum','size'])); d.to_csv('data/pens_won.csv',index=False)
print(d[d.scope.str.contains('League')|d.scope.str.contains('Season')].head(30).to_string())
i=t.find('Season Breakdown'); print(t[i:i+800] if i>0 else 'no season'); print(sorted(set(re.findall(r'\|([A-Z][A-Za-z ]{4,40})\|Penalties won',t))))
E
