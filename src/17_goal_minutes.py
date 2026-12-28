"""全生涯每个进球/助攻的分钟 -> data/ga_{who}.csv，并与逐场表核对"""
import re,html,pandas as pd
MO={m:i+1 for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}
def rows(w,k):
    h=open(f'data/raw/logs/ag_{w}-all-{k}.html',encoding='utf8').read(); t=re.sub(r'<(script|style).*?</\1>','',h,flags=re.S); t=html.unescape(re.sub(r'(\|\s*)+','|',re.sub(r'<[^>]+>','|',t))); out=[]
    P=list(re.finditer(r"\|(\d+|-)\|(\d+)(?:\+(\d+))?'\|(\d+)\|-\|(\d+)\|(Win|Draw|Loss)\|vs\|([^|]+)\|\(\|([HAN])\|\)\|",t))
    for i,m in enumerate(P):
        b=t[m.end():P[i+1].start() if i+1<len(P) else m.end()+400]; d=re.search(r'\|(\d+)(?:st|nd|rd|th) (\w{3}) (\d{4})\|([^|]+)\|',b)
        if not d: print('  无日期:',w,k,m[0][:60],b[:160]); continue
        q=b[:d.start()]
        out.append(dict(kind=k[:-1],no=m[1],min=int(m[2]),opp=m[7],ha=m[8],date=f'{d[3]}-{MO[d[2]]:02d}-{int(d[1]):02d}',comp=d[4],pen='Penalty' in q,fk='ree kick' in q,opta=('Opta assist' in q) if k=='assists' else True,desc=q[:80]))
    return out
for w in ('messi','ronaldo'):
    g=pd.DataFrame(rows(w,'goals')+rows(w,'assists')); g=g[(g.kind=='goal')|(g.no!='-')]; c=pd.read_csv(f'data/career_{w}.csv'); a=g.groupby(['date','kind']).size().unstack(fill_value=0); c=c.merge(a,left_on='date',right_index=True,how='left').fillna({'goal':0,'assist':0})
    print(w,g.kind.value_counts().to_dict(),'点球',int(g[g.kind=='goal'].pen.sum()),'逐场进球一致',(c.goals==c.goal).mean().round(4),'助攻一致',(c.assists==c.assist).mean().round(4),'非Opta助攻',int((~g.opta).sum())); g.to_csv(f'data/ga_{w}.csv',index=False)
