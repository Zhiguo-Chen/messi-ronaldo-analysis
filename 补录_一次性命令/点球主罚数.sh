# 当时直接在终端里运行的原命令（仅抹去本机路径），只作记录
S=<tmp>/self; cd .; python3 -I - <<'E'
import re,html,csv,collections
p='<tmp>/self/web/pen.html'; t=open(p,encoding='utf8').read(); x=re.sub(r'<(script|style)[^>]*>.*?</\1>',' ',t,flags=re.S); x=re.sub(r'<[^>]+>','|',x); x=html.unescape(re.sub(r'(\|\s*)+','|',x)); x=re.sub(r'\s*\|\s*','|',x)
R=re.findall(r'(Messi|Ronaldo)\|([^|]+)\|Penalties\|([^|]+)\|(\d+)\|/\|(\d+)\|',x); T=re.findall(r'(Messi|Ronaldo)\|([^|]+?) Penalties\|(\d+)\|/ ?\|(\d+)\|',x); print(len(R),collections.Counter((a,b) for a,b,*_ in R)); print(T)
with open('<tmp>/self/pens_taken.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['who','scope','per','scored','taken']); w.writerows(R)
s=collections.defaultdict(lambda:[0,0])
for a,b,c,d,e in R: s[a,b][0]+=int(d); s[a,b][1]+=int(e)
for k,v in s.items(): print(k,v,round(v[0]/max(v[1],1),3))
for k in('League','Champions League','International'): print(k,[(a,c,d,e) for a,b,c,d,e in R if b==k][:60])
E
