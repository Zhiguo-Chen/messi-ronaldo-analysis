"""奖杯权重：(b) 金球奖得票的显示偏好"""
import json,re,pandas as pd,numpy as np
D=json.load(open('data/raw/wiki/ballon.json')); NAT={'WC':{1998:'France',2002:'Brazil',2006:'Italy',2010:'Spain',2014:'Germany',2018:'France',2022:'Argentina'},'NT':{1996:['Germany'],2000:['France'],2004:['Greece','Brazil'],2008:['Spain'],2012:['Spain'],2016:['Portugal','Chile'],2021:['Italy','Argentina'],2024:['Spain','Argentina'],1995:['Uruguay'],1997:['Brazil'],1999:['Brazil'],2001:['Colombia'],2007:['Brazil'],2011:['Uruguay'],2015:['Chile'],2019:['Brazil']}}
CD=dict(ARG='Argentina',BRA='Brazil',FRA='France',ITA='Italy',ESP='Spain',GER='Germany',POR='Portugal',CHI='Chile',CHL='Chile',GRE='Greece',URU='Uruguay',URY='Uruguay',COL='Colombia',PRT='Portugal',DEU='Germany')
CL=dict(zip(range(1995,2025),'Ajax|Juventus|Dortmund|Real Madrid|Manchester United|Real Madrid|Bayern|Real Madrid|Milan|Porto|Liverpool|Barcelona|Milan|Manchester United|Barcelona|Inter|Barcelona|Chelsea|Bayern|Real Madrid|Barcelona|Real Madrid|Real Madrid|Real Madrid|Liverpool|Bayern|Chelsea|Real Madrid|Manchester City|Real Madrid'.split('|')))
S=lambda s:dict(zip(range(1995,2025),s.split('|')))
LG=[S('Real Madrid|Atl.tico Madrid|Real Madrid|Barcelona|Barcelona|Deportivo|Real Madrid|Valencia|Real Madrid|Valencia|Barcelona|Barcelona|Real Madrid|Real Madrid|Barcelona|Barcelona|Barcelona|Real Madrid|Barcelona|Atl.tico Madrid|Barcelona|Barcelona|Real Madrid|Barcelona|Barcelona|Real Madrid|Atl.tico Madrid|Real Madrid|Barcelona|Real Madrid'),S('Blackburn|Manchester United|Manchester United|Arsenal|Manchester United|Manchester United|Manchester United|Arsenal|Manchester United|Arsenal|Chelsea|Chelsea|Manchester United|Manchester United|Manchester United|Chelsea|Manchester United|Manchester City|Manchester United|Manchester City|Chelsea|Leicester|Chelsea|Manchester City|Manchester City|Liverpool|Manchester City|Manchester City|Manchester City|Manchester City'),S('Juventus|Milan|Juventus|Juventus|Milan|Lazio|Roma|Juventus|Juventus|Milan|Juventus|Inter|Inter|Inter|Inter|Inter|A\\.?C\\.? Milan|Juventus|Juventus|Juventus|Juventus|Juventus|Juventus|Juventus|Juventus|Juventus|Inter|A\\.?C\\.? Milan|Napoli|Inter'),S('Dortmund|Dortmund|Bayern|Kaiserslautern|Bayern|Bayern|Bayern|Dortmund|Bayern|Werder|Bayern|Bayern|Stuttgart|Bayern|Wolfsburg|Bayern|Dortmund|Dortmund|Bayern|Bayern|Bayern|Bayern|Bayern|Bayern|Bayern|Bayern|Bayern|Bayern|Bayern|Leverkusen')]
CUP=[S('Deportivo|Atl.tico Madrid|Barcelona|Barcelona|Valencia|Espanyol|Zaragoza|Deportivo|Mallorca|Zaragoza|Betis|Espanyol|Sevilla|Valencia|Barcelona|Sevilla|Real Madrid|Barcelona|Atl.tico Madrid|Real Madrid|Barcelona|Barcelona|Barcelona|Barcelona|Valencia|XX|Barcelona|Betis|Real Madrid|Athletic'),S('Everton|Manchester United|Chelsea|Arsenal|Manchester United|Chelsea|Liverpool|Arsenal|Arsenal|Manchester United|Arsenal|Liverpool|Chelsea|Portsmouth|Chelsea|Chelsea|Manchester City|Chelsea|Wigan|Arsenal|Arsenal|Manchester United|Arsenal|Chelsea|Manchester City|Arsenal|Leicester|Liverpool|Manchester City|Manchester United'),S('Juventus|Fiorentina|Vicenza|Lazio|Parma|Lazio|Fiorentina|Parma|A\\.?C\\.? Milan|Lazio|Inter|Inter|Roma|Roma|Lazio|Inter|Inter|Napoli|Lazio|Napoli|Juventus|Juventus|Juventus|Juventus|Lazio|Napoli|Juventus|Inter|Inter|Juventus'),S('Gladbach|Kaiserslautern|Stuttgart|Bayern|Werder|Bayern|Schalke|Schalke|Bayern|Werder|Bayern|Bayern|N.rnberg|Bayern|Werder|Bayern|Schalke|Dortmund|Bayern|Bayern|Wolfsburg|Bayern|Dortmund|Frankfurt|Bayern|Bayern|Dortmund|Leipzig|Leipzig|Leverkusen')]
R=[]
for t,x in D.items():
    y=int(t[:4]); rows=re.split(r'\n\|-+.*',x); seen=set()
    for r in rows:
        lk=re.findall(r'\[\[([^\]|]+)(?:\|([^\]]+))?\]\]',r); lk=[a for a,b in lk if not a.startswith(('File','Category'))]
        if len(lk)<2 or len(r)>1500: continue
        fl=re.findall(r'\{\{\s*(fb|flag|flagu|flagicon|flagdeco|fbaicon|fbicon|flagathlete|nft|sortname)\s*\|([^}|]+)',r); nat=[c.strip() for k,c in fl if k not in('fbaicon','sortname')]; nat=CD.get(nat[0],nat[0]) if nat else None
        pt=re.search(r'([\d.]+)\s*%',r); cells=re.split(r'\|\||\n\|',r); pts=float(pt[1]) if pt else None
        if pts is None:
            for c in cells[::-1]:
                m=re.fullmatch(r"\s*(?:[a-z\"=\- :;#0-9]+\|)?\s*'*([\d,]+)'*\s*",c)
                if m: pts=float(m[1].replace(',','')); break
        rk=re.search(r'\|\s*(?:[^|\n]*\|)?\s*\'*(\d+)',r)
        if pts is None or nat is None or lk[0] in seen or pts<=0: continue
        seen.add(lk[0]); club=' '.join(lk[1:]); hit=lambda dct,yy:bool(dct.get(yy) and re.search(dct[yy],club) and not(dct[yy]=='Milan' and 'Inter' in club) and not(dct[yy]=='Inter' and 'Inter' not in club))
        R.append((y,lk[0],nat,club,pts,NAT['WC'].get(y)==nat,nat in NAT['NT'].get(y,[]),hit(CL,y),any(hit(l,y) for l in LG),any(hit(l,y) for l in CUP)))
d=pd.DataFrame(R,columns='y pl nat club pts WC NT CL LG CUP'.split()); d=d[d.y.isin([*range(1995,2016),2017])&~d.pl.str.contains('F\\.C|association football|CF$')]; print(d[d.y.isin([1998,2010,2014])].groupby('y').head(6).drop(columns='club').to_string()); print('年份',d.y.nunique(),'候选人',len(d),d.groupby('y').size().to_dict()); print(d[d.y.isin([2006,2022])].groupby('y').head(4).to_string()); print('各冠军人次',d[['WC','NT','CL','LG','CUP']].sum().to_dict())
d['l']=np.log(d.pts/d.groupby('y').pts.transform('sum')); V=['WC','CL','NT','LG','CUP']; d['MR']=d.pl.str.contains('Messi|Cristiano Ronaldo')*1.
def fit(q,v): X=q[v].astype(float); X=(X-X.groupby(q.y).transform('mean')).values; Y=(q.l-q.groupby('y').l.transform('mean')).values; return np.linalg.lstsq(X,Y,rcond=None)[0]
rng=np.random.default_rng(0); O={}
for nm,v in(('基本',V),('控制梅罗',V+['MR'])):
    b=fit(d,v); ys=d.y.unique(); gy={y:q for y,q in d.groupby('y')}; B=[]
    for _ in range(2000): s=rng.choice(ys,len(ys)); q=pd.concat([gy[y].assign(y=i) for i,y in enumerate(s)]); B.append(fit(q,v))
    B=np.array(B); O[nm]={k:[float(b[i]),*map(float,np.percentile(B[:,i],[2.5,97.5]))] for i,k in enumerate(v)}; print(nm,{k:np.round(z,2).tolist() for k,z in O[nm].items()},'WC>CL 概率',(B[:,0]>B[:,1]).mean().round(3),'CL>LG',(B[:,1]>B[:,3]).mean().round(3))
O['n']=len(d); O['years']=int(d.y.nunique()); json.dump(O,open('output/ballon.json','w'),ensure_ascii=False)

# (a) 稀缺度：固定强度的顶级球队，一个生涯(15 季、4 届世界杯、4 届洲际杯)预期几座
V=json.load(open('output/value.json'))['ref']; n=json.load(open('output/scar_nt.json')); S=dict(league=V['league']*15,cl=V['cl']*15,wc=n['wc']*4,cont=n['cont']*4); W={k:S['league']/v for k,v in S.items()}; print('稀缺度 预期座数',{k:round(v,2) for k,v in S.items()},'相对联赛',{k:round(v,1) for k,v in W.items()}); O['scar']=S; json.dump(O,open('output/ballon.json','w'),ensure_ascii=False)
