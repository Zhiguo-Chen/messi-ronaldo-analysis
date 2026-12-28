"""历史卷，规则见 基准考试方案.md。先建数据；带参数 run 才训练考试"""
import sys,re,json,html,unicodedata,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); from exam_lib import *
nz=lambda s:unicodedata.normalize('NFKD',re.sub(r'\s*\(.*?\)','',s).replace('ø','o').replace('ł','l').replace('đ','d')).encode('ascii','ignore').decode().lower().replace('-',' ').strip()
src=open('src/19_legends.py').read().split('def caps')[0]; src=src.replace("d['ed']=eh","d['ed']=eh"); exec(src.replace("R[h]=A+z;R[a]=B-z","R[h]=A+z;R[a]=B-z;EL.append((A,B))").replace("eh=np.zeros(len(d))","eh=np.zeros(len(d));EL=[]")); d['eh'],d['ea']=np.array(EL).T
MAP={'West Germany':'Germany','East Germany':'German DR','Soviet Union':'Russia','South Korea':'South Korea','Republic of Ireland':'Republic of Ireland','FR Yugoslavia':'Serbia','China PR':'China','Serbia and Montenegro':'Serbia','Zaire':'DR Congo','Dutch East Indies':'Indonesia'}; wc=d[d.tournament=='FIFA World Cup']; rows=[]
for y in range(1950,2023,4):
    t=open(f'data/raw/wiki/squads/{y}_FIFA_World_Cup_squads.txt').read(); H=[(m.start(),re.sub(r'\[\[(?:[^\]|]*\|)?([^\]]*)\]\]|\{\{.*?\}\}',r'\1',m[1]).strip()) for m in re.finditer(r'(?m)^===\s*(.*?)\s*===\s*$',t)]+[(len(t),None)]; w=wc[wc.date.dt.year==y]; T0=set(w.home_team)|set(w.away_team)
    for (a,c),(b,_) in zip(H,H[1:]):
        c2=MAP.get(c,c); 
        if c2 not in T0: 
            if c and '{{nat fs' in t[a:b]: print('队名未对上',y,c)
            continue
        q=w[(w.home_team==c2)|(w.away_team==c2)].sort_values('date'); f=q.iloc[0]; el=f.eh if f.home_team==c2 else f.ea; gd=np.where(q.home_team==c2,q.gd,-q.gd)
        for l in re.findall(r'\{\{nat fs g? ?player.*',t[a:b])+re.findall(r'\{\{[Nn]ational football squad player.*',t[a:b]):
            nm=re.search(r'name\s*=\s*(.*?)(?=\|\s*\w+\s*=|\}\}$)',l); po=re.search(r'pos\s*=\s*(\w\w)',l); ag=re.search(r'\|(\d{4})\|(\d{1,2})\|(\d{1,2})\|(\d{4})\|(\d{1,2})\|(\d{1,2})',l); cp=re.search(r'caps\s*=\s*(\d+)',l); cl=re.search(r'club\s*=\s*(.*?)(?=\|\s*clubnat|\}\})',l)
            if not nm or not po: continue
            x=re.search(r'\[\[([^\]|]+)',nm[1]); n=x[1] if x else re.sub(r"\{\{.*?\}\}|'+",'',nm[1]); k=re.search(r'\[\[([^\]|]+)',cl[1]) if cl else None; rows.append(dict(y=y,team=c2,name=re.sub(r'\s*\(.*?\)','',n).strip(),n=nz(n),pos=po[1].upper(),by=int(ag[4]) if ag else np.nan,caps=float(cp[1]) if cp else np.nan,cap=int(bool(re.search(r'aptain|\(c\)|\{\{c\}\}',l))),club=(k[1] if k else (cl[1] if cl else '')).strip(),elo=el,mat=len(q),won=int((gd>0).sum())))
S=pd.DataFrame(rows); S['cs']=S.groupby(['y','club']).n.transform('size'); S['by']=S.by.fillna(S.y-26); S['key']=S.n+'|'+S.team; print('行',len(S),S.groupby('y').size().to_dict(),'缺出场数',S.caps.isna().mean().round(3))
gs=pd.read_csv('data/raw/intl/goalscorers.csv',parse_dates=['date']); gs=gs[gs.own_goal!=True]; gs['n']=gs.scorer.map(lambda x:nz(str(x))); gs['yr']=gs.date.dt.year
def build(lo,hi):
    q=S[S.y.between(lo,hi)].sort_values('y'); A=q.groupby('key').agg(name=('name','last'),n=('n','last'),team=('team','last'),pos=('pos',lambda x:x.mode().iloc[0]),by=('by','median'),nwc=('y','nunique'),y0=('y','min'),y1=('y','max'),caps=('caps','max'),cap=('cap','max'),cs=('cs','max'),elo=('elo','mean'),mat=('mat','sum'),won=('won','sum'),mm=('mat','max')).reset_index(); G=gs[gs.yr<=hi+1]; tg=G.groupby(['team','yr']).size(); pg=G.groupby(['team','n']).size(); A['g']=[pg.get((t,n),0) for t,n in zip(A.team,A.n)]; A['tg']=[sum(tg.get((t,y),0) for y in range(int(a)-3,int(b)+2)) for t,a,b in zip(A.team,A.y0,A.y1)]; A['gs']=A.g/(A.tg+5); A['lg']=np.log1p(A.g); A['caps']=A.caps.fillna(A.caps.median()); A['lc']=np.log1p(A.caps); A['lcs']=np.log(A.cs); A['age1']=A.y1-A.by; A['age0']=A.y0-A.by; return A[A.pos.isin(['DF','MF','FW'])].reset_index(drop=True)
t=html.unescape(re.sub('<[^>]+>','',open('data/raw/logs/rsssf_best-x-players-of-y.html',encoding='cp1252').read()))[:14000]; WS=[(int(a),nz(b),c) for a,b,c in re.findall(r'(?m)^.{0,85}?\s(\d{1,3})\. ([^\n(]+?) \(([^)\n]+)\)\s*$',t)]; A=build(1950,1998); rk={}
AL={'rivelino':'rivellino','falcao':'paulo roberto falcao','luigi riva':'gigi riva','george weah':'george weah'}
for r,n,c in WS:
    c0=[{'Soviet Union':'Russia'}.get(x,x) for x in c.split('/')]; m=A[A.n.isin([n,AL.get(n,n)])&A.team.isin(c0)]
    if len(m): rk[m.key.iloc[0]]=r
    else: print('榜单未在外场大名单中:',r,n,c)
A['rk']=A.key.map(rk); print('外场球员',len(A),'上榜',A.rk.notna().sum(),A[A.rk.notna()].pos.value_counts().to_dict()); A.to_pickle('data/exam_hist.pkl'); B=build(1950,2022); B.to_pickle('data/exam_hist_all.pkl'); print(A[A.name.isin(['Franz Beckenbauer','Gerd Müller','Pelé','Diego Maradona'])].round(2).to_string())
