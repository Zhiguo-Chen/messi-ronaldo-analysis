"""复用原脚本，只换人名和输出路径。用法 {var|out|outfull|intl}"""
import sys,re,pandas as pd,numpy as np; k=sys.argv[1]
def sub(s,*ab):
    for a,b in ab: assert a in s,a; s=s.replace(a,b)
    return s
def caps():
    t=open('data/raw/logs/rsssf_neymar-intlg.html',encoding='cp1252',errors='replace').read(); o=[]
    for l in t.split('\n'):
        m=re.match(r'\s*(\d{1,3})\s+(.*?)\s*(\d{1,2})-\s*(\d{1,2})-(\d\d)\s+(.*)',l)
        if m and int(m[1])==len(o)+1:
            z=m[2].split(); c=re.search(r'\d+-\d+\s*(?:\[\d\])?\s*(.*)$',m[6])[1].strip(); o.append((int(m[1]),int(z[0]) if len(z)==2 else 0,pd.Timestamp(2000+int(m[5]),int(m[4]),int(m[3])),c))
    c=pd.DataFrame(o,columns='cap goals date c'.split()); c['comp']=c.c.map({'World Cup Qualifier':'World Cup Qualifier','World Cup':'World Cup','Copa América':'Copa America','Confederations Cup':'Confederations Cup'}).fillna('International Friendly'); return c
if k=='var':
    s=sub(open('src/08b_var.py').read(),("('Ronaldo',8198)","('Neymar',68290)"),("('Ronaldo','cristiano ronaldo',8198)","('Neymar','neymar',68290)"),("'cristiano ronaldo'","'neymar'"),("tab['Ronaldo']","tab['Neymar']"),("allm=[]","won=won.iloc[:0]; allm=[]"),("data/var_matches.pkl","data/ny_var_matches.pkl"),("output/var.json","output/ny_var.json")); exec(s)
elif k in('out','outfull'):
    m='messitm' if k=='out' else 'messi'; s=sub(open('src/39_output_grid.py').read(),("BD=dict(messi='1987-06-24',ronaldo='1985-02-05')",f"BD=dict({m}='1987-06-24',neymar='1992-02-05')"),("'同在西甲九季':lambda c:c.ssn.between(2009,2017)","'2013/14以后':lambda c:c.ssn.between(2013,2022),'同队六季':lambda c:c.ssn.isin([2013,2014,2015,2016,2021,2022])"),("output/output_grid.json",f"output/ny_{k}.json")); exec(s)
else:
    c=caps(); print('出场',len(c),'进球',c.goals.sum(),c.groupby('comp').agg(n=('cap','size'),g=('goals','sum')).T.to_dict()); assert len(c)==130 and c.goals.sum()==80; c.to_csv('data/ny_caps.csv',index=False)
    s=sub(open('src/09_intl.py').read(),("('ronaldo','Portugal')","('neymar','Brazil')"),("pd.read_csv(f'data/career_{w}.csv',parse_dates=['date'])","pd.read_csv('data/ny_caps.csv' if w=='neymar' else f'data/career_{w}.csv',parse_dates=['date'])"),("output/intl.json","output/ny_intl.json")); exec(s)
    m=pd.read_csv('data/career_messi.csv',parse_dates=['date']); m=m[m.comp.isin(IN)]; gs=pd.read_csv('data/raw/intl/goalscorers.csv',parse_dates=['date'])
    for nm,x,bd,sc in(('梅西',m,'1987-06-24','Lionel Messi'),('内马尔',c,'1992-02-05','Neymar')):
        a=(x.date-pd.Timestamp(bd)).dt.days/365.25; of=x.comp!='International Friendly'; big=x.comp.isin(['World Cup','Copa America']); f=lambda q:(int(q.goals.sum()),len(q),round(q.goals.sum()/max(len(q),1),3)); g=gs[gs.scorer==sc]; print(nm,'全部',f(x),'正式',f(x[of]),'世界杯+美洲杯',f(x[big]),'23-32岁正式',f(x[of&(a>=23)&(a<33)]),'| 正式比赛点球',int(g.penalty.sum()),'/',len(g))
