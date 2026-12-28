"""解析两人职业生涯逐场记录 -> data/career_{messi,ronaldo}.csv"""
import re, html, sys
import pandas as pd
SEP='<div class="mb-3 text-sm text-slate-200 relative lg:flex lg:flex-wrap">'
def parse(who):
    h=open(f'data/raw/logs/{who}_history.html',encoding='utf8').read()
    rows=[]
    for b in h.split(SEP)[1:]:
        d=re.search(rf'match-histories/{who}-match-history/(\d{{4}}-\d\d-\d\d)-([^/"]*)/',b)
        meta=[html.unescape(re.sub('<[^>]+>','',x)) for x in re.findall(r'<span>(.*?)</span>',b.split('<div class="lg:w-3/5">')[0])]
        teams=[html.unescape(x) for x in re.findall(r'<span title="([^"]*)" class="block',b)]
        sc=re.findall(r'w-1/5 font-semibold">(.*?)</span>',b)
        g=int(re.search(r'title="(\d+) Goals?"',b).group(1)); a=int(re.search(r'title="(\d+) Assists?"',b).group(1))
        m=re.search(r'title="([^"]*minutes? played[^"]*)"',b)
        mins=int(re.search(r'(\d+)',m.group(1)).group(1)) if m and re.search(r'\d',m.group(1)) else None
        txt=html.unescape(re.sub(r'<[^>]+>','|',b)); txt=re.sub(r'(\|\s*)+','|',txt)
        def tag(k):
            x=re.search(rf'\|(\d+)\|?\s*\|?{k}',txt); return int(x.group(1)) if x else 0
        st={k:v for k,v in re.findall(r'<span class="text-slate-200 my-auto">([^<]*)</span><strong>(?:<small>)?([^<]*)',b)}
        rat=re.search(r'([\d.]+)/10 rating',b)
        ha=re.search(r'\(\|?([HAN])\|?\)',txt)
        rows.append(dict(date=d.group(1) if d else None,opp=d.group(2) if d else None,comp=meta[1],rest='/'.join(meta[2:-1]),ha=ha.group(1) if ha else None,
             home=teams[0],away=teams[1],hg=sc[0],ag=sc[1],goals=g,assists=a,mins=mins,start='starter' in (m.group(1) if m else ''),
             pens=(lambda x:int(x.group(1)) if x else 0)(re.search(r'\|(\d+)\|pens?\|goals?\|',txt)),pens_missed=(lambda x:int(x.group(1)) if x else 0)(re.search(r'\|(\d+)\|pens?\|(?:missed|miss)',txt)),rating=float(rat.group(1)) if rat else None,tags=txt.split('mins played')[-1][:200],**st))
    df=pd.DataFrame(rows).iloc[::-1].reset_index(drop=True); return df
if __name__=='__main__':
    for w in ['messi','ronaldo']:
        d=parse(w)
        if w=='ronaldo':   # 来源把两场对莱万特的首发和替补记反（外部审查第二份指出，已与 European Soccer Database 的首发名单核对）
            for x,v in (('2012-11-11',True),('2013-04-06',False)): k=d.date==x; assert k.sum()==1; d.loc[k,'start']=v
        d.to_csv(f'data/career_{w}.csv',index=False)
        print(w,len(d),d.date.min(),d.date.max(),'G',d.goals.sum(),'A',d.assists.sum(),'mins NA',d.mins.isna().sum(),'date NA',d.date.isna().sum(),'start',d.start.sum(),'pens',d.pens.sum())
        team=[h if x!='A' else a for h,a,x in zip(d.home,d.away,d.ha)]
        d['season']=pd.to_datetime(d.date).apply(lambda t:t.year if t.month>=7 else t.year-1)
        print(d.comp.value_counts().to_dict()); print(d[d.goals>0].tags.sample(4,random_state=1).tolist())
        print(d.iloc[[0,300,-1]].drop(columns='tags').to_dict('records')[1])
