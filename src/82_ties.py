"""淘汰赛两本账。输入 81 的事件；欧冠完整两回合比分取自 21 的 U"""
import json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
src=open('src/21_cup_leverage.py').read(); src=src[:src.index('# 五大联赛以外球队')]; exec(src); rng=np.random.default_rng(82)
r=pd.read_pickle('data/ko_match.pkl'); e=pd.read_pickle('data/ko_ev.pkl'); KO=lambda d:d[(d.stage!='')&~d.stage.isin(['小组赛','三四名'])].copy(); m,ev_=KO(r),KO(e); RD={'十六强':'R16','八强':'QF','四强':'SF','决赛':'final'}; NX={'R16':'QF','QF':'SF','SF':'final'}
WON={('Barcelona',y) for y in(2005,2008,2010,2014)}|{('Man United',2007)}|{('Real Madrid',y) for y in(2013,2015,2016,2017)}; WN={('messi','世界杯',2022),('messi','美洲杯',2021),('messi','美洲杯',2024),('ronaldo','欧洲杯',2016)}
CLB=lambda w,s:('Barcelona' if s<=2020 else 'Paris SG') if w=='messi' else ('Man United' if s<=2008 or s==2021 else 'Real Madrid' if s<=2017 else 'Juventus')
T=[]
for w in('messi','ronaldo'):
    q=m[(m.who==w)&(m.comp=='欧冠')]; q['ss']=np.where(q.date.dt.month>=8,q.date.dt.year,q.date.dt.year-1); q.loc[(q.date>='2020-08-01')&(q.date<='2020-08-31'),'ss']=2019
    for (s,st),g in q.groupby(['ss','stage']):
        c_=CLB(w,s); k=RD[st]; u=U[(U.season==s)&(U['round']==k)&((U.h==c_)|(U.a==c_))]; gf=ga=0; f2=a2=0; af=aa=0; af2=0
        for x in u.itertuples():
            h=x.h==c_; f_,a_=(x.hg,x.ag) if h else (x.ag,x.hg); z=ev_[(ev_.who==w)&((ev_.date-x.date).abs()<=pd.Timedelta('1D'))]; n=len(z); gf+=f_;ga+=a_;f2+=max(f_-n,0); af+=0 if h else f_; aa+=a_ if h else 0; af2+=0 if h else max(f_-n,0)
        ru=U[(U.season==s)&((U.h==c_)|(U.a==c_))]['round'].unique(); adv=(NX[k] in ru) if k in NX else (c_,s) in WON; ar=k!='final' and s<=2020; key=lambda F,A_:(F>ga)-(F<ga) or (((A_>aa)-(A_<aa)) if ar else 0); T.append((w,'欧冠',s,st,g.opp.iloc[0],len(u),len(g),gf,ga,f2,adv,key(gf,af),key(f2,af2)))
    q=m[(m.who==w)&(m.comp!='欧冠')]
    for x in q.itertuples():
        n=len(ev_[(ev_.who==w)&(ev_.date==x.date)]); y=x.date.year; later=q[(q.comp==x.comp)&(q.date.dt.year==y)&(q.date>x.date)]; adv=len(later)>0 if x.stage!='决赛' else (w,x.comp,y) in WN
        if x.stage!='决赛' and not adv: adv=len(r[(r.who==w)&(r.comp==x.comp)&(r.date.dt.year==y)&(r.date>x.date)&(r.stage!='三四名')])>0
        sg=lambda F:(F>x.ga)-(F<x.ga); adv=adv or (x.stage!='决赛' and x.gf>x.ga)   # 赢了就是晋级，哪怕他下一轮没上场
        T.append((w,x.comp,y,x.stage,x.opp,1,1,x.gf,x.ga,max(x.gf-n,0),adv,sg(x.gf),sg(max(x.gf-n,0))))
t=pd.DataFrame(T,columns='who comp s stage opp legs played gf ga f2 adv now wo'.split()); t.to_csv('output/ties.csv',index=False); bad=t[(t.adv&(t.now<0))|(~t.adv&(t.now>0))]; print('比分与晋级矛盾的',len(bad)); print(bad.to_string()) if len(bad) else None; print('国家队决赛',t[(t.comp!='欧冠')&(t.stage=='决赛')][['who','comp','s','opp','gf','ga','adv']].to_string(index=False))
t['grp']=np.where(t.comp=='欧冠','欧冠','国家队'); t['res']=np.select([~t.adv,t.wo<0,t.wo==0],['没过','没他就出局','没他就打平'],'没他也过'); print(t.groupby(['grp','who']).res.value_counts().unstack().fillna(0).astype(int)); O={'ties':{f'{g}|{w}':v.res.value_counts().to_dict() for (g,w),v in t.groupby(['grp','who'])}}
print(t[t.res=='没他就出局'][['who','comp','s','stage','opp','gf','ga','f2']].to_string(index=False))
# 夺冠概率账本
ev_['cr']=np.select([ev_.pen,ev_.kind=='goal'],[.22,.75],.08); ev_['net']=ev_.g*ev_.cr; ev_['go']=ev_.g*(ev_.kind=='goal'); s_=ev_.groupby(['who','date'])[['g','go','net']].sum(); m=m.set_index(['who','date']).join(s_).fillna({'g':0,'go':0,'net':0}).reset_index(); m['grp']=np.where(m.comp=='欧冠','欧冠','国家队'); m['tie']=m.comp+m.stage+m.opp+(m.date-pd.Timedelta('60D')).dt.year.astype(str)
def boot(f,c):
    o=[]
    for w in('messi','ronaldo'): v=f[f.who==w].groupby('tie')[c].sum().values; i=rng.integers(0,len(v),(8000,len(v))); o.append((v.sum(),v[i].sum(1)))
    return [float(o[0][0]),float(o[1][0]),float((o[0][1]>o[1][1]).mean())]
print('\n夺冠概率推高（座）：梅/罗/梅西更多的把握'); O['wpa']={}
for n,f in(('欧冠淘汰赛',m[m.grp=='欧冠']),('国家队淘汰赛',m[m.grp=='国家队']),('世界杯淘汰赛',m[m.comp=='世界杯']),('全部淘汰赛',m)):
    k=[(f.who==w).sum() for w in('messi','ronaldo')]
    for c,l in(('g','进球+助攻'),('go','只算进球'),('net','扣除替补')): b=boot(f,c); O['wpa'][f'{n}|{l}']=[*b,*map(int,k)]; print(f'{n} {l}',np.round(b,2),'每场',round(b[0]/k[0]*100,1),round(b[1]/k[1]*100,1),'场',k)
top=m.sort_values('g',ascending=False).groupby('who').head(8)[['who','date','comp','stage','opp','gf','ga','goals','ast','p0','g']].sort_values(['who','g'],ascending=[True,False]); print(top.round(3).to_string(index=False)); O['top']=top.assign(date=top.date.dt.strftime('%Y-%m-%d')).to_dict('records'); json.dump(O,open('output/knockout.json','w'),ensure_ascii=False,default=float)
