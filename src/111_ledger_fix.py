"""重算贡献账本：(1) 联赛分量不看后来场次的赔率；(2) 欧冠两回合按完整比分和客场进球规则（用到 2020/21）"""
import sys,os,re,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); OUT=os.environ.get('AUD','data/audit'); from scipy.stats import poisson as PO
NL=pd.concat([pd.read_pickle(f'{OUT}/nl_{i}.pkl') for i in range(3)]).set_index(['club','date'])
src=open('src/22_cwpa.py').read(); src=src[:src.index("# 他自己平时的产出占比")]; n='real+=g_/S'; assert src.count(n)==1; EVL=[]; src=src.replace(n,n+'; EVL.append((a,x.date,x.cp,z.stage,z.opp,t,p,k,d0,g_/S))'); k0="lg=pd.read_pickle('data/lev_league.pkl');"; assert src.count(k0)==1; src=src.replace(k0,k0+" _q=NL.loc[list(zip(lg.club,lg.date))]; lg['vw'],lg['vd'],lg['vl']=_q.nw.values,_q.nd.values,_q.nl.values;"); g0={'NL':NL,'EVL':EVL}; exec(src,g0); r=g0['r']
e=pd.DataFrame(EVL,columns='who date comp stage opp t pen kind d0 g'.split()).groupby(['who','date','comp','stage','opp','t','pen','kind'],as_index=False).agg(g=('g','sum'),d0=('d0','mean'),n=('g','size')); REM=g0['REM']; pm=g0['pm']; evg=g0['evg']; tg=g0['tg']; TID=g0['TID']
A=open('src/21_cup_leverage.py').read().split('NX={')[0]; c0={}; exec(A,c0); U,R,H,lam,PT=c0['U'],c0['R'],c0['H'],c0['lam'],c0['PT']; NX={'R16':'QF','QF':'SF','SF':'final'}; RD={'十六强':'R16','八强':'QF','四强':'SF'}; K=11; rng=np.random.default_rng(111); f=np.arange(K)
CLB=lambda w,s:('Barcelona' if s<=2020 else 'Paris SG') if w=='messi' else ('Man United' if s<=2008 or s==2021 else 'Real Madrid' if s<=2017 else 'Juventus')
def dec(F,A_,af,aa,rule,sup): return np.where(F>A_,1.,np.where(F<A_,0.,np.where(rule&(af!=aa),(af>aa)*1.,.5*(1+np.tanh(sup*.35)))))
def Vmat(L,i,cl,s,rule):
    x=L[i]; home=x.h==cl; op=x.a if home else x.h; base=R(cl,s)-R(op,s); G=np.arange(2*K); F,A_=np.meshgrid(G,G,indexing='ij')
    if i==0:
        s2=base-(H if home else -H); a,b=lam(s2); V=np.zeros(F.shape)
        for u in range(K):
            for v in range(K): V+=PO.pmf(u,a)*PO.pmf(v,b)*dec(F+u,A_+v,(u if home else F),(A_ if home else v),rule,s2)
        return V
    y=L[0]; f1,a1=(y.hg,y.ag) if y.h==cl else (y.ag,y.hg); return dec(f1+F,a1+A_,(f1 if home else F),(A_ if home else a1),rule,base+(H if home else -H))
rows=[]
for w in('messi','ronaldo'):
    m=r[(r.who==w)&(r.comp=='欧冠')&r.stage.isin(RD)]
    for x in m.itertuples():
        s=x.date.year if x.date.month>=8 else x.date.year-1
        if pd.Timestamp('2020-08-01')<=x.date<=pd.Timestamp('2020-08-31'): s=2019
        cl=CLB(w,s); rd=RD[x.stage]; L=list(U[(U.season==s)&(U['round']==rd)&((U.h==cl)|(U.a==cl))].sort_values('date').itertuples())
        if len(L)!=2: continue
        i=int(np.argmin([abs((q.date-x.date).days) for q in L])); y=L[i]; home=y.h==cl; nxt=PT(R(cl,s),NX[rd]); lf,la=x.lf,x.la; q=e[(e.who==w)&(e.date==x.date)]
        if not len(q): continue
        gf,gc=(y.hg,y.ag) if home else (y.ag,y.hg); mine=[(int(t),k) for t,k,n_ in zip(q.t,q.kind,q.n) for _ in range(1)]; z=tg[(tg.date==x.date.strftime('%Y-%m-%d'))&((tg.home_club_id==TID[cl])|(tg.away_club_id==TID[cl]))]; TL=None
        if len(z) and z.game_id.iloc[0] in evg: b=evg[z.game_id.iloc[0]]; TL=([int(t) for t,k in zip(b.minute,b.club_id) if k==TID[cl]],[int(t) for t,k in zip(b.minute,b.club_id) if k!=TID[cl]]); TL=TL if (len(TL[0]),len(TL[1]))==(gf,gc) else None
        Vs=[Vmat(L,i,cl,s,ru)*nxt for ru in(False,s<=2020)]; S=1 if TL else 60; mt=[t for t,_ in mine]; dup={j:int(q.n.values[j]/(1 if TL else 40)) for j in range(len(q))}
        acc=np.zeros((len(q),2))
        for _ in range(S):
            of,og=TL if TL else (mt+list(rng.choice(np.arange(1,91),max(gf-len(mt),0),p=pm)),list(rng.choice(np.arange(1,91),gc,p=pm)))
            for j,(t,k) in enumerate(mine):
                rr=REM[t] if t<=90 else max((120-t)/90,0); F0=sum(v<t for v in of); A0=sum(v<t for v in og); J=np.outer(PO.pmf(f,lf*rr),PO.pmf(f,la*rr))
                for v_,V in enumerate(Vs): acc[j,v_]+=(J*(V[F0+1:F0+1+K,A0:A0+K]-V[F0:F0+K,A0:A0+K])).sum()/S
        for j,ix in enumerate(q.index): rows.append((ix,w,x.date,x.stage,x.opp,q.kind.values[j],q.t.values[j],q.g.values[j],*(acc[j]*max(dup[j],1))))
T=pd.DataFrame(rows,columns='ix who date stage opp kind t old no rule'.split()); print('两回合事件',len(T)); print(T.groupby('who')[['old','no','rule']].sum().round(2)); T['d']=T.rule-T.no; print(T.reindex(T.d.abs().sort_values(ascending=False).index).head(8).round(3).to_string(index=False)); e.loc[T.ix,'g']=T.rule.values; e['season']=np.where(e.date.dt.month>=7,e.date.dt.year,e.date.dt.year-1)
old=pd.read_pickle('data/ko_ev.pkl'); print('旧账',old.groupby(['who',old.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'})]).g.sum().unstack().round(2).to_string()); print('新账',e.groupby(['who',e.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'})]).g.sum().unstack().round(2).to_string()); e.to_pickle(f'{OUT}/ev_fix.pkl'); r.to_pickle(f'{OUT}/match_fix.pkl')
