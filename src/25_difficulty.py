"""冠军难度（Strength of Record 思路）：用球员到来之前的球队实力，去踢之后每一季的联赛，夺冠概率 p 是多少？
训练：6 个有长历史的联赛，每队每季的标准化战绩 z；按"信息截止到 k+1 年前"分别回归，再模拟赛季取最高者。"""
import pandas as pd,numpy as np,json,warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(3); TH=dict(england=1981,spain=1995,italy=1994,germany=1995,holland=1995,france=1994); R=[]
for f,y3 in TH.items():
    d=pd.read_csv(f'data/raw/engsoc/{f}.csv',low_memory=False); d=d[(d.tier==1)&(d.Season<=2024)].dropna(subset=['hgoal','vgoal']); d['lg']=f
    a=pd.concat([pd.DataFrame(dict(s=d.Season,t=d.home,g=d.hgoal,c=d.vgoal)),pd.DataFrame(dict(s=d.Season,t=d.visitor,g=d.vgoal,c=d.hgoal))]); w=np.where(a.s>=y3,3,2); a['p']=np.where(a.g>a.c,w,np.where(a.g==a.c,1,0)); q=a.groupby(['s','t']).agg(p=('p','sum'),g=('g','sum'),c=('c','sum'),n=('g','size')).reset_index(); q['idx']=q.p/q.n+(q.g-q.c)/q.n*1e-3; q['lg']=f; R.append(q)
r=pd.concat(R); r['z']=r.groupby(['lg','s']).idx.transform(lambda x:(x-x.mean())/x.std()); r['ch']=(r.groupby(['lg','s']).idx.transform('max')==r.idx).astype(int); 
# 同分时按相互战绩定冠军：2006/07 西甲归皇马；2013/14 等单独核对过无影响
r.loc[(r.lg=='spain')&(r.s==2006),'ch']=(r[(r.lg=='spain')&(r.s==2006)].t=='Real Madrid').astype(int)
r=r[~((r.lg.isin(['england','italy','france','spain','holland','germany']))&(r.s.between(1939,1945)))]
Z={(a,b,c):z for a,b,c,z in zip(r.lg,r.t,r.s,r.z)}; MISS=-1.1   # 前一季不在顶级联赛
first={f:g.s.min() for f,g in r.groupby('lg')}
def hist(l,t,y):   # y = 信息截止赛季（含）
    v=[Z.get((l,t,y-i),MISS) if y-i>=first[l] else np.nan for i in range(10)]; m=lambda x:np.nanmean(x) if np.isfinite(x).any() else np.nan; v=np.array(v,float); a=[m(v[:1]),m(v[1:3]),m(v[3:5]),m(v[5:10])]
    for i in range(1,4): a[i]=a[i-1] if np.isnan(a[i]) else a[i]
    return a
KM=20; CO={}
for k in range(KM):   # 用截止到 s-1-k 的历史预测 s 季
    q=r[r.s>=r.lg.map(first)+k+3]; X=np.array([hist(l,t,s-1-k) for l,t,s in zip(q.lg,q.t,q.s)]); ok=np.isfinite(X).all(1); X=np.c_[np.ones(ok.sum()),X[ok]]; y=q.z.values[ok]; b=np.linalg.lstsq(X,y,rcond=None)[0]; CO[k]=(b,float((y-X@b).std())); 
print('提前1/5/10/17季预测的残差',[round(CO[k][1],2) for k in(0,4,9,16)])
SZ={(l,s):g for (l,s),g in r.groupby(['lg','s'])}
def ptitle(l,s,club=None,a=None,N=20000,rn=rng):
    """club 的实力冻结在 a 季之前；其余球队用 s 季之前的最新信息。club=None 时返回全部球队"""
    g=SZ[l,s]; T=list(g.t); mu=[];sd=[]
    for t in T:
        k=s-a if t==club else 0; b,e=CO[min(k,KM-1)]; h=hist(l,t,s-1-k); mu.append(b@np.r_[1,h]); sd.append(e)
    x=np.array(mu)+rn.standard_normal((N,len(T)))*np.array(sd); w=np.bincount(x.argmax(1),minlength=len(T))/N; return dict(zip(T,w)) if club is None else (w[T.index(club)] if club in T else 0.)
if __name__=='__main__':
    # 校准
    C=[]; 
    for (l,s),g in SZ.items():
        if s<first[l]+4: continue
        p=ptitle(l,s,N=3000); C+=[(l,s,t,p[t],c) for t,c in zip(g.t,g.ch)]
    c=pd.DataFrame(C,columns='l s t p ch'.split()); c['b']=pd.cut(c.p,[-1,.01,.03,.1,.2,.35,.5,1]); print('校准(赛季前预测)'); print(c.groupby('b').agg(pred=('p','mean'),act=('ch','mean'),n=('p','size')).round(3)); c.to_pickle('data/title_calib.pkl')
    P={'马拉多纳':[('spain','FC Barcelona',1982,1983),('italy','SSC Napoli',1984,1990)],'克鲁伊夫':[('holland','AFC Ajax',1964,1972),('spain','FC Barcelona',1973,1977),('holland','AFC Ajax',1981,1982),('holland','Feyenoord',1983,1983)],'贝肯鲍尔':[('germany','Bayern Munchen',1965,1976),('germany','Hamburger SV',1980,1981)],'齐达内':[('france','AS Cannes',1989,1991),('france','Girondins Bordeaux',1992,1995),('italy','Juventus',1996,2000),('spain','Real Madrid',2001,2005)],'罗纳尔多':[('holland','PSV Eindhoven',1994,1995),('spain','FC Barcelona',1996,1996),('italy','Inter',1997,2001),('spain','Real Madrid',2002,2005),('italy','AC Milan',2007,2007)],'梅西':[('spain','FC Barcelona',2004,2020),('france','Paris Saint-Germain',2021,2022)],'C罗':[('england','Manchester United',2003,2008),('spain','Real Madrid',2009,2017),('italy','Juventus',2018,2020),('england','Manchester United',2021,2021)]}
    O={}; rows=[]
    for n,L in P.items():
        for l,t,a,b in L:
            for s in range(a,b+1):
                if (l,s) not in SZ: print('缺赛季',l,s); continue
                g=SZ[l,s]; q=g[g.t==t]
                if len(q)==0: continue
                rows.append((n,l,t,a,s,ptitle(l,s,t,a),ptitle(l,s,t,s),int(q.ch.iloc[0]),g[g.ch==1].t.iloc[0]))
    v=pd.DataFrame(rows,columns='who lg club arr s p0 p1 win champ'.split()); v['bits']=np.where(v.win==1,-np.log2(v.p0.clip(lower=1e-4)),0); v.to_pickle('data/difficulty.pkl')
    print(v.groupby(['who','club','arr'],sort=False).agg(n=('s','size'),W=('win','sum'),exp=('p0','sum'),exp_now=('p1','sum'),bits=('bits','sum')).round(2).to_string()); w=v[v.win==1]; print(w[['who','club','s','p0','p1','bits']].round(3).to_string())
    u=v.groupby('who',sort=False).agg(n=('s','size'),W=('win','sum'),e=('p0','sum'),bits=('bits','sum')); u['cae']=u.W-u.e; u['每冠难度']=u.bits/u.W; print(u.round(2))
