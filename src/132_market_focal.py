"""外部审查 M4 与 D3：结构误差上限；梅西、C罗全生涯的赔率跌幅；用赔率口径重算“假如没有他”"""
import sys,os,io,contextlib,json; sys.path.insert(0,'src'); from scipy.stats import norm
src=open('src/114_whole_removal.py').read().split("O={'p0'")[0]; buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src)
SS,DD=S,D   # 保留 69 的赛季表和能力抽样，下面会重用短变量名
O={}
def eff(z,y):
    g=[z.season,z.club]; R=z[y]-z.groupby(g)[y].transform('mean'); T=z.t-z.groupby(g).t.transform('mean'); S=z.s-z.groupby(g).s.transform('mean'); X=np.c_[S,T]; I=np.linalg.inv(X.T@X); b=I@X.T@R.values; e=R.values-X@b; V=I@(X.T*(e**2))@X@I*len(z)/(len(z)-2-z.groupby(g).ngroups); return float(b[0]),float(V[0,0]**.5)
for w in('messi','ronaldo'):
    d=pd.read_pickle(f'data/wowy_{w}.pkl').sort_values('date').reset_index(drop=True); d['s']=d.s.astype(float); pv=d.groupby('spell').mins.shift(1); nx=d.groupby('spell').mins.shift(-1); d['known']=(d.mins==0)&(pv==0); d['any']=(d.mins==0)
    for nm,k in (('连续缺阵的第二场起',d.known),('整场没上',d['any']),('没有首发',d.s==0)):
        for era,m in (('全生涯',d.season>=0),('2008 年后',d.season>=2008),('2014 年后',d.season>=2014)):
            z=d[((d.s==1)|k)&m]; O[f'{w}|{nm}|{era}']=[int((z.s==0).sum()),*eff(z,'y_ms'),*eff(z,'y_gd')]; print(w,nm,era,np.round(O[f'{w}|{nm}|{era}'],3).tolist())
for nm in ('连续缺阵的第二场起','整场没上','没有首发'):
    for era in('全生涯','2008 年后','2014 年后'): a,b=O[f'messi|{nm}|{era}'],O[f'ronaldo|{nm}|{era}']; x,s=a[1]-b[1],np.hypot(a[2],b[2]); y,t=a[3]-b[3],np.hypot(a[4],b[4]); O[f'差|{nm}|{era}']=[x,s,float(norm.cdf(x/s)),y,t,float(norm.cdf(y/t))]; print('梅西−C罗',nm,era,np.round(O[f'差|{nm}|{era}'],3).tolist())
# M4：顶尖攻击手逐人：赔率跌幅 − 斜率×模型
d=pd.read_pickle(f'{OUT}/ext_stars.pkl')
for lab,kk in (('已知',['已知']),('全部未首发',['已知','替补席','其他'])):
    r=[]
    for p,q in d[d.k.isin(['首发']+kk)].groupby('p'):
        g=[q.s,q.c]; dmn=lambda c:q[c]-q.groupby(['s','c'])[c].transform('mean'); S=(q.k=='首发')*1.; S=S-S.groupby(g).transform('mean'); ss=(S**2).sum(); n0=int((q.k!='首发').sum())
        if ss<2 or n0<4: continue
        R=dmn('ms'); b=(S*R).sum()/ss; r.append((p,n0,b,np.sqrt((S**2*(R-b*S)**2).sum())/ss,(S*dmn('a')).sum()/ss))
    r=pd.DataFrame(r,columns=['p','n0','b','se','a']).dropna(); r['se']=np.sqrt((r.se**2+(.25**2)*(1/r.n0))/2)   # 小样本误差与整体每场离散（约 .25）折中
    t2=0.
    for _ in range(200): wt=1/(r.se**2+t2); k=(wt*r.a*r.b).sum()/(wt*r.a**2).sum(); e=r.b-k*r.a; t2=max(0.,t2+((wt**2*(e**2-r.se**2-t2)).sum()/(wt**2).sum()))
    O['M4|'+lab]=[len(r),float(k),float(t2**.5)]; print('M4',lab,'人数',len(r),'斜率',round(k,2),'超出抽样误差的离散',round(t2**.5,3))
full_=pd.read_pickle(f'{OUT}/fit_full.pkl')['主版本'][(0,1)]; m,se=full_[3],full_[4]; print('主版本差距',round(m,3),round(se,3),round(norm.cdf(m/se),3))
for t in (0,O['M4|已知'][2],O['M4|全部未首发'][2],.12,.15): print('  每人结构误差',round(t,3),'把握',round(norm.cdf(m/np.hypot(se,t*2**.5 if t<.12 else t)),3))
# D3：模型与赔率两种口径下的“假如没有他”（相对强队替补）
S,D=SS,DD; av={w:(D[w]*S[w].mins.values[:,None]).sum(0)/S[w].mins.sum() for w in('messi','ronaldo')}; mb={w:float((av[w]-RD).mean()) for w in av}; print('模型：全生涯平均比强队替补多',{k:round(v,3) for k,v in mb.items()}); O['模型比替补']=mb
def tot(w,b): t=loss(w,1,b-(av[w]-RD)); return sum(t[g] for g in CG)   # 年龄起伏沿用模型，平均水平换成赔率
for lab in ('没有首发','整场没上','连续缺阵的第二场起'):
    v={}
    for w in('messi','ronaldo'): b,s=O[f'{w}|{lab}|全生涯'][1:3]; k=.87 if lab=='没有首发' else 1.; v[w]=tot(w,rng.normal(b/k,s/k,N))
    a,b=v['messi'],v['ronaldo']; O['冠军|'+lab]=[float(a.mean()),float(b.mean()),float((a>b).mean()),*map(float,np.percentile(a,[2.5,97.5])),*map(float,np.percentile(b,[2.5,97.5]))]; print('按赔率口径少拿的冠军',lab,np.round(O['冠军|'+lab],2).tolist())
tt={w:loss(w,1,rng.normal(*O[f'{w}|整场没上|全生涯'][1:3],N)-(av[w]-RD)) for w in av}
for nm,gs in (('每座一样重',CG),('只算俱乐部',CG[:2]),('只算欧冠',CG[1:2]),('只算世界杯和洲际杯',CG[2:])): a,b=[sum(tt[w][g] for g in gs) for w in('messi','ronaldo')]; O['赔率冠军|'+nm]=[float(a.mean()),float(b.mean()),float((a>b).mean())]; print('赔率口径',nm,np.round(O['赔率冠军|'+nm],2).tolist())
F_=pd.read_pickle(f'{OUT}/fit_full.pkl'); O['把握']={}
for n in('主版本','主成分','去高相关','七主题','五项'):
    q=F_[n][(0,1)]; O['把握'][n]=[float(q[3]),float(q[4]),float(norm.cdf(q[3]/q[4])),*[float(norm.cdf(q[3]/np.hypot(q[4],O[f'M4|{k}'][2]*2**.5))) for k in('已知','全部未首发')]]; print(n,np.round(O['把握'][n],3).tolist())
q=(.162,.101); O['把握']['盲审']=[*q,float(norm.cdf(q[0]/q[1])),*[float(norm.cdf(q[0]/np.hypot(q[1],O[f'M4|{k}'][2]*2**.5))) for k in('已知','全部未首发')]]; print('盲审',np.round(O['把握']['盲审'],3).tolist())
print('相对强队替补，模型/赔率：',{w:(round(mb[w],3),round(O[f'{w}|整场没上|全生涯'][1],3)) for w in mb})
json.dump(O,open(f'{OUT}/ext_m4.json','w'),ensure_ascii=False)
