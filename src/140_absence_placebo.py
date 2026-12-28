"""真实比分的跌幅为什么大于赔率：安慰剂与分解。不含三位主角"""
import re; src=open('src/135_calibration.py').read().split("R=[]\nfor j,p in enumerate(cand):")[0]; exec(src); rng=np.random.default_rng(140); D_=[]
for p in cand:
    d=rows(p,tr,None)
    if len(d): D_.append(d)
d=pd.concat(D_); d['i']=d.groupby(['p','s','c']).cumcount(); print(len(d),d.k.value_counts().to_dict())
g=d.groupby(['p','s','c']); d['nk']=g.k.shift(-1); d['pk']=g.k.shift(1); d['n']=g.k.transform('size'); d['pos']=d.i/d.n
def drop(q,flag,ys=('ms','gd','xgd'),by='p'):
    """flag=1 视作缺阵；同队同季均值差，按球员重抽"""
    G=[q.p,q.s,q.c]; S=1.*~flag; S=S-S.groupby(G).transform('mean'); o={}
    for y in ys:
        v=q[y]; ok=v.notna(); r=(v-v.groupby(G).transform('mean')).where(ok,0); a=pd.DataFrame(dict(p=q.p.values,n=(S*r).values,d=(S**2).where(ok,0).values)).groupby('p').sum().values; B=rng.integers(0,len(a),(2000,len(a))); t=a[B].sum(1); o[y]=(round(a[:,0].sum()/a[:,1].sum(),3),np.percentile(t[:,0]/t[:,1],[2.5,97.5]).round(3).tolist())
    return o
st=d.k=='首发'; kn=d.k=='已知'
q=d[st|kn]; print('确定缺阵 对 首发',drop(q,q.k=='已知'))
q=d[st]; print('安慰剂A：缺阵前最后一场首发（他在场）',int((q.nk=='已知').sum()),drop(q,q.nk=='已知')); print('安慰剂B：复出后第一场首发（他在场）',int((q.pk=='已知').sum()),drop(q,q.pk=='已知'))
q=d[(st|kn)&d.pos.between(.1,.8)]; print('去掉季初季末',drop(q,q.k=='已知'))
# 只比缺阵前后紧邻三场
near=np.zeros(len(d),bool); K=kn.values; key=(d.p.astype(str)+'|'+d.s.astype(str)+'|'+d.c.astype(str)).values
for h in (1,2,3): near[:-h]|=K[h:]&(key[:-h]==key[h:]); near[h:]|=K[:-h]&(key[h:]==key[:-h])
q=d[(st&near)|kn]; print('只和前后三场内的首发比',drop(q,q.k=='已知'))
# 刻度：赔率的 1 是不是真实比分的 1
z=d.drop_duplicates(['s','c','os','h','t','ms','gd']); G=[z.s,z.c]; a=z.ms-z.groupby(['s','c']).ms.transform('mean'); b=z.gd-z.groupby(['s','c']).gd.transform('mean'); print('同队同季内 真实比分对赔率的斜率',round(float((a*b).sum()/(a*a).sum()),3),'场次',len(z))
