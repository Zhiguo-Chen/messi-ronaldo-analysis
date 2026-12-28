"""假如没有他：每个赛季、每届杯赛都在开赛前整段拿掉他。影响力取整季/整届当时的估计；两种参照；三个数据处理版本；梅西、C罗、内马尔"""
import sys,os,io,contextlib,json; sys.path.insert(0,'src'); OUT=os.environ.get('AUD','data/audit'); src=open('src/69_bridge_career.py').read().split('# 夺冠贡献')[0]; buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src)
full=pd.read_pickle(f'{OUT}/fit_full.pkl'); rep=pd.read_pickle(f'{OUT}/repl.pkl'); R0_=rep['ch']+rep['fi']; RD=rng.normal(R0_,.012,N); GR=np.array([0.,.1,.2,.3,.45,.6]); C=pd.concat([pd.read_pickle(f'{OUT}/camp_{w}.pkl') for w in('messi','ronaldo','neymar')]+[pd.read_pickle(f'{OUT}/lgr_{i}.pkl') for i in range(3)],ignore_index=True)
C['cg']=C.comp.replace({'欧洲杯':'洲际','美洲杯':'洲际'}); nat=C.cg.isin(['世界杯','洲际']); C['ss']=np.where(nat&~((C.comp=='世界杯')&(C.yr==2022)),C.yr-1,C.yr); ALL=len(C); C=C[C.ss<=2022].reset_index(drop=True); print('2023 年后没有能力估计、不计的届数',ALL-len(C)); P=C[[f'p{i}' for i in range(6)]].values; P=np.minimum.accumulate(P,axis=1)   # 拿掉的越多，概率越低
def f(row,x):   # 概率随拿掉的净胜球变化：分段三次插值；超出 [0,.6] 用端点外推的对数线性
    from scipy.interpolate import PchipInterpolator; p=np.clip(P[row],1e-6,1); g=PchipInterpolator(GR,np.log(p)); y=np.where(x<0,g(0.)+g.derivative()(0.)*x,np.where(x>.6,g(.6)+g.derivative()(.6)*(x-.6),g(np.clip(x,0,.6)))); return np.minimum(np.exp(y),1.)
CG=['联赛','欧冠','世界杯','洲际']; SH={'主版本':(0,0,0),'主成分':tuple(full['主成分']['m']-full['主版本']['m']),'去高相关':tuple(full['去高相关']['m']-full['主版本']['m'])}; JJ=dict(messi=0,ronaldo=1,neymar=2)
def loss(w,ref,sh,since=0,fix=None,only=None,upto=9999):
    o={g:np.zeros(N) for g in CG}
    for i in np.where((C.who==w)&(C.ss>=since)&(C.ss<=upto))[0]:
        k=int(np.argmin(abs(S[w].s.values-C.ss[i]))); d=(D[w][k] if only is None else D[w][k]-S[w].fin.values[k])+sh if fix is None else np.full(N,fix); x=d-(RD if ref else 0); o[C.cg[i]]+=P[i,0]-f(i,x)
    return o
O={'p0':C[C.who!='neymar'].groupby(['who','cg']).p0.sum().unstack().round(3).to_dict('index')}; WT=(('每座一样重',(1,1,1,1)),('欧冠2.5、世界杯3、洲际2.5',(1,2.5,3,2.5)),('只算俱乐部',(1,1,0,0)),('只算联赛',(1,0,0,0)),('只算欧冠',(0,1,0,0)),('只算世界杯和洲际杯',(0,0,1,1)),('只算世界杯',(0,0,1,0)),('不算世界杯',(1,2.5,0,2.5)))
for ref in(0,1):
    for vn,sh in SH.items():
        t={w:loss(w,ref,sh[JJ[w]]) for w in('messi','ronaldo')}
        for nm,wt in WT:
            a,b=[sum(k*t[w][g] for k,g in zip(wt,CG)) for w in('messi','ronaldo')]; d=a-b; r=[float(a.mean()),float(b.mean()),float((d>0).mean()),*map(float,np.percentile(d,[2.5,97.5])),*map(float,np.percentile(a,[2.5,97.5])),*map(float,np.percentile(b,[2.5,97.5]))]; O[f'{"强队替补" if ref else "普通球员"}|{vn}|{nm}']=r
            if vn=='主版本' or nm=='每座一样重': print("强队替补" if ref else "普通球员",vn,nm,np.round(r,2).tolist())
    x={w:loss(w,ref,0.,2013) for w in('messi','neymar')}; a,b=[sum(x[w][g] for g in CG) for w in('messi','neymar')]; O[f'梅内|{ref}']=[float(a.mean()),float(b.mean()),float((a>b).mean())]; print('梅西 / 内马尔 2013 年后',ref,np.round(O[f'梅内|{ref}'],3).tolist())

for nm,kw in (('2014/15 以后',dict(since=2014)),('2013/14 以前',dict(upto=2013)),('只算创造机会',dict(only=1)),('两人能力相同，都是每 90 分钟 0.2',dict(fix=.2))):
    t={w:loss(w,0,0.,**kw) for w in('messi','ronaldo')}; a,b=[sum(t[w][g] for g in CG) for w in('messi','ronaldo')]; O['分解|'+nm]=[float(a.mean()),float(b.mean()),float((a>b).mean())]; print('分解',nm,np.round(O['分解|'+nm],3).tolist())
print('开赛前夺冠概率合计',O['p0']); print('按平均份额：每次少拿的比例 梅西/C罗',[round(O['普通球员|主版本|每座一样重'][i]/sum(O['p0'][w].values()),3) for i,w in enumerate(('messi','ronaldo'))]); json.dump(O,open(f'{OUT}/whole.json','w'),ensure_ascii=False)
