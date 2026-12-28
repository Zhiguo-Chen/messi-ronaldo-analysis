"""修正后的“假如没有他”：杯赛按次序分解；去掉时机项；两种参照；去重版本作范围"""
import sys,os,io,contextlib,json; sys.path.insert(0,'src'); OUT=os.environ.get('AUD','data/audit'); src=open('src/69_bridge_career.py').read().split('# 夺冠贡献')[0]; buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src)
Q=pd.read_pickle('data/cwpa_bridge.pkl').reset_index(drop=True); Q['ss']=np.where(Q.date.dt.month>=7,Q.date.dt.year,Q.date.dt.year-1); Q['u']=Q.A1; full=pd.read_pickle(f'{OUT}/fit_full.pkl'); rep=pd.read_pickle(f'{OUT}/repl.pkl')
for w in('messi','ronaldo','neymar'):
    M,_=pd.read_pickle(f'{OUT}/cup_{w}.pkl'); s=dict(zip(zip(M.comp,M.date.dt.normalize()),M.seq)); 
    for i in Q.index[(Q.who==w)&(Q.cg!='联赛')]:
        k=(Q.comp[i],Q.date[i].normalize()); v=next((s[(k[0],k[1]+pd.Timedelta(days=j))] for j in(0,1,-1) if (k[0],k[1]+pd.Timedelta(days=j)) in s),None); Q.loc[i,'u']=Q.A1[i]*np.nan if v is None else v/Q.dl[i]
print('杯赛没对上',int(Q.u.isna().sum())); Q['u']=Q.u.fillna(Q.A1); CP=['联赛','欧冠','世界杯','洲际']; print(Q.groupby(['who','cg'])[['A1','u']].sum().round(2).T.to_string())
R0_=rep['ch']+rep['fi']; RD=rng.normal(R0_,.012,N); SH={'主版本':(0,0,0),'主成分':tuple(full['主成分']['m']-full['主版本']['m']),'去高相关':tuple(full['去高相关']['m']-full['主版本']['m'])}
def tot(w,cg,ref,sh=0.,since=0):
    q=Q[(Q.who==w)&(Q.cg==cg)&(Q.ss>=since)]; ix=np.array([int(np.argmin(abs(S[w].s.values-y))) for y in q.ss]); u=np.bincount(ix,q.u.values,len(S[w])); return u@(D[w]+sh)-(u.sum()*RD if ref else 0)
WT=(('每座一样重',(1,1,1,1)),('欧冠2.5、世界杯3、洲际2.5',(1,2.5,3,2.5)),('只算俱乐部',(1,1,0,0)),('只算联赛',(1,0,0,0)),('只算欧冠',(0,1,0,0)),('只算世界杯和洲际杯',(0,0,1,1)),('不算世界杯',(1,2.5,0,2.5))); O={}
for ref in(0,1):
    for vn,sh in SH.items():
        t={(w,g):tot(w,g,ref,sh[j]) for w,j in(('messi',0),('ronaldo',1)) for g in CP}
        for nm,wt in WT:
            a,b=[sum(k*t[w,g] for k,g in zip(wt,CP)) for w in('messi','ronaldo')]; d=a-b; O[f'{"强队替补" if ref else "普通球员"}|{vn}|{nm}']=[float(a.mean()),float(b.mean()),float((d>0).mean()),*map(float,np.percentile(d,[2.5,97.5])),*map(float,np.percentile(a,[2.5,97.5])),*map(float,np.percentile(b,[2.5,97.5]))]
            if vn=='主版本' or nm=='每座一样重': print('参照',"强队替补" if ref else "普通球员",vn,nm,np.round(O[f'{"强队替补" if ref else "普通球员"}|{vn}|{nm}'][:5],2).tolist())
for ref in(0,1):
    a,b=[sum(tot(w,g,ref,0.,2013) for g in CP) for w in('messi','neymar')]; d=a-b; O[f'梅内|{ref}']=[float(a.mean()),float(b.mean()),float((d>0).mean()),*map(float,np.percentile(d,[2.5,97.5]))]; print('梅西对内马尔 2013 年后 参照',ref,np.round(O[f'梅内|{ref}'],2).tolist())
json.dump(O,open(f'{OUT}/title_final.json','w'),ensure_ascii=False)
