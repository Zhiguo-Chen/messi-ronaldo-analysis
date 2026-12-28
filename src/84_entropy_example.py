"""用户的例子：20 队双循环，已踢 10 轮。巴萨、皇马 10 胜（彼此未交手），马竞 8-1-1，塞维利亚 5-3-2。算巴萨下一场对不同对手时，胜平负各自的夺冠概率与信息量（互信息）"""
import numpy as np; rng=np.random.default_rng(84); T=20; N=400_000
# 实力（净胜球尺度）与已得积分
st=np.r_[1.35,1.35,.75,.3,np.linspace(.15,-.75,16)]; pt=np.r_[30,30,25,18,np.linspace(17,6,16).round()].astype(int); NM={1:'皇马',2:'马竞',3:'塞维利亚',19:'垫底球队'}; H=.35; TG=2.7
def goals(i,j,n): s=st[i]-st[j]+H; a=max((TG+s)/2,.2); b=max(TG-a,.2); return rng.poisson(a,n),rng.poisson(b,n)
def sim(nx,n):   # 巴萨下一场主场对 nx；其余赛程：每对剩余场次随机抽到每队还剩 28 场（四强之间两回合都未踢）
    base=np.tile(pt,(n,1)).astype(np.int16); left=np.full(T,28); fx=[]; g=np.random.default_rng(1)
    P=[(i,j) for i in range(T) for j in range(T) if i!=j]; must=[(i,j) for i in range(4) for j in range(4) if i!=j]+[(0,19),(19,0)]; rest=[p for p in P if p not in must]
    for _ in range(2000):
        l=left.copy(); fx=[]
        for i,j in must+[rest[k] for k in g.permutation(len(rest))]:
            if l[i]>0 and l[j]>0: fx.append((i,j)); l[i]-=1; l[j]-=1
        if l.sum()<=2: break
    gd=np.zeros((n,T),np.float32); res=None
    for i,j in fx:
        a,b=goals(i,j,n); w=a>b; d=a==b; base[:,i]+=(3*w+d).astype(np.int16); base[:,j]+=(3*(~w&~d)+d).astype(np.int16); gd[:,i]+=a-b; gd[:,j]-=a-b
        if (i,j)==(0,nx): res=np.where(w,2,np.where(d,1,0))
    ch=(base+gd/1000+rng.random((n,T))/1e5).argmax(1)==0; return res,ch,left.sum()-l.sum()
h=lambda p:-(p*np.log2(p)+(1-p)*np.log2(1-p)) if 0<p<1 else 0.
for nx in(1,2,3,19):
    r,c,_=sim(nx,N//2); p=c.mean(); q=[(r==k).mean() for k in(2,1,0)]; v=[c[r==k].mean() for k in(2,1,0)]; mi=h(p)-sum(a*h(b) for a,b in zip(q,v)); hr=-sum(a*np.log2(a) for a in q)
    print(f'{NM[nx]}: 胜平负概率 {np.round(q,2)} 夺冠概率 赢{v[0]:.3f} 平{v[1]:.3f} 输{v[2]:.3f} 赢输差{v[0]-v[2]:.3f} 赛果本身的熵{hr:.2f}比特 对冠军的信息量{mi*1000:.1f}毫比特')
