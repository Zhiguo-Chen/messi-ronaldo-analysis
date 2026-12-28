"""报告用的静态图：数据.json → 公开汇报/图/*.png"""
import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm; from matplotlib.patches import FancyBboxPatch
have={f.name for f in fm.fontManager.ttflist}; plt.rcParams['font.family']=[f for f in('PingFang SC','Hiragino Sans GB','Heiti TC','Arial Unicode MS') if f in have][:1]+['DejaVu Sans']; plt.rcParams.update({'axes.unicode_minus':False,'font.size':12.5,'axes.edgecolor':'#b8bfca','axes.labelcolor':'#5a6372','xtick.color':'#5a6372','ytick.color':'#14181f','text.color':'#14181f','axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':14.5,'axes.titlelocation':'left','axes.titlepad':12,'figure.facecolor':'white'})
O=json.load(open('公开汇报/制作/数据.json')); M,R,N,G,S='#1b78c2','#d03a2b','#8a93a1','#dde1e7','#5a6372'; D='公开汇报/图/'
def save(f,n): f.savefig(D+n+'.png',dpi=150,bbox_inches='tight',pad_inches=.18); plt.close(f); print(n)
F=lambda v,n=2:('−' if round(v,n)<0 else '')+f'{abs(v):.{n}f}'
def clean(a,x=True): [a.spines[s].set_visible(False) for s in('left',)]; a.tick_params(length=0); a.set_axisbelow(True); a.grid(axis='x' if x else 'y',color=G,lw=.8)
# 1 证据链
f,a=plt.subplots(figsize=(11,3.9)); a.axis('off'); a.set_xlim(0,11); a.set_ylim(0,3.9); B=[('动作','传球、带球、射门'),('机会','球队的预期进球差'),('进球','把机会踢进'),('比赛','赢几个球'),('冠军','夺冠概率')]; V=['考过去从没见过的\n换人：通过','把握能力能否\n延续：没通过','591 场没见过的\n欧战：通过','102 个赛季和杯赛\n对照：通过']
for i,(t,s) in enumerate(B): x=.1+i*2.2; a.add_patch(FancyBboxPatch((x,1.95),1.62,1.05,boxstyle='round,pad=0,rounding_size=.09',fc='#f2f4f7',ec='none')); a.text(x+.81,2.62,t,ha='center',va='center',fontsize=16,weight='bold'); a.text(x+.81,2.23,s,ha='center',va='center',fontsize=10.2,color=S)
for i,v in enumerate(V): x=1.76+i*2.2; a.annotate('',(x+.52,2.47),(x,2.47),arrowprops=dict(arrowstyle='-|>',color='#14181f',lw=1.4)); ok='没通过' not in v; a.plot([x+.26]*2,[1.62,2.35],color=G,lw=1); a.text(x+.26,1.52,('✓ ' if ok else '✗ ')+v,ha='center',va='top',fontsize=10.6,color='#14181f' if ok else R,linespacing=1.45)
a.plot([.1,6.1],[3.35,3.35],color=M,lw=3); a.text(.1,3.5,'能力：他在场，球队多赢多少',fontsize=11.5); a.plot([6.8,10.5],[3.35,3.35],color='#14181f',lw=3); a.text(6.8,3.5,'比赛分量：这一场对夺冠有多重要',fontsize=11.5); a.text(.1,.42,'贡献走的是另一条线：他实际进的球、助的攻 × 当时那场比赛的分量，不经过“能力”。',fontsize=11.5,color=S); save(f,'01_证据链')
# 2 能力组成
f,ax=plt.subplots(1,3,figsize=(11,3),sharey=True); A=O['audit']['ability']; P=[('梅西',M),('C罗',R),('内马尔',N)]
for a,(k,t) in zip(ax,(('造机会','创造机会'),('把握机会','把握机会'),('合计','合计'))):
    for i,(n,c) in enumerate(P): v,s=A[n][k]; a.plot([v-1.96*s,v+1.96*s],[2-i]*2,color=c,lw=2,solid_capstyle='round'); a.plot(v,2-i,'o',ms=10,color=c,mec='white',mew=2); a.text(v,2-i+.24,F(v),ha='center',fontsize=12.5,weight='bold')
    a.set_title(t); a.set_yticks([2,1,0],[n for n,_ in P]); a.set_ylim(-.5,2.6); a.set_xlim(-.13,.47); clean(a); a.axvline(0,color=S,lw=1)
f.text(.5,-.04,'每 90 分钟多带来的净胜球。横线是 95% 区间（模型自己报的，校准后更宽）',ha='center',color=S,fontsize=11); save(f,'02_能力')
# 3 分布
d=O['dist']; e=np.array(d['edges']); c=(e[1:]+e[:-1])/2; f,a=plt.subplots(figsize=(11,3.9)); a.bar(c,d['全部'],width=.0225,color='#c3cad4'); clean(a,False); a.set_xlim(-.14,.34); a.set_xlabel('每 90 分钟比普通球员多带来的净胜球（创造机会＋把握机会，点估计）'); a.set_ylabel('人数')
for n,cl,h in(('梅西',M,170),('C罗',R,240),('内马尔',N,170)): v=d['值'][n]; a.plot([v,v],[0,h],color=cl,lw=2); a.plot(v,h,'o',color=cl,ms=9,mec='white',mew=2); a.text(v,h+22,f"{n} {F(v)}\n第 {d['超过'][n]} 名",ha='center',fontsize=11.5,weight='bold',linespacing=1.3)
a.set_title(f"{d['n']:,} 名外场球员（2014/15 以后至少踢满 60 场）"); save(f,'03_分布')
# 4 主题拆解
T=O['theme']; K=['射门','传球组织','带球','参与接应','丢球','防守','身体犯规','位置和年龄','看不见的部分','把握机会']; LB=dict(射门='射门（进球、射门、禁区触球等）',传球组织='传球组织（助攻、关键传球等）',带球='带球推进和过人',参与接应='接应和触球',丢球='失误和被断',防守='抢断、拦截等防守动作',身体犯规='造犯规、争顶、越位',位置和年龄='位置和年龄',看不见的部分='看不见的部分（有他没他）',把握机会='把握机会'); f,a=plt.subplots(figsize=(11,5.2)); y=np.arange(len(K))[::-1]
for w,cl,o in(('梅西',M,.19),('C罗',R,-.19)):
    v=[T[w][k] for k in K]; a.barh(y+o,v,height=.33,color=cl,label=w)
    for yy,vv in zip(y+o,v): a.text(vv+(.003 if vv>=0 else -.003),yy,F(vv,3),va='center',ha='left' if vv>=0 else 'right',fontsize=10.5)
a.set_yticks(y,[LB[k] for k in K]); a.axvline(0,color=S,lw=1); clean(a); a.set_xlim(-.07,.18); a.legend(frameon=False,loc='lower right'); a.set_xlabel('对“每 90 分钟净胜球”的贡献'); a.set_title('同一套价格下，两人的能力由什么组成'); save(f,'04_主题拆解')
# 5 正式考试
f,ax=plt.subplots(1,2,figsize=(11,4.1),width_ratios=(1.25,1)); a=ax[0]; q=np.array(O['examdec']); a.plot([-.14,.14],[-.14,.14],color=S,lw=1.5,dashes=(6,4)); a.errorbar(q[:,0],q[:,1],yerr=1.96*q[:,2],fmt='o',color='#14181f',ms=8,mec='white',mew=1.5,elinewidth=1.6); a.text(.14,-.15,'虚线：预测等于实际',color=S,ha='right',fontsize=11); a.set_xlabel('考试前预测的变化'); a.set_ylabel('实际变化'); a.set_title('换了首发，球队的机会变多还是变少'); a.grid(color=G,lw=.8); a.set_axisbelow(True)
a=ax[1]; j=O['examj']; v=[('我的模型',j['D']['corr']),('球员身价',j['V']['corr']),('只看有他没他',j['A']['corr']),('只看进球和助攻',j['B']['corr'])]; [a.barh(3-i,x,height=.5,color='#14181f' if i==0 else '#c3cad4') for i,(n,x) in enumerate(v)]; [a.text(x+.001,3-i,f'{x:.3f}',va='center') for i,(n,x) in enumerate(v)]; a.set_yticks([3,2,1,0],[n for n,_ in v]); a.set_title('和实际变化的相关系数'); clean(a); a.set_xlim(0,.082); f.tight_layout(w_pad=2); save(f,'05_正式考试')
# 6 安慰剂和欧战
f,ax=plt.subplots(1,2,figsize=(11,4.1),width_ratios=(1,1.25)); a=ax[0]; p=O['placebo']; a.plot(p['训练时打乱'],[1]*6,'o',color=N,ms=9,mec='white',mew=1.5); a.plot(p['训练和考试都打乱'],[0]*6,'o',color=N,ms=9,mec='white',mew=1.5); a.plot(p['个人数据'],2,'o',color='#14181f',ms=12,mec='white',mew=2); a.axvspan(-.015,.015,color='#f2f4f7'); a.axvline(0,color=S,lw=1); a.set_yticks([2,1,0],['真实数据','训练时打乱（6 次）','全部打乱（6 次）']); a.set_ylim(-.6,2.6); a.set_xlim(-.02,.055); clean(a); a.set_title('把球员数据随机对调'); a.set_xlabel('个人数据部分和实际变化的相关（灰底是事先定的范围）'); a.text(p['个人数据'],2.22,f"{p['个人数据']:.3f}",ha='center',weight='bold')
a=ax[1]; q=np.array([r[:3] for r in O['cross']]); a.errorbar(q[:,0],q[:,1],yerr=1.96*q[:,2],fmt='o',color='#14181f',ms=9,mec='white',mew=1.5,elinewidth=1.6); a.axhline(0,color=S,lw=1); a.grid(color=G,lw=.8); a.set_axisbelow(True); a.set_xlabel('两队首发十一人的能力之和，主队减客队'); a.set_ylabel('主队实际净胜球'); a.set_title('591 场模型从没见过的欧战，按预测分八组'); f.tight_layout(w_pad=2); save(f,'06_安慰剂和欧战')
# 7 塔尖
f,a=plt.subplots(figsize=(11,3)); t=O['tier']
for i,(k,v) in enumerate(t.items()): a.plot(v['区间'],[3-i]*2,color='#14181f',lw=2,solid_capstyle='round'); a.plot(v['比'],3-i,'o',ms=11,color='#14181f',mec='white',mew=2); a.text(v['比'],3-i+.25,F(v['比']),ha='center',weight='bold')
a.axvline(1,color=S,lw=1.5,dashes=(6,4)); a.axvline(0,color=S,lw=1); a.text(1.03,3.55,'1：和预测一样',color=S,fontsize=11); a.set_yticks([3,2,1,0],[f"能力{k}（{v['人次']} 人次）" for k,v in t.items()]); a.set_ylim(-.5,3.85); clean(a); a.set_xlabel('缺阵时，球队机会的实际损失 ÷ 预测损失'); save(f,'07_塔尖')
# 8 赔率
f,ax=plt.subplots(1,2,figsize=(11,4.3),width_ratios=(1.1,1)); a=ax[0]; q=np.array(O['starq'][1][1]); a.plot([0,.24],[0,.24],color=S,lw=1.5,dashes=(6,4)); a.plot(q[:,0],q[:,1],'o',color='#14181f',ms=10,mec='white',mew=2); a.text(.205,.232,'一比一',color=S,ha='right',fontsize=11); a.set_xlim(0,.25); a.set_ylim(0,.25); a.grid(color=G,lw=.8); a.set_axisbelow(True); a.set_xlabel('我的模型：缺了他少多少净胜球'); a.set_ylabel('临场赔率的跌幅'); a.set_title('其他顶尖攻击手 2,956 场没首发，分五档')
a=ax[1]; C=O['closing']; X=[('整场没上','messi|整场没上','ronaldo|整场没上'),('没有首发\n（含替补登场）','messi|没有首发','ronaldo|没有首发')]
for i,(l,m,r) in enumerate(X):
    for w,cl,o in((m,M,.17),(r,R,-.17)): v,s=C[w][3],C[w][4]; a.plot([v-1.96*s,v+1.96*s],[1-i+o]*2,color=cl,lw=2); a.plot(v,1-i+o,'o',color=cl,ms=11,mec='white',mew=2); a.text(v,1-i+o+.09,F(v),ha='center',weight='bold')
a.plot([],[],'o',color=M,label='缺梅西'); a.plot([],[],'o',color=R,label='缺C罗'); a.legend(frameon=False,loc='lower right',ncol=2); a.set_yticks([1,0],[x[0] for x in X]); a.set_ylim(-.62,1.5); a.set_xlim(0,.68); clean(a); a.set_title('临场赔率少给多少净胜球（2012 年以后）'); f.tight_layout(w_pad=2.5); save(f,'08_赔率')
# 9 去重与校准
f,a=plt.subplots(figsize=(11,3.6)); g=O['audit']['gap']; E=O['cal']['早期']; ks=['主版本','主成分','去高相关','七主题','五项']; lb=['37 项全用','压成 15 个互不相关的成分','相关 0.8 以上只留一项','合并成 7 个主题','只用 5 项']
for i,(x,k) in enumerate(zip(g,ks)): lo,hi=sorted((E[f'把握|已知|{k}'],E[f'把握|全部未首发|{k}'])); y=4-i; a.plot([lo*100,hi*100],[y]*2,color=M,lw=9,solid_capstyle='round'); a.plot(x[6]*100,y,'o',color='white',mec=S,mew=2,ms=10); a.text(lo*100-1,y,f'{lo*100:.0f}–{hi*100:.0f}%',ha='right',va='center',weight='bold'); a.text(x[6]*100+.9,y,f'{x[6]*100:.0f}%',va='center',color=S); a.text(101.6,y,f'差距 {x[4]:.2f}',va='center')
a.set_yticks([4,3,2,1,0],lb); a.set_xlim(72,106); a.axvline(75,color=S,lw=1.5,dashes=(6,4)); a.axvline(95,color=S,lw=1.5,dashes=(6,4)); a.text(75.2,4.72,'75%：够得上“倾向”',color=S,fontsize=10.5); a.text(94.8,4.72,'95%：够得上“更强”',color=S,fontsize=10.5,ha='right'); a.set_ylim(-.6,5.05); a.set_xticks([75,80,85,90,95,100]); clean(a); a.set_xlabel('“梅西能力更高”的把握：空心点是模型自己报的，蓝条是校准以后的'); save(f,'09_去重和校准')
# 10 校准
f,a=plt.subplots(figsize=(11,3.2)); rows=[]; 
for o,ol in(('早期','早期赔率'),('临场','临场赔率')):
    for k,kl in(('全部未首发','所有没首发'),('已知','确定缺阵')): v=O['cal'][o][f'{k}|0|0.9']; rows.append((f'{ol}，{kl}',v))
for i,(l,v) in enumerate(rows): y=3-i; bad=v[5]<0; a.plot([v[2]*100,v[3]*100],[y]*2,color=R if bad else S,lw=2.5); a.plot(v[2]*100,y,'o',color='white',mec='#14181f',mew=2,ms=11); a.plot(v[3]*100,y,'o',color='#14181f',ms=11); a.text(v[2]*100+1,y,f'应有 {v[2]*100:.0f}%',va='center'); a.text(v[3]*100-1,y,f'实际 {v[3]*100:.0f}%',va='center',ha='right',weight='bold'); a.text(97,y,'✗ 超出误差' if bad else '✓ 在误差内',va='center',color=R if bad else '#14181f')
a.set_yticks([3,2,1,0],[r[0] for r in rows]); a.set_xlim(58,107); a.set_ylim(-.6,3.6); a.set_xticks([60,70,80,90]); clean(a); a.set_xlabel('模型说有九成以上把握的攻击手配对里，赔率给出同样先后的比例'); save(f,'10_校准')
# 11 所有办法放在一起
C=O['closegap']; fi=O['final']['Q']; e4=O['ext4']; W=[('我的模型，37 项全用',.1531,.0788,1),('我的模型，相关高的只留一项',.1210,.0759,1),('我的模型，只看有他没他',.1080,None,1),('盲审者自选的方法',.162,.101,1),('模型，只比两人 29–35 岁',.128,.078,1),('临场赔率，整场没上',*C['整场没上']['临场'][:2],2),('临场赔率，没有首发',*C['没有首发']['临场'][:2],2),('临场赔率，只比 29–35 岁',*fi['同龄|整场没上'][6:8],2),('早期赔率，全生涯',e4['差|整场没上|全生涯'][0],e4['差|整场没上|全生涯'][1],2),('公开研究，Hvattum 2020',.072,None,3),('审查者二，控制球队以后',-.0,None,3),('审查者二，只看首发名单',-.071,.1163,3)]
f,a=plt.subplots(figsize=(11,5.6)); cl={1:'#14181f',2:'#7a5cc4',3:N}
for i,(l,v,s,k) in enumerate(W):
    y=len(W)-1-i
    if s: a.plot([v-1.96*s,v+1.96*s],[y]*2,color=cl[k],lw=2,solid_capstyle='round')
    a.plot(v,y,'o',ms=10,color=cl[k],mec='white',mew=2); a.text(.415,y,('+' if v>.004 else '−' if v<-.004 else '')+f'{abs(v):.2f}',va='center',ha='right',weight='bold')
a.set_yticks(range(len(W))[::-1],[w[0] for w in W]); a.axvline(0,color=S,lw=1.2); clean(a); a.set_xlim(-.32,.42); a.text(.02,len(W)-.35,'梅西更高 →',color=S,fontsize=11); a.text(-.02,len(W)-.35,'← C罗更高',color=S,fontsize=11,ha='right'); a.set_ylim(-.6,len(W)+.1); a.set_xlabel('梅西减C罗，每场（每 90 分钟）净胜球；没有横线的是没有可用的误差'); save(f,'11_所有办法')
# 12 比赛分量
f,a=plt.subplots(figsize=(11,3.4)); w=O['weight']; b=[x for x in w if x[1]=='2017-04-23']; 
for i,x in enumerate(b): 
    y=1-i; [a.barh(y+.27-j*.27,v*100,height=.22,color=c) for j,(v,c) in enumerate(zip(x[6:9],('#14181f','#8a93a1','#c3cad4')))]; [a.text(v*100+1,y+.27-j*.27,f'{n} {v*100:.1f}%',va='center',fontsize=11.5) for j,(v,n) in enumerate(zip(x[6:9],('赢了','打平','输了')))]
a.set_yticks([1,0],['巴萨的夺冠概率','皇马的夺冠概率']); a.set_xlim(0,112); a.set_xticks([0,25,50,75,100]); clean(a); a.set_title('2017 年 4 月 23 日，皇马 2-3 巴萨：同一场球，对两边的分量不一样'); save(f,'12_比赛分量')
# 13 夺冠概率五档
f,a=plt.subplots(figsize=(11,3.7)); q=O['bins']; n=['10% 以下','10%–25%','25%–45%','45%–65%','65% 以上']
for i,r in enumerate(q): a.bar(i-.17,r[2],width=.3,color='#c3cad4',label='赛前概率相加' if i==0 else None); a.bar(i+.17,r[3],width=.3,color='#14181f',label='实际冠军数' if i==0 else None); a.text(i-.17,r[2]+.2,f'{r[2]:.1f}',ha='center'); a.text(i+.17,r[3]+.2,str(r[3]),ha='center',weight='bold')
a.set_xticks(range(5),[f'{x}\n{r[1]} 个' for x,r in zip(n,q)]); clean(a,False); a.spines['left'].set_visible(False); a.set_yticks([0,4,8,12]); a.set_ylim(0,13); a.legend(frameon=False,loc='upper left'); a.set_title('102 个赛季和杯赛，按赛前夺冠概率分五档'); save(f,'13_夺冠概率')
# 14 账本
f,ax=plt.subplots(1,2,figsize=(11,3.9),width_ratios=(1,1.15)); a=ax[0]; q=O['extra']['分赛事']; k=[('联赛',['联赛']),('欧冠',['欧冠']),('国家队大赛',['世界杯','洲际'])]
for i,(l,c) in enumerate(k):
    for w,cl,o in(('messi',M,.17),('ronaldo',R,-.17)): v=sum(q[w][x] for x in c); a.barh(2-i+o,v,height=.3,color=cl,label=('梅西' if w=='messi' else 'C罗') if i==0 else None); a.text(v+.1,2-i+o,f'{v:.1f}',va='center')
a.set_yticks([2,1,0],[x[0] for x in k]); clean(a); a.set_xlim(0,9); a.legend(frameon=False,loc='lower right'); a.set_title('推高夺冠概率的得分')
a=ax[1]; p=np.array([g[5] for g in O['grid']])*100; h,e=np.histogram(p,np.arange(0,101,5)); a.bar((e[1:]+e[:-1])/2,h,width=4.4,color='#14181f'); a.axvspan(0,5,color=R,alpha=.14,lw=0); a.axvspan(95,100,color=M,alpha=.16,lw=0); a.axvline(50,color=S,lw=1.5,dashes=(6,4)); a.text(49,h.max()*1.1,'五五开',ha='right',color=S,fontsize=11); a.text(5.8,h.max()*1.1,'C罗\n领先成立',fontsize=10.5,va='top',color=S); a.text(94.2,h.max()*1.1,'梅西\n领先成立',ha='right',fontsize=10.5,va='top',color=S); a.set_xlabel('“梅西贡献更高”的把握，%'); a.set_ylabel('记法数'); clean(a,False); a.set_ylim(0,h.max()*1.15); a.set_title('168 种记法，没有一种能定胜负'); f.tight_layout(w_pad=2); save(f,'14_账本')
# 15 逐脚核对
f,a=plt.subplots(figsize=(11,3)); z=O['extra']['逐脚']; g=lambda w,r,p,i:sum(x[i] for x in z if x[0]==w and x[1]==r and x[2] in p); st=[('自己进的球，全额',('shot',(True,False),4)),('扣掉别人也能进的',('shot',(True,False),5)),('再加给队友造的机会',None)]
for i,(l,s) in enumerate(st):
    for w,cl,o in(('messi',M,.17),('ronaldo',R,-.17)): v=g(w,*s[:2],s[2]) if s else g(w,'shot',(True,False),5)+g(w,'pass',(False,),5); a.barh(2-i+o,v,height=.3,color=cl); a.text(v+.03,2-i+o,f'{v:.1f}',va='center'); print(l,w,round(v,2))
a.set_yticks([2,1,0],[x[0] for x in st]); clean(a); a.set_xlim(0,3.8); a.set_xlabel('推高夺冠概率的得分，2014/15 以后的联赛（蓝：梅西，红：C罗）'); save(f,'15_逐脚')
# 16 冠军附注
q=O['pooled']; g=np.array(q['G']); f,ax=plt.subplots(2,1,figsize=(11,5.4),sharex=True)
for a,(w,n,cl) in zip(ax,(('messi','梅西',M),('ronaldo','C罗',R))):
    r=q['R'][f'三把合并（主）|{w}']; c=np.array(q['C'][f'三把合并（主）|{w}']); k=(g>=r[4])&(g<=r[5]); a.fill_between(g[k],c[k],color=cl,alpha=.16,lw=0); a.plot(g,c,color=cl,lw=2.6)
    for nm,ls in(('模型',(0,(6,4))),('赔率','-'),('比分',(0,(1,2)))): a.plot(g,q['C'][f'{nm}|{w}'],color=S,lw=1.5,ls=ls,label={'模型':'只用我的模型','赔率':'只用临场赔率','比分':'只用真实比分'}[nm])
    a.set_yticks([]); a.spines['left'].set_visible(False); a.set_ylim(0,None); a.set_xlim(-3,16); a.set_title(f'{n}：最可能约 {r[2]+.001:.1f} 座，68% 在 {r[4]:.1f}–{r[5]:.1f}，95% 在 {r[6]:.1f}–{r[7]:.1f}')
ax[0].legend(frameon=False,loc='upper right'); ax[1].set_xlabel('没有他，球队整个生涯少拿几座冠军（换成身价接近的前锋）'); f.tight_layout(); save(f,'16_冠军附注')
