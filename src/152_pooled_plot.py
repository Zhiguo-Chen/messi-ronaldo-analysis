"""三把尺子和合并后的分布图"""
import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
have={f.name for f in fm.fontManager.ttflist}; plt.rcParams['font.family']=[f for f in('PingFang SC','Hiragino Sans GB','Heiti SC','Arial Unicode MS','STHeiti','Songti SC') if f in have][:1]; plt.rcParams['axes.unicode_minus']=False; print(plt.rcParams['font.family'])
J=json.load(open('data/audit/pooled.json')); G=np.array(J['G']); C=J['C']; R=J['R']; fig,ax=plt.subplots(2,1,figsize=(9,8.4),sharex=True,facecolor='white')
for a,(w,nm,col) in zip(ax,(('ronaldo','C罗','#c8382b'),('messi','梅西','#1f6fb8'))):
    m=np.array(C[f'三把合并（主）|{w}']); pk,_,lo,hi,l95,h95=R[f'三把合并（主）|{w}'][2:8]; k=(G>=lo)&(G<=hi); a.fill_between(G[k],m[k],color=col,alpha=.18,lw=0); a.plot(G,m,color=col,lw=2.6)
    for r,ls,lab in (('模型','--','只用我的模型'),('赔率','-','只用临场赔率'),('比分',':','只用真实比分')): a.plot(G,C[f'{r}|{w}'],color='#6b7280',lw=1.6,ls=ls,label=lab)
    top=m.max(); a.plot([],[],color=col,lw=2.6,label='三把合并'); a.plot([pk,pk],[0,top],color=col,lw=1); ymax=max(top,max(max(C[f'{r}|{w}']) for r in('模型','赔率','比分')))*1.28; a.set_ylim(0,ymax); a.annotate(f'最高峰约 {pk+.001:.1f} 座',(pk,top),xytext=(pk-(1.2 if w=="ronaldo" else 1.2),ymax*.93),ha='right',color='#111827',fontsize=13,fontweight='bold',arrowprops=dict(arrowstyle='-',color='#9ca3af',lw=1))
    a.set_title(f'{nm}：阴影是中间的 68%，{lo:.1f} 到 {hi:.1f} 座；95% 是 {l95:.1f} 到 {h95:.1f} 座',loc='left',fontsize=13,color='#111827',pad=10); a.set_yticks([]); [a.spines[s].set_visible(False) for s in('top','right','left')]; a.spines['bottom'].set_color('#9ca3af'); a.tick_params(colors='#374151',labelsize=11,labelbottom=True); a.set_xlim(-3,16); a.set_xticks(range(-2,17,2)); a.legend(frameon=False,fontsize=11,loc='upper right')
ax[1].set_xlabel('没有他，球队整个生涯少拿几座冠军（换成身价接近的前锋）',fontsize=12,color='#374151'); fig.tight_layout(h_pad=2.2); fig.savefig('output/加权合并分布图.png',dpi=130)
