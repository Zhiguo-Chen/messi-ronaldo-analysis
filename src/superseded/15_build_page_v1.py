import json,pandas as pd,numpy as np
L=lambda f:json.load(open(f'output/{f}.json')); r=lambda x,n=3:round(float(x),n)
p=pd.read_csv('output/wowy_all_players.csv'); H={}
for y,lo,hi,n in (('y_ms',-.24,.24,48),('y_gd',-1.2,1.2,48)):
    v=p[y].dropna(); h,e=np.histogram(v.clip(lo,hi),bins=n,range=(lo,hi)); g=lambda i:p[p.player_id==i].iloc[0]; H[y]=dict(lo=lo,hi=hi,h=h.tolist(),n=int(len(v)),m=r(g(28003)[y]),r=r(g(8198)[y]),pm=r((v<g(28003)[y]).mean()*100,1),pr=r((v<g(8198)[y]).mean()*100,1),sd=r(v.std()))
g=pd.read_pickle('data/var_matches.pkl').sort_values('date'); rows=[[0 if a.who=='Messi' else 1,a.date,a.home,a.away,int(a.hg),int(a.ag),int(a.minutes_played),int(a.npg),int(a.pg),int(a.pn),int(a.ast),r(a.npxg,2),r(a.xa,2),r(a.vol_g+a.cre_g,2),r(a.fin_g,2),r(a.pt_g+a.pw_g,2),r(a.VAR_g,2),r(a.VAR,2),int(a.side)] for a in g.itertuples()]
va=L('var'); cl=L('cl'); sy=L('synthesis'); rb=L('robust'); tm=L('teammates')
D=dict(dims=[{k:(r(v) if isinstance(v,float) else v) for k,v in d.items()} for d in sy['dims']],hist=H,par={k:r(v,4) for k,v in va['params'].items()},rem=va['rem'],rows=rows,cl=[dict(who=x['who'],t=x['t'],p={k:r(v,4) for k,v in x['p'].items()}) for x in cl['rows']],attr=cl['attr'],st=cl['strength'],spec=[{k:(r(v) if isinstance(v,float) else v) for k,v in s.items()} for s in rb['spec']],tm=tm,opp={w:{k:([r(x) for x in v] if isinstance(v,list) else v) for k,v in L('oppcost')[w].items()} for w in ('Messi','Ronaldo')})
# ---- 第二阶段：逐场夺冠贡献、冠军难度、触球价值 ----
cw=L('cwpa'); df=L('difficulty'); nt=L('legends_nt'); ob=L('onball'); z=pd.read_pickle('data/cwpa_final2.pkl'); CP=['联赛','欧冠','世界杯','洲际']; z['u']=z.A1*z['shape']; z['c']=z.real-cw['rho']*z.ex
g2=z.groupby(['who','cg','y']).agg(u=('u','sum'),c=('c','sum'),b=('bits','mean')).reset_index(); bm=float(z.bits.mean())
ZH={'Arsenal':'阿森纳','Ath Madrid':'马竞','Bayern Munich':'拜仁','Betis':'贝蒂斯','Celta':'塞尔塔','Chelsea':'切尔西','Croatia':'克罗地亚','England':'英格兰','Espanol':'西班牙人','France':'法国','Levante':'莱万特','Liverpool':'利物浦','Man United':'曼联','Milan':'AC米兰','Real Madrid':'皇马','Sevilla':'塞维利亚','United States':'美国','Aston Villa':'阿斯顿维拉','Ath Bilbao':'毕尔巴鄂','Barcelona':'巴萨','Dortmund':'多特蒙德','Juventus':'尤文','Osasuna':'奥萨苏纳','Paris SG':'巴黎','Wales':'威尔士','Wolfsburg':'沃尔夫斯堡','Zaragoza':'萨拉戈萨'}
JE=L('joint_est'); jz=pd.read_pickle('data/cwpa_joint.pkl'); TP={a:jz[jz.who==a].nlargest(12,'T').assign(date=lambda d:d.date.dt.strftime('%Y-%m-%d')).to_dict('records') for a in ('messi','ronaldo')}
top=[[0 if a=='messi' else 1,x['date'],x['comp']+x['stage'],ZH[x['opp']],int(x['gf']),int(x['ga']),int(x['goals']),int(x['ast']),r(x['T']*100,1)] for a in ('messi','ronaldo') for x in TP[a]]
CB={'FC Barcelona':'巴萨','SSC Napoli':'那不勒斯','AFC Ajax':'阿贾克斯','Feyenoord':'费耶诺德','Bayern Munchen':'拜仁','Hamburger SV':'汉堡','Juventus':'尤文','Real Madrid':'皇马','Paris Saint-Germain':'巴黎','Manchester United':'曼联','Santos':'桑托斯','Barcelona':'巴萨','Bayern Munich':'拜仁','Argentina':'阿根廷','Brazil':'巴西','Germany':'西德','France':'法国','Portugal':'葡萄牙'}
def se(c,s): return str(s) if c in('世界杯','洲际') else f'{s}/{(s+1)%100:02d}'
D['cw']=dict(s=L('joint_rows'),d=r(sy['pool'][0],4),dse=r(sy['pool'][1],4),j=[r(JE[k],5) for k in ('mu','muse','d','dse')],top=top)
D['df']=dict(w=[[x['who'],x['comp'],CB[x['club']]+' '+(se(x['comp'],int(x['s'])) if not(x['who']=='贝利' and x['comp']=='联赛') else str(int(x['s'])))+(' 洲际杯' if x['comp']=='洲际' else ' '+x['comp'] if x['comp']!='联赛' else ' 联赛'),r(x['p0'],4)] for x in df['wins']],t={k:dict(W=int(v['W']),e=r(v['exp'],1),b=r(v['bpt'],2)) for k,v in df['tot'].items()},nt={k:dict(e=r(v['eff'],2),s=r(v['se'],2),g=r(v['g'],2),n0=v['n0']) for k,v in nt.items()})
D['ob']={k:{c:r(ob['liga_'+k][c]) for c in ('传球','带球','防守','射门')} for k in ('梅西','C罗')}
jt=L('joint_new'); JC={(a,g,c):(x[0],x[2]) for a,g,c,*x in jt['club']}
D['pwo']=[[int(a!='messi'),n,round(JC[a,g,c][0]*100),round(JC[a,g,c][1]*100)] for a,g,c,n in (('messi','联赛','Barcelona','巴萨，联赛'),('messi','欧冠','Barcelona','巴萨，欧冠'),('messi','世界杯','国家队','阿根廷，世界杯'),('ronaldo','联赛','Real Madrid','皇马，联赛'),('ronaldo','欧冠','Real Madrid','皇马，欧冠'),('ronaldo','联赛','Man United','曼联，联赛'),('ronaldo','联赛','Juventus','尤文，联赛'),('ronaldo','世界杯','国家队','葡萄牙，世界杯'))]
va2=L('value'); ho=L('horry'); HN={'Cristiano Ronaldo':'C罗','Karim Benzema':'本泽马','Toni Kroos':'克罗斯','Marcelo':'马塞洛','Raphaël Varane':'瓦拉内','Luka Modrić':'莫德里奇','Pepe':'佩佩','Keylor Navas':'纳瓦斯','Isco':'伊斯科','Sergio Ramos':'拉莫斯','Nacho Fernández':'纳乔','Lionel Messi':'梅西','Neymar':'内马尔','Ivan Rakitic':'拉基蒂奇','Luis Suárez':'苏亚雷斯','Javier Mascherano':'马斯切拉诺','Jordi Alba':'阿尔巴','Gerard Piqué':'皮克','Andrés Iniesta':'伊涅斯塔','Marc-André ter Stegen':'特尔施特根','Sergio Busquets':'布斯克茨','Sergi Roberto':'罗贝托'}
D['val']=[[k,r(v['p'],5),round(v['val'])] for k,v in sorted(va2['show'].items(),key=lambda x:x[1]['p'])]; D['ho']={c:[[HN[x['n']],r(x['share_mkt'],2),x['titles']] for x in v if x['n'] in HN] for c,v in ho.items()}
D['je']=JE['grid']; D['jl']={'去掉gd':'去掉真实比分','去掉ms':'去掉赔率','去掉rg':'去掉正负值（进球）','去掉rx':'去掉正负值（预期进球）','去掉px':'去掉预期进球加助攻','去掉ga':'去掉实际进球加助攻','只留gd+rg':'只留真实比分和进球正负值','不用赔率':'完全不用赔率','不用产出':'完全不用个人产出','全部':'六种全用','2013/14以后':'2013 年以后','23-32岁':'23–32 岁','26-35岁':'26–35 岁'}
D['og']=[[g['scope'],g['win'],g['metric'],g['den'],r(g['m']),r(g['r']),r(g['p'])] for g in L('output_grid')]
# ---- 重建的四级模型（69）：逐季影响、按赛事年份汇总的夺冠杠杆
bc=L('bridge_career'); bz=pd.read_pickle('data/cwpa_bridge.pkl'); bz=bz[bz.who!='neymar'].copy(); bz['ua']=bz.A1*bz.dl; bk={(a,g,int(y)):(float(q.ua.sum()),float(q.A1.sum())) for (a,g,y),q in bz.groupby(['who','cg','y'])}
D['br']=dict(s=[[[int(x['s']),r(x['age'],1),r(x['d']),r(x['lo']),r(x['hi']),int(x['pre'])] for x in bc['series'][w]] for w in ('messi','ronaldo')],u=[[r(v,5) for v in bk[(('messi','ronaldo')[q[0]],CP[q[1]],q[2])]] for q in D['cw']['s']],sd=[r(v,4) for v in bc['lvl']['sd']],rho=r(bc['lvl']['rho'],3))
json.dump(D,open('output/page_data.json','w'),ensure_ascii=False)
T=open('src/page_template.html',encoding='utf8').read(); open('output/index.html','w',encoding='utf8').write(T.replace('/*DATA*/null',json.dumps(D,ensure_ascii=False,separators=(',',':'))))
print('clubs',sorted(set(g.home)|set(g.away))); print(len(rows),'rows; page KB',len(open('output/index.html',encoding='utf8').read())//1024)
print({k:v for k,v in H['y_ms'].items() if k!='h'},{k:v for k,v in H['y_gd'].items() if k!='h'})
