"""取历届世界杯大名单与 FIFPro 最佳阵容（维基百科 API，单线程、限速）"""
import json,time,urllib.request,urllib.parse,urllib.error,os
def get(t):
    f=f"data/raw/wiki/squads/{t.replace(' ','_').replace('/','_')}.txt"
    if os.path.exists(f): return
    u='https://en.wikipedia.org/w/api.php?'+urllib.parse.urlencode(dict(action='query',prop='revisions',rvslots='main',rvprop='content',titles=t,redirects=1,format='json',formatversion=2,maxlag=5))
    for k in range(4):
        try:
            r=json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'football-stats-research-script/1.0'}),timeout=40)); p=r['query']['pages'][0]; x=p['revisions'][0]['slots']['main']['content']; open(f,'w').write(x); print(t,len(x)); break
        except urllib.error.HTTPError as e: w=int(e.headers.get('Retry-After') or 10); print(t,e.code,'等',w); time.sleep(min(w,30))
        except Exception as e: print(t,'失败',str(e)[:80]); break
    time.sleep(1)
for y in [1950,1954,1958,1962,1966,1970,1974,1978,1982,1986,1990,1994,1998,2002,2006,2010,2014,2018,2022]: get(f'{y} FIFA World Cup squads')
get('FIFPRO World 11')
