import sys,json,zipfile,pandas as pd
L=sys.argv[1]; z=zipfile.ZipFile('data/raw/wyscout/events.zip'); e=json.loads(z.read(f'events_{L}.json')); T=lambda q:{t['id'] for t in q['tags']}; o=[]
for q in e:
    t=T(q); p=q['positions']; o.append((q['matchId'],q['matchPeriod'],q['eventSec'],q['teamId'],q['playerId'],q['eventName'],q['subEventName'],p[0]['x'],p[0]['y'],101 in t,102 in t,403 in t,1801 in t,302 in t or 301 in t))
pd.DataFrame(o,columns='m per sec team pl ev sub x y goal own head acc key'.split()).assign(lg=L).to_pickle(f'{sys.argv[2]}/ev_{L}.pkl'); print(L,len(o))
