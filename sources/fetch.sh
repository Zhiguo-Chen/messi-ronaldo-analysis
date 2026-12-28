#!/bin/bash
# 下载原始数据到 data/raw/（在仓库根目录运行）。上游多数会持续更新，下载后请与 sources/manifest.tsv 核对。
UA="football-stats-research-script/1.0"
get(){ mkdir -p "$(dirname "$2")"; curl -sfL -A "$UA" -o "$2" "$1" || echo "失败 $1"; sleep 0.3; }

# 1. Transfermarkt 镜像、football-data.co.uk、国际比赛、engsoccerdata（部分）
while read -r u f; do [ -n "$u" ] && get "$u" "$f"; done < sources/urls.txt

# 2. engsoccerdata
B=https://raw.githubusercontent.com/jalapic/engsoccerdata/master/data-raw
get $B/belgium.csv data/raw/engsoc/belgium.csv
get $B/champs.csv data/raw/engsoc/champs.csv
get $B/england.csv data/raw/engsoc/england.csv
get $B/france.csv data/raw/engsoc/france.csv
get $B/germany.csv data/raw/engsoc/germany.csv
get $B/holland.csv data/raw/engsoc/holland.csv
get $B/italy.csv data/raw/engsoc/italy.csv
get $B/portugal.csv data/raw/engsoc/portugal.csv
get $B/scotland.csv data/raw/engsoc/scotland.csv
get $B/spain.csv data/raw/engsoc/spain.csv
get $B/turkey.csv data/raw/engsoc/turkey.csv

# 3. European Soccer Database
get https://huggingface.co/datasets/julien-c/kaggle-hugomathien-soccer/resolve/main/database.sqlite data/raw/esd/database.sqlite

# 4. Understat 射门（worldfootballR 存档）
for l in la_liga epl serie_a ligue_1 bundesliga; do get https://github.com/JaseZiv/worldfootballR_data/releases/download/understat_shots/${l}_shot_data.rds data/raw/ust/$l.rds; done

# 5. FBref（worldfootballR 存档）
B=https://github.com/JaseZiv/worldfootballR_data/releases/download/fb_big5_advanced_season_stats
for t in defense gca misc passing passing_types possession shooting standard playing_time; do
  get $B/big5_player_$t.rds data/raw/fbref/rel_$t.rds
  get https://raw.githubusercontent.com/JaseZiv/worldfootballR_data/master/data/fb_big5_advanced_season_stats/big5_player_$t.rds data/raw/fbref/big5_player_$t.rds
done
get https://github.com/JaseZiv/worldfootballR_data/releases/download/old_fb_big5_advanced_season_stats/big5_player_gca.rds data/raw/fbref/old_gca.rds
get https://github.com/JaseZiv/worldfootballR_data/raw/master/raw-data/fbref-tm-player-mapping/output/fbref_to_tm_mapping.csv data/raw/fbref/map.csv

# 6. Wyscout 公开事件数据（figshare）
get https://ndownloader.figshare.com/files/14464685 data/raw/wyscout/events.zip
get https://ndownloader.figshare.com/files/14464622 data/raw/wyscout/matches.zip
get https://ndownloader.figshare.com/files/15073721 data/raw/wyscout/players.json

# 7. StatsBomb 开放数据（比赛列表；逐场事件与名单由脚本按比赛编号读取同一仓库）
S=https://raw.githubusercontent.com/statsbomb/open-data/master/data
get $S/competitions.json data/raw/sb/competitions.json
for l in 2/27 12/27 9/27 7/27; do get $S/matches/$l.json data/raw/sb/m_${l/\//_}.json; done

# 8. messivsronaldo.app 页面
M=https://www.messivsronaldo.app
for w in messi ronaldo; do get $M/match-histories/$w-match-history/ data/raw/logs/${w}_history.html
  for k in goals assists; do get $M/$w-all-$k/ data/raw/logs/ag_$w-all-$k.html; done; done

# 9. RSSSF 页面（本地文件名 rsssf_<页名>.html；所在目录见 DATA_SOURCES.md）
for p in messi-intlg:messi ronaldo-intlg:ronaldo neymar-intlg:neymar-intlg maradona-intl:maradona-intl beckenbauer-intl:beckenbauer-intl; do get https://www.rsssf.org/miscellaneous/${p%:*}.html data/raw/logs/rsssf_${p#*:}.html; done
