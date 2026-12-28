"""原始 CSV → data/lineups.pkl、data/events.pkl（当时用临时命令做的，这里补成脚本；上传前已核对与原文件完全一致）"""
import pandas as pd
pd.read_csv('data/raw/tm/game_lineups.csv.gz',usecols=['game_id','player_id','club_id','type','position'],dtype={'type':'category','position':'category'}).to_pickle('data/lineups.pkl')
pd.read_csv('data/raw/tm/game_events.csv.gz',low_memory=False).to_pickle('data/events.pkl')
