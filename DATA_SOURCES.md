# 数据出处

仓库**不包含任何原始数据和中间数据**。下载时间：2026-12-27 至 28。逐个文件的大小和 SHA-256 在 `sources/manifest.tsv`，下载命令在 `sources/fetch.sh`。

| 目录 data/raw/ | 来源 | 用途 |
|---|---|---|
| tm | [dcaribou/transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets)（文件地址见 `sources/urls.txt`） | 比赛、首发、换人、进球、身价 |
| ust | [worldfootballR_data](https://github.com/JaseZiv/worldfootballR_data) 的 `understat_shots` 发布包（原始来源 understat.com） | 逐脚射门与预期进球 |
| fbref | 同上，`fb_big5_advanced_season_stats`（原始来源 FBref） | 传球、带球、防守等细分 |
| fd | [football-data.co.uk](https://www.football-data.co.uk/data.php) | 赛果与早期、临场赔率 |
| intl | [martj42/international_results](https://github.com/martj42/international_results) | 国家队赛果与进球 |
| engsoc | [jalapic/engsoccerdata](https://github.com/jalapic/engsoccerdata) | 历史联赛与欧冠 |
| esd | [European Soccer Database](https://huggingface.co/datasets/julien-c/kaggle-hugomathien-soccer) | 2008–2016 首发与事件 |
| wyscout | [Pappalardo 等，figshare](https://figshare.com/collections/Soccer_match_event_dataset/4415000) | 2017/18 全事件 |
| sb | [StatsBomb open-data](https://github.com/statsbomb/open-data) | 早期扩展实验、历史比赛 |
| logs | [messivsronaldo.app](https://www.messivsronaldo.app/)、[RSSSF](https://www.rsssf.org/) | 两人逐场记录、点球、国家队出场 |
| wiki | 英文维基百科 API（世界杯大名单、金球奖、保利斯塔锦标赛词条的源码） | 历史球员扩展实验 |

RSSSF 页面分布在 `miscellaneous/`、`players/`、`tables*/` 几个目录。

## 复现时要知道的几点
1. **上游会更新。** transfermarkt-datasets、football-data、维基和各网页下载到的内容可能和当时不同。先比对 SHA-256，对不上时结果可能有小出入。
2. **没有做过从零重跑的整体验证。** `README.md` 的运行顺序来自研究过程；只核对过 `src/00_prepare_raw.py` 与原文件一致。
3. **有些步骤当时是临时命令，没有整理成脚本。** 内马尔对照、点球主罚数、造点次数的原命令在 `补录_一次性命令/`。早期历史球员实验（贝肯鲍尔等）和触球价值试验用到的部分中间文件（`sb_hist_lu`、`sb_liga15_lu`、大名单下载等）没有补录，这些内容都不进结论。
4. 使用各来源数据请遵守它们各自的条款。

## 没有上传
`data/` 全部（原始约 0.9 GB，连中间结果约 2.7 GB），以及 `output/` 里超过 300 KB 的逐人评分 CSV（由脚本生成）。
