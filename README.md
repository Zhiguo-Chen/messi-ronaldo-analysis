# 梅西 vs C罗：反事实分析

## 给审查者（先读这里）
- 完整论文（第二版）：[公开汇报/研究报告_第二版.md](公开汇报/研究报告_第二版.md)。第一版保留在 [公开汇报/研究报告.md](公开汇报/研究报告.md)；幻灯片 `公开汇报/汇报幻灯片.html`（下载后用浏览器打开）仍是第一版的内容
- 第二轮外部审查的复算：[补充_第二轮外审/说明.md](补充_第二轮外审/说明.md)
- 数据出处与下载：[DATA_SOURCES.md](DATA_SOURCES.md)。仓库不含数据；下载后放在 `data/raw/`，先运行 `python3 src/00_prepare_raw.py`
- 审查要求：[独立审查提示词.md](独立审查提示词.md)。注意：仓库里也有现行结论和此前的审查记录，做盲审的话请先别读它们
- 依赖：Python 3，pandas、numpy、scipy、pyreadr、matplotlib

下面是项目原有的说明（其中提到的 `data` 链接和移动硬盘只适用于原作者的电脑）。

- 报告：`output/index.html`（浏览器直接打开）。总审查之前的旧版留在 `output/index_v1.html`
- 总审查的规则、自查、两个独立审查、每条意见怎么处理：`总审查方案.md`
- 外部审查一（Gemini）的检验和逐条处理：`外部审查处理方案.md`；外部审查二（型号未注明）：`外部审查处理方案_第二份.md`
- 冠军范围、替补定义：`冠军范围收窄方案.md`；早期赔率换临场赔率：`临场赔率复算方案.md`；三把尺子加权合并：`加权合并方案.md`
- 按时间的旧记录：`研究记录.md`（部分数字已改正或撤回，不要直接引用）
- `data` 链接到移动硬盘 `data`，跑脚本前先挂载；只看报告不需要。原始数据下载地址见 `data/raw/urls.txt`

## 现行结论（2026-12-28 换用临场赔率后）

| 问题 | 梅西 | C罗 | 梅西更高的把握 | 能说到什么程度 |
|---|---|---|---|---|
| 能力：每 90 分钟多带来的净胜球 | .30 | .15 | 校准后 81%–92%（五种去重算法，误差放大 1.55–1.8 倍；盲审 81%–85%） | 倾向梅西，不是定论。临场赔率（2012 年后）差 .16–.19，方向和幅度都接近；29–35 岁也倾向梅西，但只有 76%–86% |
| 贡献：进球和助攻推高夺冠概率的得分 | 11.4 | 10.5 | 63%（168 种记法 35%–91%） | 分不出高下 |
| 附注：假如没有他，少几座冠军（换成同身价前锋；模型、临场赔率、真实比分按误差加权合并） | 约 7.6（95% 4.0–10.5） | 约 4.0（95% 2.0–5.5） | 不比较 | 由能力推出，不是另一份证据；换权重后峰会移到 6.7–9.2 和 2.5–4.7 |

欧冠得分C罗更高（74%），国家队大赛梅西更高（93%）。能力只说“倾向”的原因：模型偏自信，校准后最低的版本是 81%；把握机会一关没过；最顶尖 1% 球员用比赛证实不了；真实比分在缺阵时跌得比模型和赔率都多，原因没查清。

## 思路

三个量，各答一个问题：
1. **能力**：他在场时球队每 90 分钟多赢多少。创造机会（37 项个人数据的定价 + 收缩后的有他没他）加上把握机会。定价只用没有三位主角的比赛。
2. **比赛分量（桥梁）**：这一场多一个净胜球，夺冠概率提高多少。只负责换算，只用当天已知的信息。
3. **贡献**：他实际的进球和助攻，在当时的比分、时间和争冠形势下把夺冠概率推高了多少。

三条规则：同一份信息在同一个数里只进一次；来自同一批数据的两个数不算两份证据，不数几胜几负；只有通过检验的量才能支持“谁更强”。

从微观到宏观，每一级都要单独验证：

| 从哪到哪 | 脚本 | 验证 | 结果 |
|---|---|---|---|
| 动作 → 机会 | 60–66、93 | 只用过去赛季预测换人后的变化 | 过，斜率 1.10 |
| 机会 → 进球 | 64、65 | 过去的把握能力能否延续 | 没过，斜率 1.46，上限 1.4 |
| 球员 → 球队 | 95 | 591 场没见过的跨联赛欧战 | 过，相关 .35，打乱后 .01 |
| 球队 → 整季 | 105 | 个人相加还原多少球队差距 | 44%–59%，其余不分给任何人 |
| 赛季 → 冠军 | 117 | 夺冠概率合计对实际冠军数 | 过，29.6 对 32 |
| 顶尖攻击手（赔率） | 130–133 | 确定缺阵时赔率跌多少 | 过，斜率 .80 |
| 最顶尖 1%（比赛） | 70 | 缺阵时球队是否真的变弱 | 证实不了 |

## 复现现行结论
在项目根目录依次运行。中间结果写到 `data/audit/`（可用环境变量 `AUD` 改位置）。

    # 数据与能力模型
    python3 src/01_parse_history.py; python3 src/02_build_matches.py; python3 src/04_segments.py; python3 src/08a_prep.py; python3 src/36b_name_mismatch.py; python3 src/60_fbref.py; python3 src/61_bridge_data.py   # 36b 必须在 61 之前
    # 62–70 的命令见《研究记录.md》第六阶段
    for s in 2016 2017 2018 2019 2020 2021 2022 2023 2024 full; do python3 src/93_audit_fit.py $s; done   # 五种去重版本
    python3 src/94_overlap.py; python3 src/103_copy_test.py            # 重复计算检查
    python3 src/95_cross_league.py; python3 src/97_movers.py           # 跨联赛考试
    python3 src/96_measures.py; python3 src/100_reference.py; python3 src/104_same_team.py; python3 src/105_cross_check.py
    # 比赛分量与贡献账本
    python3 src/20_league_leverage.py; python3 src/21_cup_leverage.py; python3 src/22_cwpa.py; python3 src/81_knockout.py
    for i in 0 1 2; do python3 src/110_noleak_league.py $i 3; done; python3 src/111_ledger_fix.py
    python3 src/113_ledger_v2.py; python3 src/118_ledger_pens.py; python3 src/119_choice_map.py
    # 假如没有他：整季、整届拿掉
    for w in messi ronaldo neymar; do python3 src/112c_cup_removal.py $w; done; for i in 0 1 2; do python3 src/112l_league_removal.py $i 3; done
    python3 src/114_whole_removal.py; python3 src/117_expected_titles.py
    # 单项、审查复核、盲审、页面
    python3 src/120_single_facts.py; python3 src/115_review_checks.py; python3 src/116_net_shots.py
    python3 src/92_blind_package.py; python3 src/122_blind_unmask.py data/audit/blind
    python3 src/130_market_exam.py; python3 src/131_market_stars.py; python3 src/132_market_focal.py; python3 src/133_focal_vs_curve.py   # 赔率旁证
    python3 src/134_same_age.py; python3 src/135_calibration.py; python3 src/136_same_age_sub.py   # 第二份外部审查：同龄、把握校准
    python3 src/138_which_ruler.py; python3 src/139_title_combined.py; python3 src/140_absence_placebo.py; python3 src/137_after_europe.py   # 冠军范围、真实比分、沙特和美职联试算
    python3 src/143_odds_pricing.py; python3 src/144_closing_odds.py; python3 src/145_closing_table.py; python3 src/146_calibration_clo.py; python3 src/146_calibration_pre.py; python3 src/147_offset_closing.py AM,CF; python3 src/148_stars_closing.py; python3 src/149_final_titles.py; python3 src/150_since2012.py   # 临场赔率
    python3 src/151_pooled.py; python3 src/152_pooled_plot.py   # 三把尺子加权合并（冠军数附注）
    python3 src/121_page_data.py; python3 src/15_build_page.py

`src/superseded/` 是总审查中途被取代的版本（杯赛按次序分解、改正前的账本、旧页面生成脚本），只留作记录。

## 舍弃了什么
| 内容 | 脚本 | 原因 |
|---|---|---|
| 九个维度、140 个口径、几胜几负 | 13、14、39 | 维度重叠；“点球超出预期”的 20 格把罚丢当成 0，作废 |
| 旧联合估计、1296 组设定 | 34–41 | 没通过检验 |
| 冠军难度、稀缺度加权 | 25、28 | 与比赛分量重复 |
| 进球和助攻各记满分、“扣掉替补” | 82、85 | 一个进球记了两次；只算进了的球，没算踢丢的 |
| 逐场相加的杯赛贡献、时机项 | 69 | 把“这届走得远”和“恰好在关键时刻”的运气算成功劳 |
| 触球价值、公认排名训练、贝肯鲍尔对穆勒、范戴克对前锋 | 42–52、87 | 没通过各自的检验，不能跨位置比较 |
| 561 场替补价值、机会成本、霍利和乔丹 | 08、16、30–32 | 帮助理解，不提供新证据 |

## 数据更正
- 2022/23 起 Understat 存档的主客字段改名，旧版把这些射门全算给客队。已修正，修正前的结果在 `data/backup_before_side_fix/`。
- 37 项字段里的 32 项 FBref 细分从 2017/18 才有，此前只有 5 项。
- 生涯记录没有逐场罚丢点球。分赛事的主罚数另取自同一网站，存为 `data/pens_taken.csv`。
- 2009/10 欧冠半决赛首回合（国际米兰 3-1 巴萨）来源误记为 2009-04-20，已在 `src/21_cup_leverage.py` 改为 2010-04-20。
- 欧冠两回合到 2020/21 为止有客场进球规则，旧账本没有算，已在 111、112c 改正。

## 其他方案文件（正文锁定，只追加执行记录）
`分析方案.md`、`联合估计方案.md`、`影响力重建方案.md`、`分时段同尺子方案.md`、`基准考试方案.md`、`贝肯鲍尔与穆勒方案.md`、`触球价值方案.md`、`触球价值方案_第二版.md`
