# 五种脚本 AI 的无回合上限对战

2026-12-17 · 15×15 山谷 · 60 局 · 占领总部 20 · 全灭 40 · 投降 0 · 平局 0

行是观察方，列是对手。每格 6 局，行方先后手各 3 局。对角线留空，— 表示行方没有胜局。所有时长矩阵只统计行方获胜的对局。

轮数从 1 起，含结束时尚未完成的那轮。动作取 action_history 的记录条数，包括主动结束回合。一次攻击及其反击属于同一记录。双方面对同一地图，局数少，排名只适用于这批对局。

## 胜 / 平 / 负

| 行方 | Random | Beginner | Medium | Advanced | Master |
|---|---:|---:|---:|---:|---:|
| Random |  | 0 / 0 / 6 | 0 / 0 / 6 | 0 / 0 / 6 | 0 / 0 / 6 |
| Beginner | 6 / 0 / 0 |  | 5 / 0 / 1 | 2 / 0 / 4 | 2 / 0 / 4 |
| Medium | 6 / 0 / 0 | 1 / 0 / 5 |  | 3 / 0 / 3 | 0 / 0 / 6 |
| Advanced | 6 / 0 / 0 | 4 / 0 / 2 | 3 / 0 / 3 |  | 2 / 0 / 4 |
| Master | 6 / 0 / 0 | 4 / 0 / 2 | 6 / 0 / 0 | 4 / 0 / 2 |  |

## 平均获胜轮数

| 行方 | Random | Beginner | Medium | Advanced | Master |
|---|---:|---:|---:|---:|---:|
| Random |  | — | — | — | — |
| Beginner | 823.8 |  | 38.4 | 91.0 | 54.5 |
| Medium | 2,570.5 | 82.0 |  | 168.3 | — |
| Advanced | 26.3 | 37.2 | 58.7 |  | 32.0 |
| Master | 31.2 | 73.5 | 131.0 | 54.2 |  |

## 获胜轮数中位数

| 行方 | Random | Beginner | Medium | Advanced | Master |
|---|---:|---:|---:|---:|---:|
| Random |  | — | — | — | — |
| Beginner | 356.5 |  | 33.0 | 91.0 | 54.5 |
| Medium | 715.0 | 82.0 |  | 76.0 | — |
| Advanced | 26.0 | 36.5 | 61.0 |  | 32.0 |
| Master | 28.0 | 68.0 | 128.5 | 61.5 |  |

## 胜局双方平均总动作数

| 行方 | Random | Beginner | Medium | Advanced | Master |
|---|---:|---:|---:|---:|---:|
| Random |  | — | — | — | — |
| Beginner | 24,372.3 |  | 635.0 | 1,576.5 | 822.5 |
| Medium | 79,290.8 | 1,551.0 |  | 3,062.7 | — |
| Advanced | 546.3 | 658.8 | 1,055.7 |  | 532.5 |
| Master | 684.0 | 1,309.8 | 2,397.2 | 929.0 |  |

## 胜局行方平均动作数

| 行方 | Random | Beginner | Medium | Advanced | Master |
|---|---:|---:|---:|---:|---:|
| Random |  | — | — | — | — |
| Beginner | 9,516.8 |  | 322.6 | 733.0 | 477.5 |
| Medium | 28,925.0 | 994.0 |  | 1,411.0 | — |
| Advanced | 321.8 | 431.0 | 638.7 |  | 312.5 |
| Master | 387.3 | 834.0 | 1,356.5 | 508.2 |  |

## 最长对局

Medium 先手对 Random，种子 31。第 7,974 轮结束，双方共 246,639 条动作。胜者 Medium，原因 elimination。

## 复现协议

上游 77e0a549bfaabc0b6c5803cbbadb8c935c454c71。沿用 demo.py 中 VALLEY 及 RandomBot、SimpleBot（Beginner）、MediumBot、AdvancedBot、MasterBot。官方菜单的 AdvancedDifficultyBot 与 MasterDifficultyBot 另有补招规则，本次未使用。

GameState(max_turns=None)，不经 Gym，无墙钟判罚、循环判平或人为裁决。保留原版 RandomBot 每个玩家回合最多 20 次尝试的策略。游戏种子 7、19、31，独立 Random 实例沿用 Demo 设置，RandomBot 用 seed+2，其余各用 seed+1。换边时各自种子不变。默认经济、全兵种、无迷雾。

项目根目录执行 python bootstrap.py，再运行 python -X utf8 crossplay.py。运行依赖本地 Tkinter 模块，无需打开窗口。不同版本或其他配置可能出现永不结束的对局。逐局原始回放写入 outputs/crossplay，重复执行会覆盖同名文件。汇总前校验每局回放元数据及动作数。

[逐局 CSV](games.csv) 中 rounds 为完成整轮数，final_round 为结束轮次。[分组 CSV](pairs.csv) 含先后手胜局拆分。
