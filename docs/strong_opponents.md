# Reinforce Tactics 强对手调查

目标是在现用引擎 77e0a549bfaabc0b6c5803cbbadb8c935c454c71、15×15 Valley、无雾、双人环境寻找有公开战绩且能复现的对手。公开检索没有证明不存在更强实现。

- [官方赛事页](https://www.reinforcetactics.com/docs/tournaments/) 有一组 AdvancedBot 对 Claude Haiku 4.5 为 14 胜 2 平。不同地图、版本、回合约束的结果不可直接与本项目排名拼接。
- [官方 AlphaZeroBot](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/game/alphazero_bot.py) 提供网络和 MCTS 对战接口。[锦标赛说明](https://www.reinforcetactics.com/docs/tournament-system/) 也支持加载训练模型。仅有接口无法确定棋力。
- 查阅 GitHub 仓库名、描述、README 和默认分支文件清单，包含 [fffnod](https://github.com/fffnod/reinforce-tactics)、[SebanDan](https://github.com/SebanDan/reinforce-tactics) 和 [devcat520](https://github.com/devcat520/reinforce-tactics-)。未在这些清单发现常见格式的可用预训练权重。Hugging Face 模型名检索 reinforce-tactics 和 reinforcetactics 未找到匹配。未运行外部代码。
- 开普敦大学 Gideon Sweijd 的[分层强化学习论文](https://projects.cs.uct.ac.za/honsproj/cgi-bin/view/2026/mckeag_scott_sweijd.zip/member2_gideon_files/final_paper.pdf) 研究对手变化后的适应，使用固定 8×8 地图，脚本对手包括 Simple 和 Medium。论文所列 [GitLab 仓库](https://gitlab.cs.uct.ac.za/swjgid001/reinforce-tactics) 要求认证，未验证权重。没有找到胜过当前 Master 的 15×15 成绩。

## 本地直接对抗

python -m bots.search.monte_carlo_bot.head_to_head 使用 401–405 五个新种子交换先后手。实战对手为离线首选固定骑士，沿用相同 Medium 战术执行器。在线版仍在骑士、狂战士和法师之间选择，内部模拟对手仍是 Medium。固定骑士也经过离线筛选，本实验只能检验在线选择相对固定策略的表现。未决记录 open，单独列出。历史对手测试的种子不同，不据此作跨组实力排名。

本次在线版 4 胜 5 负 1 未决，先手 1 胜 3 负 1 未决，后手 3 胜 2 负。404 号先手到第 1190 轮超过 20,000 条动作记录，未计平局。结果见 bots/search/monte_carlo_bot/head_to_head.json。已结束局 4/9，未显示稳定优势，五对种子不足以断言孰强。

固定骑士是 policy_search.strategy 中的 MediumBot 实例。骑士招募排第一，其他兵种同级，按价格从低到高，同价用种子随机打破平局。关闭战士占比上限与反制招募覆盖。攻击逻辑不变。上游 game/bot.py 的 MediumBot.move_and_act_units 先继续占领，再协调集火，最后处理其他单位。集火在可击杀目标中优先打断占领，否则优先高价目标，再偏好所需攻击者少的目标。骑士移动至少三格触发冲锋由引擎决定，并非该策略新增规则。
