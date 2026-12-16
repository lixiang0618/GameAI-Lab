# Reinforce Tactics 游戏规则核对

核查日期 2026-12-16 至 17。上游 kuds/reinforce-tactics **0.3.3**，固定提交 [77e0a549bfaabc0b6c5803cbbadb8c935c454c71](https://github.com/kuds/reinforce-tactics/tree/77e0a549bfaabc0b6c5803cbbadb8c935c454c71)，与本项目 bootstrap.py、实际检出的 HEAD 一致。文中行号都指这次提交。默认研究标准 1v1、全兵种、无迷雾、无 engine_overrides。证据优先级为执行结果、同版源码、同版 [README](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/README.md#L174-L180) 和[官网文档源文件](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/docs-site/docs/game-mechanics.md)。线上文档页本次无法直接读取，不假定线上版本与此提交一致。

**阅读边界**　GameState 管规则，StrategyGameEnv 管训练交互，GameAI-Lab 的 [demo.py](../demo.py) 用 Tkinter 绘制自定义棋盘，调用上游机器人。上游 GUI、Demo、Gym 支持的按钮与动作并不完全相同。本文没有改动游戏或训练模型。

## 规则核对表

Confirmed 表示与初步理解一致，Corrected 表示需要修正或限定，Missing 表示新增信息，Unverified 表示尚无足够证据。源码链接可直接跳到相应行。P 指[本项目边界测试](../tests/test_game_rules.py)。

| Rule | Initial Understanding | Actual Implementation | Status | Source |
|---|---|---|---|---|
| 模式 | 1v1、1v1v1、2v2 | 核心支持，队伍可从 HQ 编码或 teams 指定。Gym 的观察只支持 1v1 | Confirmed | [game_state.py L120–189](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L120-L189)、[observation.py L199–209](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/observation.py#L199-L209) |
| HQ | 占领即胜 | 两队间夺敌 HQ 立即胜。三方以上只在失去最后 HQ 时淘汰原主，中立 HQ 不触发胜利 | Corrected | [game_state.py L543–557](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L543-L557) |
| 零单位 | 全灭出局 | 开局零单位继续。死亡事件使最后一个单位消失才检查，仍有兵营也出局 | Corrected | [game_state.py L512–525](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L512-L525)、P |
| 投降 | 可投降 | resign 淘汰该玩家，1v1 立即结束。Demo 无投降按钮 | Confirmed | [game_state.py L1613–1639](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1613-L1639) |
| 回合上限 | 未定 | 核心默认 None，满整轮判 max_turns_draw，无积分裁决 | Missing | [game_state.py L1507–1557](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1507-L1557) |
| 超时 | 与平局关系未定 | Gym 步截断、引擎上限平局和外部进程超时分别统计 | Missing | [gym_env.py L2148–2156](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L2148-L2156) |
| 收入 | 初始 250，HQ/建筑/塔 150/100/50 | 按所有权逐座相加，无余额封顶逻辑 | Confirmed | [rules.py L130–143](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rules.py#L130-L143)、[mechanics.py L895–935](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L895-L935)、[game_state.py L1599–1605](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1599-L1605) |
| 首回合 | 先手无收入、后手有 | 默认成立，begin_first_turn 可改 | Confirmed | [game_state.py L394–397](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L394-L397)、[engine_config.py L270–285](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/engine_config.py#L270-L285)、P |
| 生产 | 己方空生产格 | 仅本人的 b，HQ、塔和队友建筑不可用 | Confirmed | [legal_actions.py L52–76](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/legal_actions.py#L52-L76) |
| 数量限制 | 未定 | 默认每人达到 50 个单位时禁止新购，场景超额单位不会被删除，无独立回合购买数或每栋次数计数 | Missing | [legal_actions.py L248–269](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/legal_actions.py#L248-L269)、[engine_config.py L215–235](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/engine_config.py#L215-L235)、P |
| 新兵 | 未定 | 移动和行动默认关闭，加速可立即刷新，移开后同格可再买 | Missing | [unit.py L45–51](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/unit.py#L45-L51)、[game_state.py L1261–1275](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1261-L1275)、P |
| 八兵种 | 所给五项基础值 | 逐项与 UNIT_DATA 一致，详见下表 | Confirmed | [rules.py L63–128](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rules.py#L63-L128)、[unit.py L114–148](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/unit.py#L114-L148) |
| 技能 | 麻痹、治疗、强化、加速 | Cure 只解麻痹。加速仅限本人其他单位，攻防增益可给自己 | Corrected | [rules.py L164–204](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rules.py#L164-L204)、[mechanics.py L210–265](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L210-L265) |
| 移动 | 四邻、穿友不穿敌、落点空 | 明视下成立。迷雾下隐藏敌人可中断路径 | Confirmed | [legal_actions.py L78–127](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/legal_actions.py#L78-L127)、[fog.py L279–307](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/fog.py#L279-L307) |
| 地形 | 地形影响战斗 | 山上弓手射程与视野增加，森林提升 Rogue 躲反击概率，道路默认不加速 | Confirmed | [unit.py L139–148](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/unit.py#L139-L148)、[mechanics.py L455–466](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L455-L466)、[terrain_rules.py L1–31](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/terrain_rules.py#L1-L31) |
| 地图 | 尺寸未定 | 随机生成最小 20×20，数组和逻辑 CSV 可更小 | Missing | [file_io.py L44–122](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/utils/file_io.py#L44-L122)、[file_io.py L312–381](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/utils/file_io.py#L312-L381) |
| 占领 | 50/40/30，扣当前 HP | 八种都能占，转属后回满。走开和阵亡的恢复方式不同 | Confirmed | [rules.py L145–151](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rules.py#L145-L151)、[mechanics.py L818–893](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L818-L893)、P |
| 建筑治疗 | 未定 | 回合开始收钱后付费治疗，塔 1，HQ/建筑至多 2 | Missing | [game_state.py L1378–1498](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1378-L1498) |
| 伤害 | 攻防与状态有关 | 默认不按剩余血量衰减，逐阶段截断，详见公式 | Confirmed | [mechanics.py L325–395](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L325-L395) |
| 反击 | 可能为正常伤害 80% | 使用防守者自身射程基础值乘 0.8 后取整，随后重新计算攻防 | Corrected | [mechanics.py L375–395](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L375-L395)、[mechanics.py L451–467](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L451-L467) |
| 随机 | 闪避 | 仅主动攻击的 Rogue 可能避开反击，普通受击无此判定 | Corrected | [mechanics.py L410–417](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L410-L417)、[mechanics.py L455–466](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L455-L466) |
| 行动 | 买、移动、攻击、结束 | 不强制先买。普通移动后可行动，攻击或技能后不可再移动，刷新例外 | Corrected | [game_state.py L826–854](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L826-L854)、[game_state.py L1015–1025](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1015-L1025) |
| 动作编码 | 六维十类 | MultiDiscrete 成立，Heal 和 Cure 合并，另有 Flat Discrete | Confirmed | [gym_env.py L73–86](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L73-L86)、[gym_env.py L1557–1647](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1557-L1647) |
| 非法与掩码 | 未定 | 核心按动作检查，Gym 默认非法项 −10，六维独立掩码无法保证组合合法 | Missing | [game_state.py L1758–1846](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1758-L1846)、[gym_env.py L1527–1547](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1527-L1547)、[gym_env.py L1997–2004](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1997-L2004) |
| 观察 | 未定 | 核心数组和 Gym 观察编码不同，Gym 为 11/16/5，见下文 | Missing | [game_state.py L1978–2089](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1978-L2089)、[observation.py L11–75](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/observation.py#L11-L75) |
| 奖励 | 未定 | Gym 将动作、非法项、势差与终局项相加。Demo 不计训练奖励 | Missing | [env_schema.py L105–187](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/env_schema.py#L105-L187)、[gym_env.py L1966–2040](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1966-L2040) |
| 双控及自博弈 | 未定 | 核心按座位独立操作，Gym 提供 self 对手工厂 | Confirmed | [gym_env.py L1426–1434](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1426-L1434)、[gym_env.py L2378–2405](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L2378-L2405) |
| 复现 | 可设种子、复制、回放 | 地图、对局及策略 RNG 需分别固定。搜索副本不保留此前日志 | Confirmed | [game_state.py L229–243](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L229-L243)、[game_state.py L1922–1940](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1922-L1940)、[game_state.py L2096–2120](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L2096-L2120) |
| 跨平台复现 | 未定 | 未验证不同系统、依赖版本下逐动作完全一致 | Unverified | 本次仅 Windows CPU |
| 极限地图与外层超时 | 未定 | 未确认全产品统一最大边长或所有赛事运行器统一墙钟限制 | Unverified | [file_io.py L312–381](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/utils/file_io.py#L312-L381)、[gym_env.py L789–815](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L789-L815) |

## 1　胜负与结算顺序

一个玩家的行动期称为玩家回合，全体座位轮转一次称为整轮。玩家 1 在 turn_number=0 先走。GameState.end_turn 处理离开建筑、建筑恢复、切换座位、跨末座时整轮加一，先检查上限再开始新回合。跳过被淘汰者。非终局时 _begin_turn 依次处理本人状态计数、就绪和移动记录、收入、建筑自动治疗、视野更新。可直接交棒，合法动作未用完也可以。见 [game_state.py L1528–1611](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1528-L1611)。

1v1 的 end_reason 包括 hq_capture、elimination、resign、max_turns_draw。winner 为玩家号，平局为 None。反击导致进攻方最后一个单位死亡同样判负。多人局若仍有多个阵营，移除淘汰者单位，建筑转中立，保留耐久，跳过其座位，最后只剩一队才结算。2v2 需按 winner 所属队统计。地图 h_3_1 表示玩家 3 属于队 1，未声明时每人一队。盟友可穿越、支援、参与夹击，金钱、生产、视野仍按玩家分开。参见 [game_state.py L475–557](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L475-L557)、[visibility.py L148–166](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/visibility.py#L148-L166)。

引擎不按现实秒数或重复局面判平。项目 arena.py 的 40 轮、Demo 的 7×5 和 9×7 的 40 轮、15×15 的 120 轮都是调用方配置。报告把上限平局单列 timeout，保留引擎原因，不能再把它重复加到普通平局。上游旧回放可用 legacy_end_rules，旧版多方夺任一 HQ 即胜，失去单位者也可能保留轮次和经济，见 [engine_config.py L288–300](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/engine_config.py#L288-L300)。

## 2　经济与建筑

标准账户只在初始化、回合收入、招募和自动治疗等处更新。例子取 7×5 的一座 HQ 和一座 Building，开局两人各 250，先手空过后后手为 500。15×15 每人两座 Building，后手第一次行动前为 600。若先手也启用 begin_first_turn 则先手也先收款。购买按当前可用兵种、余额、本人单位数和格子逐次检查，成功即扣款并占格。place_unit 为测试或布置场景的接口，绕过正常购买，不能用它判断生产合法性。见 [game_state.py L880–947](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L880-L947)。

| 地块 | 编码 | 耐久 | 每次收入 | 生产 | 本人单位自动回复 |
|---|---|---:|---:|---|---:|
| 总部 | h | 50 | 150 | 否 | 2 |
| 普通建筑（Demo 标为兵营） | b | 40 | 100 | 是 | 2 |
| 塔楼 | t | 30 | 50 | 否 | 1 |

自动治疗只对本人受伤单位，按到扫描找到的首个敌方 HQ 的曼哈顿距离升序。费用 round(单位价格 / 最大 HP × 实际回复 HP)，受缺血量和余额限制。HQ 与建筑尝试从可补上限降至 1，塔只尝试 1。余额不足则不补，不透支。主动 Cleric 治疗另算。

Seize 需要单位站在非己方、非盟方的可占格并有行动权。站上去不会自动占领。每次扣当前 HP，耐久 ≤0 立即转属并回满，随后按阵营规则判断 HQ。未离格可保留进度。正常移动离开时，玩家回合结束检查移动起点，格子仍空才直接回满。若单位死在受损建筑上，置 regenerating，每个玩家回合结束空格恢复 int(最大耐久 × 0.5)，不超过上限，格子有人会停止恢复。相关路径 [legal_actions.py L227–230](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/legal_actions.py#L227-L230)、[game_state.py L1112–1147](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1112-L1147)、[game_state.py L1326–1376](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1326-L1376)、[game_state.py L1528–1536](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1528-L1536)、[mechanics.py L818–893](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L818-L893)。

## 3　兵种、技能和状态

基础值逐项从 [rules.py L63–128](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rules.py#L63-L128) 核对。射程为曼哈顿距离，包含端点，不按绕行路径计算。双攻击值依次为距离 1 和 2。默认八种全开，支持 enabled_units 子集。

| 编号 | Unit | Cost | HP | 移动 | 攻击 | 防御 | 射程 | 触发与限制 |
|---:|---|---:|---:|---:|---|---:|---|---|
| 0 | W Warrior | 200 | 15 | 3 | 10 | 6 | 1 | 普通近战，无主动特技 |
| 1 | M Mage | 300 | 10 | 2 | 8/12 | 4 | 1–2 | Paralyze 距离 1–2，可攻击且未麻痹的敌人，CD 2 |
| 2 | C Cleric | 200 | 10 | 3 | 2 | 4 | 1 | Heal/Cure 距离 1–3，活的友军，不含自己，无独立 CD |
| 3 | A Archer | 250 | 15 | 3 | 5 | 1 | 2–3 | 山地 2–4，不能攻击相邻格 |
| 4 | K Knight | 350 | 18 | 4 | 8 | 5 | 1 | 移动位移 ≥3 触发 Charge，主击 ×1.5 |
| 5 | R Rogue | 350 | 12 | 4 | 9 | 3 | 1 | 目标正交相邻有另一存活友军则 Flank ×1.5。闪避见下 |
| 6 | S Sorcerer | 350 | 12 | 2 | 6/8 | 3 | 1–2 | Haste 1–2，攻防 Buff 0–2，三项各自 CD 2 |
| 7 | B Barbarian | 400 | 20 | 5 | 10 | 2 | 1 | 普通近战，无额外主动技 |

- **计数**　tick_statuses 只在所属玩家回合开始扣正计数。CD 2 从施放到下次己方回合变 1，再下次变 0 可用。麻痹写入 3，目标随后两个回合分别为 2、1，第三次归零。麻痹期间不能移动、行动、反击或重复被麻痹。旧说明中常量 3 是存储值，当前 PARALYZE_DURATION=2 表示实际错过的回合。[rules.py L164–204](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rules.py#L164-L204)、[mechanics.py L541–568](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L541-L568)、[mechanics.py L753–799](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L753-L799)。
- **治疗与解除**　受伤才可 Heal，增加 min(7, 缺失 HP)，不收费。Cure 只解除麻痹，置 can_move 与 can_attack 为真，仍须轮到所属玩家。[mechanics.py L576–626](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L576-L626)。
- **加速**　只给本人未麻痹、无待用加速的其他单位。已耗尽者立即刷新，包括新兵。还有行动者先排队，消耗行动或普通 Wait 后刷新一次，移动距离从零开始，不能把待用加速留到下个己方回合。同一个待用状态不重复叠加。[mechanics.py L244–265](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L244-L265)、[game_state.py L826–854](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L826-L854)、[game_state.py L1238–1281](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1238-L1281)、[unit.py L300–337](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/unit.py#L300-L337)。
- **攻防强化**　可给自己、本人单位或队友。相同增益未过期不能重复施放，攻防两种可并存。自身阵营中本人单位计 3（含施放回合），给其他玩家的队友计 4，使其覆盖三个本人回合。攻击增益提高输出 50%，防御增益将防后伤害减半。[mechanics.py L665–751](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L665-L751)。

## 4　地图、移动与信息边界

- **地图输入**　CSV 字符串或二维数组，坐标 (x,y) 对应数组 [y,x]。代码 p 草地、w 水域、m 山、f 森林、r 道路、b 普通建筑、h 总部、t 塔、o 海洋。建筑可附玩家号。FileIO.load_map 区分逻辑图和 UI 补边。generate_random_map 对宽高各取至少 20，在草地上随机放森林、山、水，在角落附近写 1–4 位玩家的 HQ 和两个建筑，再在草地放塔。不能假定严格对称或所有路径连通。Gym 无文件时构造阶段用 map_seed 生成 20×20，reset(seed) 不重抽地形。[file_io.py L19–122](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/utils/file_io.py#L19-L122)、[file_io.py L312–381](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/utils/file_io.py#L312-L381)、[gym_env.py L910–916](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L910-L916)。
- **寻路**　四方向，水域和海洋阻挡。可穿同方单位，目标格必须无已知单位。默认进入可走格都花 1 移动力，用 BFS。terrain_move_cost 指定非等价消耗时用 Dijkstra。道路加速、山林减速都要显式开启。骑士默认取起点终点曼哈顿位移，charge_distance=path 才取实际经过的步数。[unit.py L190–282](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/unit.py#L190-L282)、[legal_actions.py L78–123](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/legal_actions.py#L78-L123)、[mechanics.py L94–122](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L94-L122)、[game_state.py L1015–1021](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1015-L1021)、[terrain_rules.py L1–46](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/terrain_rules.py#L1-L46)。
- **迷雾**　默认关闭。simple_radius 用切比雪夫距离形成方形视野，不用攻击的曼哈顿距离。W/M/C/K/S 半径 3，A/R 为 4，B 为 2，单位站山上 +1。本人 h/b/t 为 4/3/5。状态 0 未探索、1 探索过但当前看不到、2 可见。看不见的建筑只用记忆，隐藏敌军不出现在观察。forest_concealment 与 hq_always_visible 为可选项，前者使林中单位需敌方单位贴近才可见。[visibility.py L26–48](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/visibility.py#L26-L48)、[visibility.py L148–192](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/visibility.py#L148-L192)、[visibility.py L409–429](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/visibility.py#L409-L429)、[terrain_rules.py L20–31](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/terrain_rules.py#L20-L31)。
- **伏击**　路径只考虑已知阻挡，遇隐藏敌人提前停止，移动已消耗且不能撤销。攻击检查移动前的敌人位置快照，刚发现的敌人不能由该单位立即攻击。一般撤销要求仍能行动且原格空，迷雾下还要求最近一步和可恢复的快照。[fog.py L241–307](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/fog.py#L241-L307)、[game_state.py L949–1025](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L949-L1025)、[game_state.py L1667–1692](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1667-L1692)。

## 5　战斗的实际取整顺序

依据 GameMechanics.hit_damage、counter_hit_damage、_modified_hit 和 attack_unit，见 [mechanics.py L325–467](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/mechanics.py#L325-L467)。以下 int 对非负数向下截断。先判断有效射程，超出范围无命中，不应用最低伤害。

~~~text
base = 根据距离取攻击值
scale = 1                         # 默认 flat
      或 当前 HP / 最大 HP         # 可选 hp_scaled
d = base × scale
若触发冲锋或夹击，d = int(d × 1.5)
若输出者有攻击增益，d = int(d × 1.5)
d = max(1, int(d × (1 - min(0.9, 0.05 × 受击者防御))))
若受击者有防御增益，d = max(1, int(d × 0.5))
~~~

冲锋与夹击由不同兵种触发。夹击只要求另一友军正交邻接目标，不要求位于正对面。主击后存活、未麻痹、按自身射程能打到攻击者才反击。对 Archer 还限定反击者为 A/M/S。反击不要求其本回合仍有主动攻击权，不递归触发第二次反击。

反击起点为 int(防守者对应距离基础攻击 × 0.8 × scale)，hp_scaled 用主击后剩余 HP。跳过冲锋与夹击，接着走同一攻击增益、防御、减伤流程。例：满血 W 对 W，主击 int(10×0.7)=7，反击 int(int(10×0.8)×0.7)=5。实测相符。有效反击遇主动攻击的 Rogue，才用 GameState.rng 抽一次，平地 15%、森林 30% 概率反击归零。这是当前战斗结算唯一随机项。死亡移出 units、刷新缓存与视野、检查淘汰。日志中的名义伤害可高于剩余 HP，计算实际损血应看前后 HP。[game_state.py L1052–1148](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1052-L1148)、[gym_env.py L1716–1728](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1716-L1728)。

## 6　行动与合法性

正常单位有 can_move 和 can_attack 两个标记。一次移动可以走多格，停下后不能把剩余步数留作第二次移动。可以直接攻击、施法或占领，也可以先移动再做其中一项。成功执行后 _consume_action 同时关闭两项，除非加速刷新。购买、不同单位的移动和行动可穿插。end_unit_turn 是单个单位等待，end_turn 才交给下一人。结束回合不要求所有单位用完。[game_state.py L826–854](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L826-L854)、[game_state.py L1144–1187](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1144-L1187)、[game_state.py L1368–1376](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1368-L1376)、[game_state.py L1641–1666](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1641-L1666)。

get_legal_actions(player) 按玩家缓存，突变后失效。create_unit 筛选兵营和兵种。move 按可达空格枚举。攻击和技能检查角色、状态、CD、敌友、视野、距离。seize 检查脚下建筑。end_turn 为布尔值。执行前可查 is_legal，执行后读 apply_action(...).accepted。合法格式但不可执行的请求通常拒绝且不扣费。未知 kind 会抛 ValueError，缺字段也可能抛异常。终局后应停止调用，不能仅凭菜单项判断。[legal_actions.py L248–340](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/legal_actions.py#L248-L340)、[game_state.py L1758–1874](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1758-L1874)。

### Gymnasium 动作

默认 MultiDiscrete([10,8,W,H,W,H])，字段为 (action_type,unit_type,from_x,from_y,to_x,to_y)。兵种编号见第 3 节。未使用的字段在标准编码里通常填 0。动作定义 [gym_env.py L73–86](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L73-L86)、[gym_env.py L1102–1140](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1102-L1140)、[gym_env.py L1557–1690](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1557-L1690)。

| ID | 编码及解释 |
|---|---|
| 0 | create_unit，兵种和目标兵营，Flat 表将源坐标也设为兵营 |
| 1 | move，单位所在格到合法落点 |
| 2 | attack，单位所在格到目标格 |
| 3 | seize，按源格单位占领脚下建筑 |
| 4 | heal / cure，目标已麻痹时优先尝试解除，否则治疗。核心两项会合并 |
| 5 | end_turn，标准向量 (5,0,0,0,0,0) |
| 6 | paralyze |
| 7 | haste |
| 8 | defence_buff |
| 9 | attack_buff |

投降、撤销和单单位 Wait 没有独立 Gym 动作编号。另有 hierarchical 模式定义 goal 与 primitive。action_masks() 在六维模式给六个布尔并集，分别合法的字段组合后可能非法。structured_action_masks() 提供按类别、源格和目标等条件的掩码。flat_discrete 默认 Discrete(512)，每步重建去重解码表，索引随状态变化，action_masks() 返回含一个精确布尔向量的元组。默认版本 4，超容量依次削减移动、生产、攻击及支援、占领，保留交棒。观察 info 中的 n_legal_actions、n_legal_actions_pre_truncation 和 flat_actions_truncated。[gym_env.py L255–311](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L255-L311)、[gym_env.py L618–698](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L618-L698)、[gym_env.py L1369–1424](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1369-L1424)、[gym_env.py L1527–1555](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1527-L1555)、[gym_env.py L2292–2294](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L2292-L2294)。

实际数量随局面变化。官方 starter.csv 6×6 开局实测有两座空兵营，每格能买 W/C/A，合计 6 个购买加交棒，共 7。六维空间名义组合 10×8×6⁴=103680，包含大量无效或等效组合。7×5 的项目小图开局只有 3 个购买加交棒。不能把张量大小当合法选择数。

### 终止、消极博弈及非法动作

- 核心默认不限制整轮，没有自动重复判和。合法行动通常会耗尽，技能受 CD、资金、单位数限制，但玩家仍可反复空过，手动移动再撤销也能重复。没有证明任意控制器一定返回。
- Gym 的一个 step 是一次代理决策，交棒可能在同一步里运行整个对手回合。默认 max_steps=200，max_turns=None，max_actions_per_turn=None。最后一项启用时预算耗尽会把掩码收窄为交棒，不能把掩码当所有调用方的强制超时。非法尝试也花步数。脚本机器人自身的循环上限独立于此。[gym_env.py L789–815](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L789-L815)、[gym_env.py L1412–1424](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1412-L1424)、[gym_env.py L1776–1816](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1776-L1816)、[gym_env.py L2090–2146](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L2090-L2146)。
- terminated = game_over。truncated = current_step >= max_steps。两者可同时为真，此时原因和终局奖励先取游戏结果。单独步截断为 max_steps_truncate，无默认胜负。实测 starter + noop，max_steps=1 时交棒得 (0,False,True)。再设 max_turns=1 得 (−200,True,True)。Flat 无效索引 511 在开局得 (−10,False,True)，不替换成随机合法动作。[gym_env.py L2148–2226](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L2148-L2226)。

## 7　观察与奖励

**原始状态**　GameState.to_numpy 的 grid 为 (H,W,3) float32，地形 ID、玩家号、耐久百分比。海洋与水域共用编码。units 为 (H,W,8) float32，兵种 1–8（空 0）、所属、血量百分比、行动标记、麻痹、加速、防御与攻击增益计数。另有 gold 向量 float32、current_player 和 turn_number 整数。迷雾下必须传 for_player 才按视角过滤，原始 gold 仍有双方值。不要把这个字段或完整存档直接发给迷雾策略。[grid.py L47–75](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/grid.py#L47-L75)、[game_state.py L1978–2089](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1978-L2089)。

**训练观察**　StrategyGameEnv 默认以本方为基准，H、W 可按 pad_to_size 补齐。见 [observation.py L11–75](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/observation.py#L11-L75)、[observation.py L142–145](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/observation.py#L142-L145)、[observation.py L218–275](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/observation.py#L218-L275)、[gym_env.py L1069–1099](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1069-L1099)、[gym_env.py L1269–1309](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1269-L1309)。

| 字段 | 形状、类型 | 内容 |
|---|---|---|
| grid | H×W×11 float32 | p,w,m,f,r,b,h,t 独热 8 维，本方、对方、耐久比例 |
| units | H×W×16 float32 | 8 兵种独热、本方、对方、行动标记、HP 比例、麻痹/3、加速、防御/3、攻击/3 |
| global_features | (5,) float32 | 各自 tanh 归一化，本方金/1000、对方金/1000、轮/60、本方数/20、对方数/20 |
| visibility | H×W uint8 | 只在迷雾中出现，0/1/2。对手金币置 0，敌军仅计可见者 |
| action_descriptors | max_flat_actions × 6，int16 | 显式开启才出现，掩码默认单独获取 |

units 第 10 号通道从 0 计。默认六维模式标记本人单位是否已耗尽。Flat v4 区分都能做、仅移动、仅行动、都不能，分别为 0、1/3、2/3、1。对手及空格此通道为 0。观察未直接包含全部技能 CD、随机数状态或兵种购买历史，不能据此假设完整马尔可夫性。

**默认逐步奖励**　以 [env_schema.py L105–187](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/env_schema.py#L105-L187)、[gym_env.py L1691–1911](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1691-L1911)、[gym_env.py L1927–2040](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1927-L2040)、[gym_env.py L2174–2226](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L2174-L2226) 为准。配置可覆盖，训练 YAML 与默认值要分开记录。

~~~text
R = 动作收益 + 非法项 + γ Φ(s') − Φ(s) + 终局项
γ = 0.99
Φ = 0.05 × 每回合建筑收入差 + 0.3 × 单位数差 + 1 × 可占建筑持有数差
~~~

各差值为己方减对方。收入按当前建筑计算，不用金币余额。默认每步塑形，真实终局将下一势值视为 0，单纯截断仍保留下一势值。可选 per_turn_potential 延迟到回合边界，seize_progress_potential 默认为 0。

| 事件 | 默认权重 |
|---|---|
| 购买、移动、结束回合 | +0.5、0、0 |
| 敌方实际损血、击杀 | 每 HP +0.05、每名 +5，包括对手回合我方反击 |
| 每次有效占领、完成转属 | +5，成功再 +200，可按建筑类型覆盖 |
| 治疗、解除、麻痹、加速、防御强化、攻击强化 | 实际回复每 HP +0.5、+5、+8、+6、+5、+5 |
| 受伤、损失单位、对手占中立或己方建筑 | 各自默认 0 |
| 非法 | −10，仍可能有势差 |
| 胜、负、平、纯截断 | +1000、−1000、−200、0。胜因可覆盖，胜速奖励默认 0 |

持续占领、治疗和反击均可能改变回报，评估应独立记录胜负、空过、重复状态和步截断。

## 8　控制、保存与复现证据

- [bot_registry.py](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/game/bot_registry.py#L51-L84) 注册 noop、random、balanced_random、simple、medium、advanced、master、mixed 等。难度入口 beginner、medium、advanced、master 是包装类，bot 别名为 simple。它们是脚本策略，难度名不保证在每张图按顺序取胜。
- GameState 可在 CPU 无窗口运行，读取 current_player 分派双方。StrategyGameEnv 默认玩家 1 对 bot，可选 2 或 random。opponent=None 不自动派发对手，不能当作完整双代理 Gym API。opponent="self" 可注册 set_self_play_opponent_factory，每次 reset 绑定新状态。不绑定时没有自动克隆策略。[gym_env.py L1426–1462](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1426-L1462)、[gym_env.py L1776–1816](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L1776-L1816)、[gym_env.py L2300–2405](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L2300-L2405)。
- 搜索用 clone_for_search，保留战斗 RNG 位置，省略旧历史、缓存和监听器。续局用 to_dict/from_dict，回放用 save_replay_to_file，基于 game_info 和 actions 重放记录结果。项目此前实测回放 schema 3，另加 tempoforge 元数据。固定提交、地图文件或 map_seed、引擎 seed、各机器人的独立 RNG、座位、规则及动作表版本。reset(seed) 不能代替固定地图。[game_state.py L190–244](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L190-L244)、[game_state.py L1922–1940](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L1922-L1940)、[game_state.py L2096–2120](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py#L2096-L2120)、[gym_env.py L2300–2377](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/rl/gym_env.py#L2300-L2377)。

### 实测记录

Windows，Python 3.11.5，NumPy 1.26.4，pandas 2.2.3。只执行 CPU 对局和测试，未训练。项目根目录运行 python bootstrap.py 后执行 python -X utf8 -m unittest discover -s tests。本次 **11 项通过**，其中 6 个专门规则测试覆盖首轮经济及封顶、末单位死亡、加速腾格重复生产、移动攻击反击、八兵种占领与离格恢复、每玩家单位上限。

上游用 Gymnasium 1.1.1、pygame-ce 2.5.8、pytest 8.3.5，隔离放在 outputs/audit-libs。系统已有 Torch 2.9.1，低于完整安装声明的 2.11。本机直接收集测试曾遇 DLL 初始化失败，先导入 torch 后通过。以下在项目根目录的 PowerShell 复核已准备好的测试环境，禁用默认覆盖率参数，未改源码。

~~~powershell
$env:PYTHONPATH=(Resolve-Path outputs/audit-libs).Path
$env:SDL_VIDEODRIVER="dummy"
$env:SDL_AUDIODRIVER="dummy"
Push-Location .upstream
python -X utf8 -c "import torch,pytest;raise SystemExit(pytest.main())" -o addopts= -q -p no:cacheprovider tests/test_haste_core.py tests/test_teams_core.py tests/test_terrain_rules_core.py tests/test_turn_start_core.py tests/test_fog_knowledge_core.py tests/test_mechanics.py tests/test_game_state.py tests/test_unit.py tests/test_gym_env.py tests/test_gym_env_mdp.py tests/test_replay_determinism.py tests/test_fog_of_war.py
Pop-Location
~~~

上游 **510 项通过，4 条 pygame.scrap 弃用警告**。另用 starter.csv 和 seed 7 实测 Gym 两类动作、普通及迷雾观察、超限与无效索引。未运行上游全部测试、完整 GUI 流程、训练或集群。不同平台的确定性、所有外部赛事时限及统一地图上限仍未验证。
