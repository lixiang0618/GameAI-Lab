# 从随机采样到分阶段决策

本次[交叉对战](crossplay/README.md)使用原版脚本，没有拟合模型。五种策略都读取同一套游戏规则。观察它们的差别时，先问每个策略会读取哪些信息，再看它怎样从合法动作中做取舍。

| 策略 | 主要决策依据 | 建议观察 |
|---|---|---|
| [RandomBot](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/game/bot.py#L43-L134) | 每次重新展开非交棒候选，按具体动作均匀抽样。无候选或最多尝试 20 次后交棒 | 地图大时一个单位可有很多种移动方式，动作类型本身并非等概率。详见[采样示例](01-random.md) |
| [Beginner / SimpleBot](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/game/bot.py#L249-L444) | 招募按优先级及价格排序，限制战士占比。随后逐单位依次检查占领、停留治疗、技能和附近目标 | 看第一笔招募与下一次选择怎样受当前兵种构成影响。详见[购买规则](02-simple.md) |
| [MediumBot](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/game/bot.py#L501-L566) | 在一个回合内分配占领目标，避免单位重复争抢。按[候选收益](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/game/bot.py#L985-L1044)比较行动，考虑预计损血、反击、单位成本与能否完成击杀 | 观察多个单位是否分工，以及局部得分高时是否仍会拖慢终局 |
| [AdvancedBot](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/game/bot.py#L1441-L1512) | 用中立建筑占比在扩张、巩固、夺取总部三个阶段之间切换，要求新阶段持续满足条件以避免反复改变策略。结合地图和兵种组成调整招募 | 中立塔楼逐渐减少后，观察招募和目标是否变化 |
| [MasterBot](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/game/bot.py#L2239-L2294) | 在 Advanced 上增加局部风险估算、协同行动顺序和加速后的额外行动检查。风险只参与部分位置选择，避免处处避险 | 关注加速产生的第二次行动是否真正用掉，以及夺取阶段对总部与同距离塔楼的取舍 |

[官方难度类](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/game/difficulty.py)中 Beginner 和 Medium 直接继承对应脚本。菜单版 Advanced 与 Master 增加了招募逻辑。本实验为保持 Demo 可复现，选择脚本类。不能把本表的表现直接归于菜单版或强化学习模型。
