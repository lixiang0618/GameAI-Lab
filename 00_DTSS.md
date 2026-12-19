# TempoForge DTSS · 逐动作状态转移与输出函数

一次调用 `next_state, output = step(state, command)`。以下定义标准双人无雾下的 **购买、移动、撤销移动、占领、投降、治疗、解除麻痹、施加麻痹、加速、等待、攻击增益、防御增益、结束回合、攻击**。仅主动进攻的盗贼面临有效反击时抽样。

| 输入 u | 允许条件（详见下方代码） | δ 写入的状态 | λ 返回的事件 |
|---|---|---|---|
| BUY(p,t,q) | 当前玩家、空置己方兵营、人数和金币合格 | 金币减价格，加入满血新兵，编号加一 | 新兵编号、花费、余额 |
| MOVE(i,q) | 有移动权，空终点在可达集合内 | 坐标、已移动位、移动权、冲锋距离、刷新位 | 起点、终点、冲锋距离 |
| SEIZE(i) | 有行动权，脚下是非己方建筑 | 建筑点数、归属、恢复位、终局、行动权限 | 伤害、结算后点数、是否转属、是否获胜 |
| CANCEL(i) | 本人已移动、仍有行动权、原点无其他单位 | 回原位，恢复移动权，清除已移动位和距离 | 撤销前后位置 |
| ATTACK_BUFF / DEFENCE_BUFF(i,j) | 术士、同方存活、距离 0–2、对应冷却及目标同类增益为零 | 对应持续 3、冷却 2、消耗行动 | 成功位 |
| HASTE(i,j) | 术士、本人其他存活单位、距离 1–2、无麻痹和加速 | 冷却 2，按目标权限选择立即或延迟刷新 | 成功位 |
| PARALYZE(i,j) | 法师冷却为零，敌方存活且未麻痹，距离 1 或 2 | 目标计时 3，施法者冷却 2，消耗行动 | 成功位 |
| HEAL(i,j) | 牧师治疗受伤友军 | 增加目标血量，消耗施法者行动 | 实际恢复量 |
| CURE(i,j) | 牧师解除友军麻痹 | 清计时、开放目标两项权限，消耗施法者行动 | 成功位 |
| ATTACK(i,j) | 行动可用、敌方存活且在射程内 | 攻击、反击、死亡和终局 | 两次伤害、存活和效果位 |
| END_TURN() | 未终局 | 建筑恢复、换方、计时、经济和治疗 | 收入、恢复血量、支出 |
| WAIT(i) | 本方可行动单位 | 清刷新保护，按旧加速位处理权限 | 是否仍能行动 |
| RESIGN(p) | 玩家在局且尚未终局 | 移除该方单位、标记淘汰、对手胜 | 投降方、胜方 |

## 从原始规则反查函数

**尚未完备。** 下表逐段列出原始规则，其中“缺”表示不能用本文件推算该分支。“已写”仅表示找到对应代码，测试范围另列。行号对应固定版本 [Game Mechanics](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/docs-site/docs/game-mechanics.md) 和 [README 174–180](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/README.md#L174-L180)。研究对象为标准双人无雾引擎。策略建议不作为强制约束。

| 原文行 | 必须检查的条件和结果 | 函数与缺口 |
|---|---|---|
| 11–102 | 八兵种价格、生命、步数、攻防、射程、特技 | stats、power、battle 和技能分支 |
| 103–115 | 总部、兵营、塔上限 50/40/30，收入 150/100/50 | cap、finish_turn 已写 |
| 117–125、133 | 脚下可占且非己方，扣当前血量，过零转属回满，敌总部胜，中立总部不胜 | legal、step.SEIZE 已写 |
| 126–127、265–270 | 最后一兵死亡触发淘汰，初始零兵不触发 | battle 按死亡触发，不能以单位数为零直接判负 |
| 129–132 | 离开后回合末空置回满；阵亡后每回合末恢复上限一半，站人停止 | 已写回合末处理，已写死亡触发，SEIZE 只清恢复位 |
| 135–138、145 | 初金 250，己方空兵营，扣费 | initial、legal、step.BUY 已写 |
| 140–144、284–287 | 先手首回合跳过；之后依序更新计时、权限、收入、付费治疗、换方衔接 | 已写 END_TURN，含轮次上限平局分支 |
| 149–158、299–302 | 敌方、射程、防御减伤封顶、存活反击、反击射程与兵种、麻痹禁止、0.8 取整 | battle 与 strike |
| 162–169 | 麻痹射程、重复施放、冷却、写入 3、受害方回合开始递减、解麻痹恢复行动 | PARALYZE、CURE 已写，battle 检查麻痹 |
| 21、52、171 | 牧师、在场存活友方、曼哈顿距离 1–3 | legal，共用守卫，测试距离 0、1、3、4 |
| 172–173 | 只治疗受伤者，实际增量至多 7 | step.HEAL，测试缺 0、1、7、8 点 |
| 167、21 | 仅解除麻痹，目标即刻恢复移动与行动 | step.CURE，测试满血麻痹与受伤未麻痹 |
| 177、302 | 施法消耗行动，旧加速位决定刷新 | consume，测试加速位 0 和 1 |
| 175–180 | 本人其他单位、距离 1–2、非麻痹、用过行动时立即刷新、冷却 2 | HASTE、WAIT 已写（控制器接口） |
| 181–190 | 攻防增益可自施，距离 0–2，持续 3，冷却 2，伤害倍率 1.5 或 0.5 | 施放已写，strike 已写 |
| 193–205、208–219 | 骑士位移至少 3；盗贼侧击、反击闪避 15% 或森林 30%；山地弓手射程 | MOVE、power、battle 已写 |
| 220–234、293–297 | 默认每格一步，四邻，水域禁行，穿友不穿敌，空终点，移动保留行动权 | destinations、step.MOVE 已写 |
| 289–291 | 移动后尚可行动且原位可回，伏击不可撤销 | legal、step.CANCEL 已写，无雾不产生伏击 |
| 271–283、README | 投降、淘汰、单位移除、建筑归属、跳过淘汰方 | 双人 RESIGN 已写，battle 已写战斗淘汰 |
| 224–262、271–283 | 可选地形代价、路径冲锋、迷雾视野与记忆、伏击、多人队伍、旧回放 | 当前参数域外，未实现 |

**引擎补充条件**。下列入口见 [game_state.py](https://github.com/kuds/reinforce-tactics/blob/77e0a549bfaabc0b6c5803cbbadb8c935c454c71/reinforcetactics/core/game_state.py)。

- _may_create 逐项拒绝终局、非当前玩家、已淘汰、未知兵种、未启用、己方已有 50 个单位、非法生产格、钱不够。恰好够钱允许。E 为淘汰集合，enabled 为启用兵种集合，默认空集和全部八种。
- _may_act 检查终局、在场、行动方、存活、麻痹、对应权限和动作专属条件。CANCEL 单独走 can_cancel_move，不能套用移动权判断。
- CANCEL 成功时 (位置,移动权,已移动,距离)′=(原点,1,0,0)。无雾下无需最近一步。日志不在观测域内。
- RESIGN 允许显式指定仍在局的另一方。E′=E∪{p}，删除 p 的所有单位，胜方为 3−p。README 概述称建筑中立化，但 _eliminate_player 仅在仍有多个阵营继续对战时执行中立化。实测 new_game(7) 中 2 方投降后 (6,3) 总部仍属 2。此处以双人终局实际状态为准。

## 攻击与反击

Game Mechanics 149–158、193–219、299–302，README 164–176，rules.py 63–128、153–162、188–189，mechanics.py 325–479，game_state.py 1051–1147。默认伤害不乘剩余血量比例。代码中的 power 返回曼哈顿距离对应的基础威力，零表示超出射程。

1. 主动攻击前检查双方在场、敌对、存活，攻击者未麻痹、有行动权，威力正。骑士位移至少 3 或盗贼目标四邻有另一友军时，基础威力乘 1.5 取整。
2. strike 按攻击增益乘 1.5 取整，再乘 (1 − min(0.9,防御×0.05)) 取整并保底 1。防御增益最后减半取整并保底 1。所有正数取整均向下。
3. 防守者存活、未麻痹、可够到攻击者才反击。对弓手只有 A/M/S 可反击。取防守者对应距离的威力乘 0.8 向下取整，再进 strike，反击不触发冲锋或侧击。
4. 仅此时若主动方是 R，恢复内部 rng，取一次随机数并保存新状态。小于 0.15（森林 0.30）则反击清零。观测不公开 rng。非法动作、击杀和无有效反击均不抽样。
5. 任一方死亡，脚下受损建筑开启恢复，移除单位。失去最后一兵者淘汰，另一方胜。活着的主动方消耗行动。事件依次为计算伤害、实际反击伤害、攻守双方存活、冲锋、侧击、闪避、主动攻击增益、防守增益。伤害值不按剩余生命截断。

示例：双方战士相邻，首击 7。守方剩 7 血时阵亡，不反击；若剩 8 血则反击 5。主动方若只剩 5 血且双方仅此一兵，守方多出的 1 血直接逆转胜负。

### 从标准开局复算的 12 步

arena.new_game(7)，上限 40 轮。模型从初始地图和所有权独立初始化。每步比较合法性、状态（含随机源）和输出。下列每个换方均为一步。

1. 双方各自在兵营买战士后换方，共 4 步。
2. 先手移到 (3,2) 后换方。后手移到 (4,2)，攻击先手后换方。第 9 步结束时双方血量为 8、10。
3. 先手攻击后换方，双方各剩 3 血。后手攻击，先手最后一兵阵亡，后手胜。

### 地形选择能改变多少胜率？

在固定脚本下比较两个可达局面。双方首轮跳过，再分别买盗贼和野蛮人，轮到己方时各移一次。野蛮人在 (3,2)，盗贼选草地 (2,2) 或森林 (3,1)。之后仅盗贼主动进攻，双方都不再移动或买兵，野蛮人只反击。依据 README 168、Game Mechanics 203–204、rules.py 161 和 183、mechanics.py 455–467。

- 每次进攻造成 8，野蛮人血量从 20 降到 12、4、0。仅头两击可能遭到 6 点反击。盗贼初始 12 血，须至少闪避一次才能打出第三击。
- 设每次闪避独立且概率为 p，则盗贼获胜概率为 1 − (1 − p)²。代入草地 15% 和森林 30%，分别为 27.75% 和 51%，相差 23.25 个百分点。此处对未知随机数按独立均匀抽样建模。特定种子的结果由 rng 唯一决定。
- evaluate_dtss.py 的 terrain_duel 从标准开局独立推进。种子 7 下草地两次都未闪避，森林第二次闪避，胜负翻转。种子 4 两边都赢。两次抽样均在第 11、14 步，第三击致死不再抽样。这四条轨迹验证机制，不能用来估计实际对战胜率。对手改变行动后公式不再保证适用。

### 反例：野蛮人移动后立即攻击

保持上面双方的站位和购买顺序，只有野蛮人是否主动进攻以及何时进攻发生变化。按 Game Mechanics 155–156、rules.py 154、mechanics.py 381、458–463，盗贼只能闪避反击。以下血量按（盗贼，野蛮人）排列，假设双方原地持续攻击且不增援。

| 野蛮人的策略 | 盗贼获胜条件 | 草地 | 森林 |
|---|---|---:|---:|
| 仅反击 | 两次至少闪避一次 | 27.75% | 51% |
| 让盗贼先打，此后主动攻击 | 首次反击必须闪避 | 15% | 30% |
| 移动到相邻格立即攻击 | 两个闪避分支均败 | 0% | 0% |

若让盗贼先打，未闪避时先到 (6,12)，野蛮人主动攻击 8 点即可结束。若闪避则到 (12,12)，野蛮人出击后为 (4,6)，盗贼下一击获胜。

若野蛮人先打，主动伤害 8，盗贼反击 6，得到 (4,14)。盗贼再打 8 后，若未闪避即阵亡，若闪避则是 (4,6)，下次野蛮人主动攻击仍能击杀。故在这个限定对局中，选森林无法抵消让出先攻的代价。不能据此推断盗贼改走、撤离或增援时仍必败。

evaluate_dtss.py 的 initiative 以种子 1、4、7，两个地形和两个先攻顺序组成 12 条自然轨迹。每条只有一次随机抽样。概率来自对结果分支的推导，非样本频率。

## END_TURN 的计算顺序

固定双人，README 176 的多人跳过淘汰方在此不触发。Game Mechanics 129–145、285，rules.py 134–136、151，game_state.py 1378–1606，mechanics.py 767–794、846–893。round 从 0 开始，limit 为整轮上限，默认无限，arena 测试采用其实际配置。

1. 当前方已移动且离开原点，若原点为空且是受损建筑，立即回满。随后所有标记恢复的建筑若有人则清标记，否则增加上限的一半，封顶清标记。
2. 新方 = 3 − 旧方。仅从 2 切回 1 时轮次加一。达到上限直接平局，事件 (0,0,0)，不发收入。
3. 仅新方相关计时器更新为 max(0,旧值−1)，再按麻痹是否归零同时设置移动权与行动权。移动原点归位，清移动和加速记录。
4. 先收 150×总部数 + 100×兵营数 + 50×塔数。己方建筑上的伤员按距首个敌总部的曼哈顿距离升序，同距按单位插入顺序。塔最多补 1，其他补 2。按缺口和预算取最大可付血量 h，费用 round(价格/满血×h)，采用 Python 舍入。事件只投影总收入、总恢复、总费用。
5. 例：后手初金 0，拥有总部和兵营，总部战士缺 2 血，兵营空置。换方先收 250，再付 27，余额 223。若据毛收入规划，价格 250 的弓手会被误判为买得起。

## 增益施放与可行序列

README 169，Game Mechanics 181–189，rules.py 186–190、202–203，mechanics.py 666–750，game_state.py 1282–1321。令 b 为攻击或防御，K 为对应技能冷却，D 为对应增益计时，均按单位和类型分别保存，初值 0。

- 公共行动守卫通过且术士有行动权，要求 K(i,b)=0，目标在场、同方、存活，曼哈顿距离 0–2，D(j,b)=0。允许自施、目标麻痹以及另一种增益已生效。
- 接受时 K′(i,b)=2，D′(j,b)=3，其他增益字段不变，施法者执行 consume。事件为 (True,)，拒绝沿用统一自环。此时不改血量。伤害倍率在 strike 中结算。
- 人工初态中术士 0 已加速，友军 1 麻痹，术士 2 同样在范围内。输入依次为 0 加攻击、2 重复加攻击、0 加防御，目标均为 1。接受位 101，最终目标两种计时均为 3。交换攻防顺序也成立。因此不能用单一冷却或单一增益标志过滤候选动作。

## WAIT 的控制器语义

README 184 和 Game Mechanics 177–178 将等待描述为消耗行动。rules.py 179–180 只定义加速施法参数。实际 game_state.py 1641–1664 对刚刷新者有特殊分支，普通分支见 unit.py 299–337。这里建模控制器调用 end_unit_turn(force_end=False)，不加入 Gym，也不等同于换玩家。模型和参考适配器都要求未终局、在场、本方、存活、无麻痹、仍有行动权。这是人为限定的调用域，底层方法自身不验证这些前置条件。

记 R 为旧 refreshed，H 为旧 haste。合法时输出 (1,(R 或 H,),新观测)，清 R。R=1 时其余字段原样保留。R=0 时移动权和行动权都写 H，清加速位、已移动位和距离，原点写当前位置。普通等待返回 False 表示行动结束，仍是已接受的输入。拒绝时输出 (0,(),旧观测)。

反例：加速战士占领未完成后立即调用 WAIT，再占领。三步均接受，第一次 WAIT 只消去刷新保护。若把 WAIT 一律理解为消耗一次行动，就会漏掉第二次占领。保护位不能从两项行动权限推断。测试包含四种人工标记组合，不断言均可从开局到达。

## 加速与生产约束

README 169，Game Mechanics 175–179，rules.py 179–180、201，mechanics.py is_hasteable_ally 和 648–661，game_state.py 1261–1278。公共守卫之外，术士有行动权且加速冷却为零；目标存活、同一玩家、无麻痹、无加速，曼哈顿距离为 1 或 2。接受事件为 (True,)，术士冷却写 2 并消耗自身行动。

令 J 表示目标移动权和行动权**同时为零**。目标新加速位为 1−J。J=1 时两项权限立即恢复，计距原点改为当前位置，距离、已移动位和刷新保护位归零。J=0 时保留原权限，等目标消耗行动才刷新。已移动但仍能攻击时，加速不会立即允许第二次移动。

反例轨迹（人工初态）：400 金、术士在 (1,2)、空兵营 (1,1)。买战士 → 加速新兵 → 移至 (2,1) → 同格再买战士。余额依次为 200、200、200、0。因此规划时不能以“每座兵营每回合最多生产一次”剪枝。此例只说明存在合法序列，不评价战略收益。

## 麻痹的时序

README 164、Game Mechanics 20 和 162–168 规定失去两个己方回合。rules.py 174–175、legal_actions.py 173–183、unit.py 339–341、mechanics.py 539–568、game_state.py 1200 的实现如下。

1. 公共守卫通过后，要求 i 是尚可行动的法师且冷却为零。j 必须在场、敌对、血量正、麻痹计时为零，曼哈顿距离在闭区间 [1,2]。冷却位不能由行动权推断，加速刷新行动权后仍可能在冷却中。
2. 接受时目标麻痹计时 P′=2+1，法师冷却 K′=2，法师执行 consume，事件为 (True,)。拒绝按通用自环。目标两项权限原始位此刻保持不变，legal 另查 P，不能直接以权限位代表可行动性。
3. 无解除时，受害方每次回合开始 P′=max(0,P−1)，依次为 2、1、0，行动资格依次为 0、0、1。法师自己的回合开始 K′=max(0,K−1)。此段由引擎轨迹核对，已接入 END_TURN。

## 牧师的两种输入

README 165、180，rules.py 177–178、199–200，legal_actions.py 187–192、214–218，mechanics.py 220–234、606–626，game_state.py 1211–1236。通过公共行动守卫后还要求施法者 i 为 C，目标 j 在场、同方、存活，且 $1\leq \|q_i-q_j\|_1\leq3$。令 $H$ 为目标血量，$M$ 为其上限，$P$ 为麻痹倒计时。

- HEAL 要求 $H<M$。事件为单元素元组 $(d,)$，其中 $d=\min(7,M-H)$，$H'=H+d$，麻痹和目标权限不变。
- CURE 要求 $P>0$。事件为 (True,)，目标 $(P',m',a')=(0,1,1)$，血量不变。
- 二者均按下文占领的加速公式消耗施法者行动。拒绝时模型事件为空，原始引擎分别返回 0 和 False。受伤且麻痹时两条指令都可用，不能合并成一个自动选择的输入。

## 逐分量方程

沿用 MH6501 第四讲课堂题 6、7、9 的顺序，先定状态空间，再从给定初态逐步求输出。以下公式与后面的程序使用相同变量。省略时间下标，撇号代表下一步，方括号代表条件成立取 1，否则取 0。以下各式仅在命令合法时执行，未列分量原值复制。

**购买**。用 $c_t$ 表示价格，$h_t$ 表示满血，$q$ 是目标格。对每位玩家 $j$，余额、下一个编号、新兵的血量和权限分别为

$$
g'_j=g_j-[j=p]c_t,\quad n'=n+1,\quad
(H'_n,m'_n,a'_n)=(h_t,0,0).
$$

新兵放在 $q$，归属 $p$。本步事件为 $(n,c_t,g_p-c_t)$，返回旧编号。

**移动**。令 $F$ 为所有可走且没有敌军的格子，$Q$ 为全部单位占用格，$r_t$ 为步数。以当前位置 $q_i$ 为起点，目标为 $d$，原点为 $o_i$。

$$
R_0=\{q_i\},\quad R_{k+1}=R_k\cup\{b\in F:\exists a\in R_k,\ \|a-b\|_1=1\}.
$$

目标须满足 $d\in R_{r_t}\setminus Q$。位置、移动权、行动权、已移动位和冲锋距离更新为

$$
(q'_i,m'_i,a'_i,f'_i,D'_i)=(d,0,a_i,1,\|d-o_i\|_1).
$$

刷新标记归零。本步事件为 $(q_i,d,D'_i)$。

**占领**。用 $O,C,M$ 表示建筑旧归属、点数、上限，$H$ 是占领者血量，$b$ 是旧加速位。定义转属位 $A$ 和胜利位 $W$。

$$
A=[H\ge C],\quad W=A[\mathrm{type}=h][O\ne\mathrm{None}].
$$

$$
C'=\begin{cases}C-H&H<C\\M&H\ge C\end{cases}
\qquad
O'=\begin{cases}O&H<C\\p&H\ge C\end{cases}
$$

$$
(m',a',b',\mathrm{refreshed}')=(b,b,0,b),\quad D'=(1-b)D,\quad f'=(1-b)f.
$$

恢复位清零。若 $b=1$ 则原点改为当前位置。若 $W=1$ 则胜者为 $p$，游戏结束。本步事件为 $(H,C',A,W)$。

**输出轨迹**。输入按顺序执行，令 $e_k$ 为上面对应事件，拒绝时为空。观测投影为 $\pi(x)=(p,g,B,V,z,E,enabled,round,limit)$。从 $x_0$ 开始，每步同时计算

$$
x_{k+1}=\delta(x_k,u_k),\qquad y_k=(L(x_k,u_k),e_k,\pi(x_{k+1})).
$$

三个输入产生四个状态和三个输出。第 4 节加速示例的接受位轨迹为 111，普通分支为 110。

## 1　输入函数和输出函数

玩家给出候选命令 u。合法性函数 L(x,u) 返回 0 或 1，合法输入集为所有返回 1 的命令。策略选择留给玩家。拒绝时 δ(x,u)=x，λ(x,u)=(0,空元组,obs(x))。接受时 λ(x,u)=(1,事件,obs(δ(x,u)))。决策前读 obs(x)，决策后读 λ 的第三项。事件是本模型统一的接口。

**状态 x** 为 (p,g,n,B,V,z,E,enabled,round,limit,rng)。p∈{1,2} 是行动方，g 是两方非负整数余额，n 是下一编号，B 按坐标索引建筑，V 按编号索引单位，z 为 None 或 (胜方,原因)。固定地图 T 按 (列,行) 索引。建筑为 [归属,剩余点数,恢复位]，归属 None 表示中立。单位字段按构造函数排列，origin 是本次移动的计距原点，move 和 act 是两个独立权限。状态只投影这十四个动作涉及的字段。其他游戏字段保持原值。

下列 Python 代码块按顺序拼接即可运行，无需引擎。

```python
from copy import deepcopy
from random import Random

# 价格、满血、移动步数
stats = dict(W=(200,15,3), M=(300,10,2), C=(200,10,3), B=(400,20,5),
             A=(250,15,3), K=(350,18,4), R=(350,12,4), S=(350,12,2))
cap = dict(h=50, b=40, t=30)

def initial(T, owners, seed=7):
    B = {q:[owners.get(q), cap[t], False] for q,t in T.items() if t in cap}
    return dict(p=1, g={1:250,2:250}, n=0, B=B, V={}, z=None, E=set(), enabled=set(stats),round=0,limit=None,rng=Random(seed).getstate())

def unit(p,t,q):
    return dict(p=p, t=t, pos=q, origin=q, hp=stats[t][1], paralysis=0, cooldown=0, haste_cd=0,
                attack_buff_turns=0, defence_buff_turns=0, attack_buff_cooldown=0, defence_buff_cooldown=0,
                move=False, act=False, moved=False, distance=0,
                haste=False, refreshed=False)

def obs(x):
    return deepcopy((x["p"], x["g"], x["B"], x["V"], x["z"], x["E"], x["enabled"], x["round"], x["limit"]))
```

## 2　移动的可达集合与合法输入

从起点集合 R₀={当前位置} 出发。每次将 R 中每格的四邻并入 R，排除越界、水域、海洋和敌军所在格。迭代次数等于兵种步数。最后一次性剔除所有有单位的格子，所以可穿过友军但不能停在友军格。道路每格仍耗一步。

```python
def destinations(T,x,v):
    R = {v["pos"]}
    enemy = {a["pos"] for a in x["V"].values() if a["p"] != v["p"]}
    for _ in range(stats[v["t"]][2]):
        R |= {q for a,b in R for q in ((a,b-1),(a,b+1),(a-1,b),(a+1,b))
              if q in T and T[q] not in ("w","o") and q not in enemy}
    return R - {a["pos"] for a in x["V"].values()}

def distance(a,b):
    return sum(abs(i-j) for i,j in zip(a["pos"],b["pos"]))

def power(T,a,b):
    d = distance(a,b)
    if a["t"]=="A":
        return 5 if 2<=d<=3+(T[a["pos"]]=="m") else 0
    table = dict(W=(10,),B=(10,),K=(8,),C=(2,),R=(9,),M=(8,12),S=(6,8))
    row = table[a["t"]]
    return row[d-1] if 1<=d<=len(row) else 0

def legal(T,x,u):
    if u[0]=="END_TURN":
        return len(u)==1 and x["z"] is None
    if u[0] not in ("BUY","MOVE","SEIZE","CANCEL","RESIGN","HEAL","CURE","PARALYZE","HASTE","WAIT","ATTACK_BUFF","DEFENCE_BUFF","ATTACK"):
        raise NotImplementedError(u[0])
    if x["z"] is not None:
        return False
    if u[0] == "RESIGN":
        return u[1] in (1,2) and u[1] not in x["E"]
    V = x["V"]
    if u[0] == "BUY":
        _,p,t,q = u
        return (p == x["p"] and p not in x["E"] and t in stats
                and t in x["enabled"] and T.get(q) == "b"
                and x["B"][q][0] == p and all(a["pos"] != q for a in V.values())
                and sum(a["p"] == p for a in V.values()) < 50
                and x["g"][p] >= stats[t][0])
    v = V.get(u[1])
    if u[0] == "CANCEL":
        return bool(v and v["p"] == x["p"] and v["moved"] and v["act"]
                    and all(j == u[1] or a["pos"] != v["origin"] for j,a in V.items()))
    if not v or v["p"] != x["p"] or v["hp"] <= 0 or v["paralysis"] > 0:
        return False
    if u[0]=="ATTACK":
        w = V.get(u[2])
        return bool(v["act"] and w and w["p"]!=v["p"] and w["hp"]>0 and power(T,v,w))
    if u[0] == "WAIT":
        return v["act"]
    if u[0] == "MOVE":
        return v["move"] and u[2] in destinations(T,x,v)
    if u[0] in ("ATTACK_BUFF","DEFENCE_BUFF"):
        b,w = u[0].lower(), V.get(u[2])
        return bool(v["act"] and v["t"]=="S" and v[b+"_cooldown"]==0 and w
                    and w["p"]==v["p"] and w["hp"]>0 and w[b+"_turns"]==0
                    and sum(abs(a-c) for a,c in zip(v["pos"],w["pos"]))<=2)
    if u[0] == "HASTE":
        w = V.get(u[2])
        return bool(v["act"] and v["t"]=="S" and v["haste_cd"]==0 and w
                    and w["p"]==v["p"] and w["hp"]>0 and not w["haste"] and w["paralysis"]==0
                    and 1<=sum(abs(a-b) for a,b in zip(v["pos"],w["pos"]))<=2)
    if u[0] == "PARALYZE":
        w = V.get(u[2])
        return bool(v["act"] and v["t"]=="M" and v["cooldown"]==0 and w
                    and w["p"]!=v["p"] and w["hp"]>0 and w["paralysis"]==0
                    and 1<=sum(abs(a-b) for a,b in zip(v["pos"],w["pos"]))<=2)
    if u[0] in ("HEAL","CURE"):
        w = V.get(u[2])
        if not (v["act"] and v["t"] == "C" and w and w["p"] == v["p"] and w["hp"] > 0):
            return False
        if not 1 <= sum(abs(a-b) for a,b in zip(v["pos"],w["pos"])) <= 3:
            return False
        return w["hp"] < stats[w["t"]][1] if u[0]=="HEAL" else w["paralysis"] > 0
    q = v["pos"]
    return v["act"] and q in x["B"] and x["B"][q][0] != v["p"]
```

## 3　状态转移 δ 与事件 λ 的联合求值

复制旧状态后只改列出的字段。移动用路径判断可达性，冲锋用原点到终点的曼哈顿距离。占领先保存旧归属，再判断胜负。设 C 为剩余点数，H 为单位血量，M 为建筑上限。若 H<C 则 C′=C−H，否则 C′=M。事件伤害始终为 H。旧加速位同时决定下一步的移动权、行动权和刷新位。

```python
def consume(v):
    b = v["haste"]
    v.update(move=b, act=b, refreshed=b, haste=False)
    if b:
        v.update(moved=False, origin=v["pos"], distance=0)

def finish_turn(s):
    B,V,p = s["B"],s["V"],s["p"]
    occupied = {v["pos"] for v in V.values()}
    for v in V.values():
        q = v["origin"]
        if v["p"]==p and v["moved"] and q not in occupied and q in B and B[q][1]<cap[T[q]]:
            B[q][1:] = [cap[T[q]],False]
    for q,row in B.items():
        if row[2]:
            M = cap[T[q]]
            if q not in occupied:
                row[1] = min(M,row[1]+M//2)
            row[2] = q not in occupied and row[1]<M
    s["p"] = p = 3-p
    if p==1:
        s["round"] += 1
        if s["limit"] is not None and s["round"]>=s["limit"]:
            s["z"] = (None,"max_turns_draw")
            return (0,0,0)
    own = [v for v in V.values() if v["p"]==p]
    for v in own:
        keys = ["paralysis","attack_buff_turns","defence_buff_turns"]
        if v["t"]=="M":
            keys.append("cooldown")
        if v["t"]=="S":
            keys.extend(["haste_cd","attack_buff_cooldown","defence_buff_cooldown"])
        for k in keys:
            v[k] = max(0,v[k]-1)
        ready = v["paralysis"]==0
        v.update(move=ready,act=ready,origin=v["pos"],moved=False,distance=0,haste=False,refreshed=False)
    income = sum(dict(h=150,b=100,t=50)[T[q]] for q,r in B.items() if r[0]==p)
    s["g"][p] += income
    enemy = min((q for q,r in B.items() if T[q]=="h" and r[0]==3-p),
                key=lambda q:q[::-1],default=None)
    if enemy:
        own.sort(key=lambda v:sum(abs(a-b) for a,b in zip(v["pos"],enemy)))
    healed = spent = 0
    for v in own:
        q = v["pos"]
        if q not in B or B[q][0]!=p:
            continue
        price,M,_ = stats[v["t"]]
        for h in range(min(M-v["hp"],1 if T[q]=="t" else 2),0,-1):
            cost = round(price/M*h)
            if cost<=s["g"][p]:
                s["g"][p] -= cost
                spent += cost
                v["hp"] += h
                healed += h
                break
    return (income,healed,spent)

def strike(a,b,base):
    defence = dict(W=6,M=4,C=4,B=2,A=1,K=5,R=3,S=3)[b["t"]]
    if a["attack_buff_turns"]:
        base = int(1.5*base)
    value = max(1,int(base*(1-min(.9,.05*defence))))
    return max(1,value//2) if b["defence_buff_turns"] else value

def battle(s,i,j):
    V = s["V"]
    a,b = V[i],V[j]
    charge = a["t"]=="K" and a["distance"]>=3
    flank = a["t"]=="R" and any(k!=i and w["p"]==a["p"] and distance(w,b)==1
                                for k,w in V.items())
    base = power(T,a,b)
    hit = strike(a,b,int(base*1.5) if charge or flank else base)
    b["hp"] -= hit
    counter,evade = 0,False
    back = power(T,b,a)
    if b["hp"]>0 and not b["paralysis"] and back and (a["t"]!="A" or b["t"] in ("A","M","S")):
        counter = strike(b,a,int(back*.8))
        if a["t"]=="R":
            rng = Random(0)
            rng.setstate(s["rng"])
            evade = rng.random() < (.30 if T[a["pos"]]=="f" else .15)
            s["rng"] = rng.getstate()
            if evade:
                counter = 0
        a["hp"] -= counter
    for k in (j,i):
        if V[k]["hp"]<=0:
            dead = V.pop(k)
            q,p = dead["pos"],dead["p"]
            if q in s["B"] and s["B"][q][1]<cap[T[q]]:
                s["B"][q][2] = True
            if not any(w["p"]==p for w in V.values()):
                s["E"].add(p)
                s["z"] = (3-p,"elimination")
    if i in V:
        consume(a)
    return (hit,counter,i in V,j in V,charge,flank,evade,
            bool(a["attack_buff_turns"]),bool(b["defence_buff_turns"]))

def step(x,u):
    if not legal(T,x,u):
        return x, (0, (), obs(x))
    s = deepcopy(x)
    if u[0]=="END_TURN":
        event = finish_turn(s)
    elif u[0] == "RESIGN":
        p = u[1]
        s["V"] = {i:v for i,v in s["V"].items() if v["p"] != p}
        s["E"].add(p)
        s["z"] = (3-p,"resign")
        event = (p,3-p)
    elif u[0] == "BUY":
        _,p,t,q = u
        i = x["n"]
        cost = stats[t][0]
        s["g"][p] -= cost
        s["V"][i] = unit(p,t,q)
        s["n"] = i+1
        event = (i,cost,s["g"][p])
    else:
        v = s["V"][u[1]]
        q = v["pos"]
        if u[0] == "CANCEL":
            v.update(pos=v["origin"], move=True, moved=False, distance=0)
            event = (q,v["pos"])
        elif u[0] == "MOVE":
            a,b = v["origin"]
            c,d = u[2]
            D = abs(c-a)+abs(d-b)
            v.update(pos=u[2], moved=True, move=False, distance=D, refreshed=False)
            event = (q,u[2],D)
        elif u[0]=="ATTACK":
            event = battle(s,u[1],u[2])
        elif u[0] == "WAIT":
            R,H = v["refreshed"],v["haste"]
            v["refreshed"] = False
            if not R:
                v.update(move=H,act=H,haste=False,moved=False,distance=0,origin=q)
            event = (R or H,)
        elif u[0] in ("ATTACK_BUFF","DEFENCE_BUFF"):
            b = u[0].lower()
            s["V"][u[2]][b+"_turns"] = 3
            v[b+"_cooldown"] = 2
            consume(v)
            event = (True,)
        elif u[0] == "HASTE":
            w = s["V"][u[2]]
            w["haste"] = True
            if not (w["move"] or w["act"]):
                consume(w)
                w["refreshed"] = False
            v["haste_cd"] = 2
            consume(v)
            event = (True,)
        elif u[0] == "PARALYZE":
            s["V"][u[2]]["paralysis"] = 3
            v["cooldown"] = 2
            consume(v)
            event = (True,)
        elif u[0] in ("HEAL","CURE"):
            w = s["V"][u[2]]
            if u[0]=="HEAL":
                d = min(7,stats[w["t"]][1]-w["hp"])
                w["hp"] += d
                event = (d,)
            else:
                w.update(paralysis=0,move=True,act=True)
                event = (True,)
            consume(v)
        else:
            O,C,_ = x["B"][q]
            H,P = v["hp"],v["p"]
            take = H >= C
            win = take and T[q] == "h" and O is not None
            newC = cap[T[q]] if take else C-H
            s["B"][q] = [P if take else O, newC, False]
            if win:
                s["z"] = (P,"hq_capture")
            consume(v)
            event = (H,newC,take,win)
    return s, (1,event,obs(s))
```

## 4　可手算的输入、状态和输出轨迹

以下固定一张三格局部测试地图。第二个实验直接构造有行动权的单位，独立于购买实验。新兵在购买当步没有移动权。

```python
T = {(0,0):"b", (1,0):"p", (2,0):"h"}
x = initial(T,{(0,0):1,(2,0):2})
s,y = step(x,("BUY",1,"W",(0,0)))
assert y[:2] == (1,(0,200,50))
assert step(s,("MOVE",0,(1,0)))[1][0] == 0

for haste in (False,True):
    s = deepcopy(x)
    s["V"][0] = unit(1,"W",(1,0))
    s["n"] = 1
    s["V"][0].update(hp=5, move=True, act=True, haste=haste)
    s["B"][(2,0)][1] = 10
    s,y = step(s,("MOVE",0,(2,0)))
    assert y[:2] == (1,((1,0),(2,0),1))
    s,y = step(s,("SEIZE",0))
    assert y[:2] == (1,(5,5,False,False))
    s,y = step(s,("SEIZE",0))
    assert y[:2] == ((1,(5,50,True,True)) if haste else (0,()))
```

| 输入后 | 普通分支（点数，移动权，行动权） | 加速分支（点数，移动权，行动权） |
|---|---|---|
| MOVE | 10, 0, 1 | 10, 0, 1 |
| SEIZE | 5, 0, 0 | 5, 1, 1 |
| SEIZE | 5, 0, 0，拒绝 | 50, 0, 0，玩家 1 胜 |

第一次占领的事件相同，完整观测中的行动权不同。第二次输入把这个差异变成胜负差异。若初始总部中立，则最后一步仍回满 50 点并转属，但 z 保持 None。

引擎依据见[规则与源码索引](docs/game_rules.md)，版本 77e0a549。对应 core/game_state.py 的 create_unit、move_unit、seize、_consume_action，core/unit.py 的 move_to 及 core/legal_actions.py 的 move_paths。上述例子验证局部转移，未证明人工初态从标准开局可达。

## 5　可重复的对照测试

在项目根目录、已按 README 配置上游的环境中，接续运行以下代码。购买比较接受位、余额和下一编号；撤销比较位置、权限和距离；投降比较终局、淘汰集合、单位和总部归属。其余分支仍需独立测试。

```python
from arena import new_game

def fixture():
    g = new_game(7)
    tiles = [a for row in g.grid.tiles for a in row]
    board = {(a.x,a.y):a.type for a in tiles}
    s = initial(board,{(a.x,a.y):a.player for a in tiles})
    return g,board,s

for case in ("exact","poor","out","disabled","occupied","wrong","enemy","hq","off","full","done","unknown"):
    g,T,s = fixture()
    p,t,q = 1,"W",(1,1)
    if case == "exact": g.player_gold[1] = s["g"][1] = 200
    if case == "poor": g.player_gold[1] = s["g"][1] = 199
    if case == "out":
        g.eliminated_players.add(1)
        s["E"].add(1)
    if case == "disabled":
        g.set_enabled_units(["M"])
        s["enabled"] = {"M"}
    if case == "occupied":
        a = g.place_unit("W",*q,1)
        s["V"][0],s["n"] = unit(1,t,q),1
    if case == "wrong": p,q = 2,(5,3)
    if case == "enemy": q = (5,3)
    if case == "hq": q = (6,3)
    if case == "off": q = (-1,1)
    if case == "full":
        import numpy as np
        from arena import GameState
        board = np.full((8,8),"p",dtype=object)
        board[0,0],board[1,1],board[7,7] = "h_1","b_1","h_2"
        g = GameState(board,num_players=2,seed=7)
        T = {(a.x,a.y):a.type for row in g.grid.tiles for a in row}
        s = initial(T,{(0,0):1,(1,1):1,(7,7):2})
        for j in range(50):
            pos = ((j+10)%8,(j+10)//8)
            g.place_unit("W",*pos,1)
            s["V"][j] = unit(1,t,pos)
        s["n"] = 50
    if case == "done":
        g.resign(2)
        s,_ = step(s,("RESIGN",2))
    if case == "unknown": t = "?"
    r,y = step(s,("BUY",p,t,q))
    a = g.create_unit(t,*q,player=p)
    assert y[0] == (a is not None) == (case=="exact"), case
    assert (r["g"],r["n"]) == (g.player_gold,g._next_unit_id)
    if not y[0]: assert r == s

for block in (False,True):
    g,T,s = fixture()
    a = g.place_unit("W",1,2,1)
    v = unit(1,"W",(1,2))
    v.update(move=True,act=True)
    s["V"][0],s["n"] = v,1
    assert g.move_unit(a,2,2)
    s,y = step(s,("MOVE",0,(2,2)))
    assert y[0]
    if block:
        g.place_unit("W",1,2,1)
        s["V"][1],s["n"] = unit(1,"W",(1,2)),2
    r,y = step(s,("CANCEL",0))
    assert y[0] == g.cancel_move(a) == (not block)
    v = r["V"][0]
    assert (v["pos"],v["move"],v["distance"]) == ((a.x,a.y),a.can_move,a.distance_moved)
for p in (1,2):
        h,T,b = fixture()
        h.place_unit("W",2,2,p)
        b["V"][0],b["n"] = unit(p,"W",(2,2)),1
        h.resign(p)
        r,y = step(b,("RESIGN",p))
        assert r["z"] == (h.winner,h.end_reason) and r["E"] == h.eliminated_players
        assert not h.units and not r["V"]
        assert all(h.grid.get_tile(*q).player == row[0] for q,row in r["B"].items())
```

### 牧师差分测试

```python
from itertools import product
for cmd,d,hp,par,fast in product(("HEAL","CURE"),(0,1,3,4),(7,8,14,15),(0,2),(False,True)):
    g,T,s = fixture()
    a = g.place_unit("C",1,2,1)
    b = g.place_unit("W",1+d,2,1) if d else a
    a.is_hasted = fast
    if d:
        b.health,b.paralyzed_turns = hp,par
        b.can_move = b.can_attack = not par
    def fields(v):
        return (v.health,v.paralyzed_turns,v.can_move,v.can_attack,v.is_hasted,v.haste_refreshed)
    keys = ("hp","paralysis","move","act","haste","refreshed")
    for v in g.units:
        row = unit(v.player,v.type,(v.x,v.y))
        row.update(zip(keys,fields(v)))
        s["V"][v.unit_id] = row
    s["n"] = len(g.units)
    r,y = step(s,(cmd,a.unit_id,b.unit_id))
    actual = getattr(g,cmd.lower())(a,b)
    assert y[:2] == (int(bool(actual)),(actual,) if actual else ())
    for v in g.units:
        assert tuple(r["V"][v.unit_id][k] for k in keys) == fields(v)
```

## 每轮验证入口

在项目根目录运行 python evaluate_dtss.py。读取本文前三个 Python 块作为模型，后续块作为回归测试，再运行 test_game_rules 和 test_dtfs。查看 outputs/dtss/latest.json 和同目录按 UTC 时间归档的报告。仅退出码 0 且本轮 PASS_SCOPED 表示已测范围通过。未生成新报告时以命令失败为准。

| 指标 | 分母或判据 |
|---|---|
| M1 | 引擎动作键加撤销、投降、等待，列出成功对照和缺项。另列购买条件探针。全局原子规则清单未闭合，覆盖率留空 |
| M2 | 比较相同投影和输入的重复样本，另删加速位构造反例。零冲突不能证明充分性 |
| M3 | 候选命令与引擎实际接受位的混淆矩阵及合并 Jaccard，未枚举全部输入 |
| M4、M5 | 每步从引擎投影重新出发，分别比较所有已定义字段、事件和观测 |
| M6 | 至少两步的轨迹独立推进，记录首个偏离的用例号与步号 |
| M7 | 金币、占领点数、治疗距离、缺血量、麻痹计时、施法距离、法师冷却、加速距离与冷却、等待标记组合、两种增益的距离、冷却与持续计时及轮次、恢复点数、缺血量、冲锋距离、致死阈值、弓手距离与盗贼种子及地形对照、进攻时序共二十五类登记值的执行率 |
| M8 | 逐步检查位置唯一且在图内、血量、金币、建筑点数、拒绝不改变状态 |

每次均将购买门槛故意从大于等于改成严格大于，必须检测出错误。与上次通过的样本总数、轨迹数、登记边界数和动作集合比较，缩减会失败。新动作须同时增加测试和参考适配器。主种子 7，闪避另测 1、3、4。已验证十七条标准开局到全灭的完整轨迹，未穷举所有对局。
