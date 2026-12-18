# KestrelBot · 第一版 PPO 训练规格

目标是从原子动作学习独立策略。PPO 先用当前策略采样，再限制一次更新时新旧动作概率比对目标的影响，避免少量轨迹推动策略剧变。Actor 给合法动作打分，Critic 学习累计回报。无需专家动作标签。权重仅保存在本机。

## 环境与训练

- 固定上游 77e0a549bfaabc0b6c5803cbbadb8c935c454c71，Valley 15×15，无雾、1v1。输入按己方视角，后手旋转 180°。42×15×15 float32 含 9 地形、建筑归属/耐久/恢复、8 兵种、20 单位属性和 2 坐标。6 个全局量为双方对数金币、双方收入、对数轮数、是否先手。单位顺序、随机数和对手内部状态未编码，观测不保证完全 Markov。
- 复用引擎合法动作，每项编码类型、兵种、起点、终点，空位置 225。11 种动作含招募、移动、攻击、占领、治疗、净化、麻痹、加速、攻防强化和交棒。排除菜单操作。闪避交给引擎。对变长候选逐个打分，批内补齐设为负无穷，采样一个合法动作。一次 step 包括该动作及必要的敌方回合，直到己方再行动或终局。
- 胜 +2、真平 −1、负 −2，其余 0。步数惩罚关闭。每 512 个己方决策组成一批，切断时用 Critic 引导下一状态价值，绝不记平。后续训练进程在内存保留一个常规对局到下一常规批，在累计至少 4096 个己方决策的批末重置（最多 4607 步，批大小 512）。残局练习不续局，终止进程也会释放未完局面。终局不引导。折扣 0.999，GAE λ 0.98，PPO clip 0.2，Adam 0.0003，3 轮更新，批内 32，熵系数 0.01，价值损失系数 0.5，梯度范数 0.5。
- 常规开局按局随机先后手。池中 Random、Simple、Medium、Advanced、固定骑士权重 1、2、2、1、2。完成第 20 次更新后加入冻结自身，权重 2，每 20 次更新替换一次快照。后续扩展成跨代对手池。每四批安排一次练习，若有常规局未完则延至下次开局，重复请求合并。练习尝试从固定骑士对 Medium 实战中致胜攻击或占领之前的局面开始，失败则普通开局。不传教师动作，练习局与完整开局分开统计。
- 两层 24 通道 CNN、全局上下文、源/目标格特征及动作嵌入。当前仅 CPU，单线程，PyTorch 2.9.1+cpu。GPU 迁移应先并行采样和批量推理，再比较采样与优化每秒步数。目前不能直接利用 CUDA。

## 操作与验收

从 TempoForge 根目录运行。先检查是否已有同名任务，不能并发写同一目录。使用 outputs/kestrel/latest.pt 原子保存网络、优化器、随机数和冻结模型，metrics.jsonl 为逐更新记录。训练前保护最佳模型，改架构时单独建立实验目录。单进程低优先级，采样每 64 步及更新边界检查 RSS 850 MB、可用内存 1200 MiB、磁盘 20 GiB，轮询并非硬限制。不要接触已有树文件。

- python -m bots.rl.kestrel_bot.train --updates 20 续训 20 批。先小批验证，再按吞吐放大。每次自动迭代中训练、分析、改进、评测总时长控制在下一次触发前，保持可恢复。
- python -m bots.rl.kestrel_bot.evaluate 在 1001–1002 固定开发种子换手测试，默认每局 512 个己方决策，随机采样策略。未决单列，胜率分母含未决。定期更换开发种子但保持对照一致。全部从真实开局，禁止用练习局替代。先检查胜率、未决、动作分布和终局原因，再决定是否保留更新。不要只看损失。
- 暂定明显进步标准为同一冻结检查点在 gate 与 repeat 两批分别对 Advanced、Master、固定骑士、固定狂战士各 20 场，先后手各半。每批至少 56/80 胜，每种对手至少 12/20 胜，未决至多 4 场。Master 与固定狂战士不得进入训练池。仅当开发集表现有希望时验收，使用 python -m bots.rl.kestrel_bot.evaluate --checkpoint best.pt --mode gate --limit 4096，复验改为 repeat。默认两批分别从 2001、3001 开始。失败后另留未用新种子，禁止针对验收种子调参。通过只代表此地图，不代表普适优势。
- 每次在 experiments.md 记录改进、证据和下一假设。更新代码后执行 python -m unittest discover -s tests，按 AGENTS.md 提交推送。已有脚本命令不自动提交权重。

- 阶段汇报专用 python -m bots.rl.kestrel_bot.evaluate --checkpoint best.pt --mode report --limit 4096，种子 41001–41002 换手，对五个内置对手及 K、B 共 28 局。独立于开发及验收，仅一次性评测。
- 当前实验在 outputs/kestrel/slow。续训用 python -m bots.rl.kestrel_bot.train --branch slow --updates 20 --gae-lambda 0.995，默认恢复该分支 Adam 学习率。评测用 --checkpoint slow/冻结文件名.pt，结果写在权重同目录。
- 20:55 实验续训追加 --long-duels，仅 K 和 Advanced 的训练续局阈值增至 8192，仍在批末检查。评测保持 4096。最佳冻结文件 slow/step1536512.pt，详见 [阶段报告](report-20261217.md)。
- 已验收权重 slow/step1815552.pt。后续新验收使用 --batch 1（两批种子起点各加 10，之后递增编号）。开发评测可选 --board mirror 或 --board open，输出带地图后缀。
- 镜像实验用 --branch mixed --long-duels --gae-lambda 0.995。先将起点复制到新建的 outputs/kestrel/mixed/latest.pt。常规开局按种子约一半水平镜像，练习仍用原图。board_steps 按决策计数，长局占比更高。评测权重路径须带 mixed/ 或 slow/ 前缀。
- --mode transfer --board rotate --limit 4096 使用 43001–43002 对 Master、固定狂战士换手，地图为 Valley 顺时针旋转 90 度。该组已用于对照，不能作新验收。
- --board forward 将先手生产点从 (2,1)、(1,2) 分别与 (5,2)、(3,5) 交换，后手中心对称，坐标从零开始。仅用于评测。

## CCNU 远程训练（取代上述本机训练方式）
仅在授权的 L40S 上训练。进入项目独立目录后使用 .venv/bin/python，先查 nvidia-smi、现有进程及本项目 train.pid，避免重复启动。远程 CPU 执行引擎与冻结采样，CUDA 执行 PPO 更新，每批同步策略。只在服务器运行下列续训参数，并按批次另设日志名，以 nohup、nice 和无缓冲输出后台执行。

    .venv/bin/python -u -m bots.rl.kestrel_bot.train --device cuda --branch slow --long-duels --updates 600 --gae-lambda 0.995

远端 Python 3.10 虚拟环境复用系统 torch 2.11.0+cu130，与原本地版本不同。项目虚拟环境使用 tomli、typing_extensions.Self 和 datetime.timezone.utc 补齐上游 Python 3.11 接口。CUDA 已初始化时每次资源检查限制进程 RSS 3 GB、PyTorch reserved 2 GiB，属于轮询保护。下载到本机 outputs/kestrel/ccnu 下，避免覆盖迁移前权重。不要在本机执行训练。

## 本机实时看板

在项目根目录运行 powershell -NoProfile -ExecutionPolicy Bypass -File .\monitor.ps1。服务只监听 http://127.0.0.1:8765/，网页打开时每 15 秒从远端 slow 日志增量同步，关闭网页不会停止训练。连接失败时保留本地缓存。固定评测读取 slow 和 ccnu 下的 dev-步数-4096.json，必须为同一地图、对手和种子。下载冻结权重后可用 python -m bots.rl.kestrel_bot.evaluate --checkpoint ccnu/文件名.pt --limit 4096 更新，需为新文件名保留历史。看板本身不启动评测或训练。远程日志须保持追加，若重建请先归档本地 ccnu/monitor.jsonl。
- --mode knight --limit 8192 单独重跑开发集 K 的两个种子和两种座次。只作长局诊断，不回填看板的 4096 步结果。

## 自博弈联赛（第 5707 批起）

仅远程运行。每次启动前将 slow/latest.pt 复制为该步数的 step数字.pt，确认无同名冲突。续训示例：

    .venv/bin/python -u -m bots.rl.kestrel_bot.train --device cuda --branch slow --long-duels --updates 220 --gae-lambda 0.995 --save-every 4 --champion step1815552.pt

每局重新抽样，40% 近期冻结策略（启动时及每 20 批刷新），30% 历史快照，20% 已验收冠军，10% Advanced 或固定骑士。历史池按文件均匀抽取，足够多时排除最近 20 个文件，冠军单独固定。联赛关闭脚本残局，保留稀疏奖励。对手不会在一局中途更换。每批日志记录 group、version 和 archive，跨批次的对局只计一次。抽样比例按开局计算。

slow/league/运行编号/step数字.pt 每次更新都保留可推理权重，约 95 KiB/份。每 4 批另更新含 Adam 和随机状态的 latest.pt，首尾也保存。不同运行目录隔离，禁止清理旧权重。批次结束按运行编号同步到本机 ccnu/league，保留相对路径。旧版已覆盖的参数无法恢复。磁盘不足时暂停启动，不删历史。

换手对照命令（两个路径相对 outputs/kestrel）：

    python -m bots.rl.kestrel_bot.duel ccnu/step2921472.pt slow/step1815552.pt --pairs 2 --first 51001

每边最多 4096 个动作，达到预算仍未结束计未决。先后手用相同引擎种子。正式晋级用新的 20 个种子换手 40 局，候选至少 24 胜且未决不超过 4，另须通过原有两批独立基线验收。对固定历史锚点和跨图做配对复测，若明显退化先保留旧冠军并扩大验证。只改变冠军引用，禁止替换旧文件。自博弈训练胜率不作晋级依据。
- 归档校验用 python bots/rl/kestrel_bot/audit.py 数据目录 运行编号 首批号 末批号，在远端和本地分别执行并比较 JSON 清单。默认每批 512 步，数据目录须包含 metrics.jsonl 和 league 子目录。
- python bots/rl/kestrel_bot/matrix.py outputs/kestrel/ccnu 输出历史对战 CSV。行对列按胜/平/负/未决排列，未对战留空。同一路径、座次和种子只计一次，需使用不可变快照路径。不同地图和预算单独生成。
- --mode progress --limit 8192 --round-limit 200 对 Advanced 和 Master 各测 8 场。以先达到的限制为准，stop 与 completed_rounds 记录未决原因和已完成轮数。原 4096 步结果可用 python -m bots.rl.kestrel_bot.extend ccnu/step3241984.pt ccnu/progress-3241984-4096.json 单独延长未决局。

## 12 月 18 日长局调整

下一次启动训练时 --long-duels 同时覆盖 self、K、AdvancedBot。累计至少 8192 个己方决策后在批末重置，512 步批最多 8703，未决不记平，训练无额外轮数硬截断。position 按己方、对方顺序记录兵数和总 HP 及完整轮次。不得把总兵数当作胜负标签。

duel 默认每方最多 8192 次行动，另加 --round-limit 200 可诊断完整轮预算。矩阵用 --limit 8192，若限定轮次也传相同 --round-limit。旧 4096 步的看板、矩阵和验收单独保留。即使新旧版本直接对战全胜，也须复测历史克制、地图迁移与长局终止率。

## 三组 PPO 奖励实验

2026-12-18 用户恢复训练。新主实验仅使用 control_v1、manual_v1、learned_v1。旧 slow 及 finish 只读。统一从 2921472 完整断点开始，gamma 1、GAE lambda 0.995、每组 512 步更新，初始学习率 0.00005。每个分支单独保存历史权重。进程按相同更新预算串行轮换，整局对手按 KESTREL_STRATIFIED 分层，训练轨迹会随策略分化，最终用固定种子换手对比。分段切换不保留在途棋盘，未完成的段尾单列。先导 5706→5710 只校验链路，不用于判断强弱。

远程项目根目录执行只读摘要：

~~~sh
.venv/bin/python bots/rl/kestrel_bot/compare_status.py
~~~

latest 是各组最新更新编号，matched 只统计三组都已完成的更新，W/D/L/open 依次为胜、平、负、预算未完。nonzero 是有奖励信号的步数，不是性能指标。旧 8765 看板仍为历史 slow 数据。

首轮 compare5706.log 完成至 5806 后，检查显存、进程及三份 audit5806.json。仅在无其他本项目训练时按吞吐调整后续目标，禁止再次 --init。示例从 5806 续至 5906，使用全新日志：

~~~sh
nohup nice -n 10 .venv/bin/python -u -m bots.rl.kestrel_bot.compare 5806 5906 > outputs/kestrel/compare5806.log 2>&1 < /dev/null &
echo $! > outputs/kestrel/compare.pid
~~~

每段远端执行 .venv/bin/python bots/rl/kestrel_bot/compare_status.py --package 5710 5806 一次。下载 outputs/kestrel/compare-5710-5806.tar 和对应日志到本机 outputs/kestrel/ccnu/compare-5710-5806，校验包摘要并按分支解包。对每个分支复核 audit 和 metrics，冻结评测在各自目录，禁止把相同步数合并。失败重启前检查段内部分进度，未对齐则先独立归档诊断。

### 实时看板（2026-12-18 起）

从项目根目录启动 `python bots/rl/kestrel_bot/monitor.py`，打开 http://127.0.0.1:8765/ 。三组实时训练进度和已完成的同种子固定评测分开显示。看板动态读取本地 outputs/kestrel/ccnu/compare-*/分支 的评测文件；三组评测放入该目录后无需重启。旧 slow 只作为历史对照。每次更换服务代码需重启本机看板并刷新页面。
