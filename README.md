# GameAI-Lab

在同一套回合制策略规则下比较决策方法。Phase 0 只跑 CPU 对局，目标是看懂合法动作、复现实验并保留可检查的比赛证据。

## 运行

优先在 Colab CPU 上传 notebooks/00_environment_exploration.ipynb，运行第一格时选择 TempoForge.zip。源码包可在本仓库执行 git archive -o outputs/TempoForge.zip HEAD 生成（先创建 outputs 目录）。下载上游需能访问 GitHub。

本地建议 Python 3.11–3.13，Git 和隔离虚拟环境。在仓库根目录运行：

    python -m pip install -r requirements.txt
    python bootstrap.py
    python -m unittest discover -s tests
    python -X utf8 arena.py

查看 outputs/report.json 和同目录的逐局 JSON。重复运行会覆盖同名文件，归档时请复制整个输出目录。首次使用无需训练框架或显示窗口。

## 阅读顺序

先读 [游戏规则核对表与源码依据](docs/game_rules.md)，区分引擎、训练环境和演示设置。

1. [环境核查](docs/environment.md) 了解规则与上游接口。
2. [系统边界](docs/architecture.md) 对照 arena.py 阅读一次对局。
3. [评估定义与实测](docs/evaluation.md) 解释胜率和超时。
4. [学习路线](docs/roadmap.md) 选择下一个实验。

本项目使用 kuds 的 [Reinforce Tactics](https://github.com/kuds/reinforce-tactics)，上游源码由 bootstrap 单独获取，适用 [Apache 2.0](docs/LICENSE-Reinforce-Tactics)。

## 本地对战 Demo

在带 Tkinter 的桌面 Python 中运行 python -X utf8 demo.py。双方可选人类或五种原版机器人，选好后点击「新对局」。默认 SimpleBot 对 RandomBot，种子 7。换边保持同一种子的策略随机流。上游 AI 一次计算一整个玩家回合，界面逐动作显示，暂停和单步控制播放。

点击带绿点的兵营选择招募，下一轮点击己方单位再点击金框目标，点自身可执行可用的占领动作。点击「结束回合」换手。双方均为人类时共用鼠标。调速只影响 AI。演示使用本地绘制的简化棋盘，不需要 Pygame。对局在内存中播放，生成基准 JSON 仍使用 arena.py。

默认最大化并使用 15×15 山谷，整轮上限 120。选择 9×7 或 7×5 后点新对局可恢复 40 轮小图。三张地图均为本项目自定义布局。F11 切换全屏，Esc 退出全屏。

山谷按中心旋转对称，双方各两座兵营，三座中立塔楼。地图显示草地、森林、山地、道路、水域、海洋。沿用引擎默认设置，水域与海洋阻挡通行，其他格子移动消耗相同。未打开迷雾或自定义地形耗费。

## 分开学习基线

1. [RandomBot 的采样单位](docs/01-random.md)
2. [SimpleBot 的购买与行动顺序](docs/02-simple.md)

种子 7 的本地对照，左侧先手。数字为引擎完成的整轮数，括号内为动作条数。小图与大图的轮数上限不同，结果仅用于观察时长。

|原版对手|9×7|15×15|
|---|---|---|
|SimpleBot 对 RandomBot|40（694），上限|120（3382），上限|
|MediumBot 对 SimpleBot|17（226），全灭|81（1551），全灭|
|AdvancedBot 对 MasterBot|14（168），全灭|68（1247），全灭|

## 无回合上限基线对战

[五个基线的决策原理](docs/baselines.md) · [60 场交叉对战矩阵](docs/crossplay/README.md) · [逐局数据](docs/crossplay/games.csv)

在 15×15 山谷使用原版脚本，每对三个种子各换边一次。独立运行 python -X utf8 crossplay.py 可复现。此入口不设比赛时限，未改变交互 Demo 的默认轮数。回放只保留在本地 outputs/crossplay。

## 15×15 决策树

[AtlasBot](bots/search/atlas_bot/README.md) 是首个搜索类项目。执行 python -m bots.search.atlas_bot.explore 浏览开局、实战与任意替代分支。当前仅实现决策空间，未加入竞技矩阵。
查看[静态博弈树图集与首轮全部路径](docs/tree/README.md)。
