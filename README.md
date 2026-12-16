# TempoForge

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

1. [环境核查](docs/environment.md) 了解规则与上游接口。
2. [系统边界](docs/architecture.md) 对照 arena.py 阅读一次对局。
3. [评估定义与实测](docs/evaluation.md) 解释胜率和超时。
4. [学习路线](docs/roadmap.md) 选择下一个实验。

## 远程

在 GitHub 新建空白私有仓库后运行以下命令，将 OWNER 替换成账号名。

    git remote add origin https://github.com/OWNER/TempoForge.git
    git push -u origin main

本项目使用 kuds 的 [Reinforce Tactics](https://github.com/kuds/reinforce-tactics)，上游源码由 bootstrap 单独获取，适用 [Apache 2.0](docs/LICENSE-Reinforce-Tactics)。

## 本地对战 Demo

在带 Tkinter 的桌面 Python 中运行 python -X utf8 demo.py。双方可选人类或五种原版机器人，选好后点击「新对局」。默认 SimpleBot 对 RandomBot，种子 7。换边保持同一种子的策略随机流。上游 AI 一次计算一整个玩家回合，界面逐动作显示，暂停和单步控制播放。

点击带绿点的兵营选择招募，下一轮点击己方单位再点击金框目标，点自身可执行可用的占领动作。点击「结束回合」换手。双方均为人类时共用鼠标。调速只影响 AI。演示使用本地绘制的简化棋盘，不需要 Pygame。对局在内存中播放，生成基准 JSON 仍使用 arena.py。

默认最大化并使用 9×7 双兵营地图，中央有中立塔楼。F11 切换全屏，Esc 退出全屏。复现 arena.py 对局时选择 7×5 后点新对局。两图均为本项目自定义布局。
