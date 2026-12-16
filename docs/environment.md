# 环境核查

基准为 [kuds/reinforce-tactics 0.3.3](https://github.com/kuds/reinforce-tactics/tree/77e0a549bfaabc0b6c5803cbbadb8c935c454c71)。以下路径相对于该提交。Windows Python 3.11.5 运行核心路径，初次调查其余部分为静态核查。后续实测见[规则核对与测试记录](game_rules.md)。

## 安装边界

README 给出 3.11–3.13，pyproject.toml 下限 3.11。标准安装直接依赖 Gymnasium、stable-baselines3、sb3-contrib、NumPy、Torch >=2.11、TensorBoard、pandas、PyYAML、tqdm 和 rich。gui 组含 pygame-ce、OpenCV、Matplotlib、Pillow 和视频工具，另有 llm、cloud、dev 等可选组。

本实验从固定源码导入 core/game_state.py 与 game/bot.py，仅显式要求 NumPy 和 pandas。本机版本 1.26.4 和 2.2.3。无窗口、无 GPU 调用，无需导入 pygame 或 torch。Windows GBK 可能在 FileIO 打印保存提示时失败，推荐 -X utf8。Colab Linux、干净环境依赖解析及其他版本组合均为 **Unverified**。

## 一局如何推进

- rules.py 定义地形、单位、经济与状态效果。实验使用自定义 5 行 7 列二维字符串数组，坐标取 [y,x]。p 草地，f 森林，h_1 为一方总部，b_2 为二方兵营。布局旋转对称，双方初始各 250 金币，无单位。
- 玩家可在符合条件的己方建筑购买单位，移动、攻击、占领或使用技能。实测首个 W 花费 200，新单位立即不可移动或攻击。结束己方行动交给对方，轮转回首方时 turn_number 增加。双方可通过建筑收入继续购买。
- 1v1 中最后一名单位死亡、总部被占或认输可结束比赛。开局零单位不会直接判负。多人模式有队伍与淘汰逻辑。GameState 默认不限轮数，本实验设 40，达到时 winner 为空，原因 max_turns_draw。
- to_numpy() 实测 grid 为 5×7×3，units 为 5×7×8，gold 长度 2，另有当前玩家与轮数标量。to_dict 保存单位列表、地块、随机状态和历史，from_dict 可恢复。引擎有战争迷雾和按玩家查询可见性接口，本实验未开启。完整存档不应用作迷雾策略输入。
- get_legal_actions() 按动作分组，end_turn 是布尔值。get_create_actions() 给出兵种及坐标。is_legal 检查，apply_action 返回含 accepted 的结果。核心还有 cure 等动作。
- game/bot.py 含 Noop、Random、BalancedRandom、Simple、Medium、Mixed、Advanced、Master 等 Bot。Simple 使用购买优先级和兵种占比限制，Random 每回合默认最多 20 次动作尝试。参考 tests/test_random_bot.py 的独立 RNG 用法。GameState 用 seed，Simple 与 Random 分别用 seed+1 和 seed+2，换座时跟随策略。

## 训练接口（初查）

rl/gym_env.py 的 StrategyGameEnv 支持 reset(seed=...)、step 和 action_masks()。MultiDiscrete 六维依次为动作类别、兵种、起点 x/y、终点 x/y。类别 0–9 依次为购买、移动、攻击、占领、治疗、结束回合、麻痹、加速、防御增益、攻击增益。另有 flat_discrete 合法动作表，容量有限，需记录截断和表版本。max_steps 默认 200，步截断与轮数上限分开处理。

rl/env_schema.py 的默认权重包括胜 +1000、负 -1000、平 -200、非法 -10，收入差 0.05、单位差 0.3、建筑控制 1、回合惩罚 0。还含终局速度项。当前实验没有计算训练奖励。后续已实测 Gym 两种编码与开局掩码。完整训练和训练速度 **Unverified**。

## 回放与许可

core/serialization.py 和 utils/file_io.py 保存 game_info 与 actions。本次生成 schema 3，含初始地图、版本、种子、终局原因、单位数与 HP 汇总。参照 tests/test_replay_determinism.py 检查了上游测试设计。实测 JSON 可读取，上游确定性回放测试已通过。项目扩展回放的完整逐动作重播、视频导出、跨平台复现 **Unverified**。

上游 LICENSE 为 Apache-2.0。分发上游代码须附许可、保留适用声明及随附 NOTICE（若有），修改文件应标明改动。根目录未见 NOTICE。未打包第三方引擎或美术资源，资源单独再分发权 **Unverified**。
