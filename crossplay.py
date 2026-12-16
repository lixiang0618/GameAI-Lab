"""Uncapped cross-play of the same scripted classes as demo.py."""
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

from arena import GameState, np
from bootstrap import REV, ROOT
import csv
import subprocess
from statistics import mean, median
from collections import Counter
from demo import VALLEY, BOTS

NAMES = ["Random", "Beginner", "Medium", "Advanced", "Master"]
CLASSES = dict(zip(NAMES, ["RandomBot", "SimpleBot", "MediumBot", "AdvancedBot", "MasterBot"]))
SEEDS = (7, 19, 31)
OUT = Path("outputs/crossplay")
JOBS = [(a,b,s) for s in SEEDS for x,y in combinations(NAMES,2) for a,b in ((x,y),(y,x))]


def play(job: tuple[str,str,int]) -> dict:
    red, blue, seed = job
    g = GameState(np.array(VALLEY, dtype=object), num_players=2, seed=seed, max_turns=None)
    bots = {i: BOTS[CLASSES[name]](g, i, rng=random.Random(seed + (2 if name == "Random" else 1)))
            for i,name in enumerate((red,blue),1)}
    base = OUT / f"{red}-{blue}-{seed}"
    while not g.game_over:
        p = g.current_player
        bots[p].take_turn()
        if not g.game_over and g.current_player == p:
            raise RuntimeError(f"No seat change in {job}")
        if p == 2 and g.turn_number % 250 == 0 and not g.game_over:
            base.with_suffix(".progress").write_text(str(g.turn_number))
    assert g.end_reason in ("elimination","hq_capture","resign") and g.winner in (1,2)
    row = dict(red=red, blue=blue, seed=seed, winner=(red,blue)[g.winner-1],
               reason=g.end_reason, rounds=g.turn_number, final_round=g.turn_number+1,
               actions=len(g.action_history),
               winner_actions=sum(a["player"]==g.winner for a in g.action_history))
    if not g.save_replay_to_file(str(base.with_suffix(".json"))):
        raise OSError(base)
    base.with_suffix(".result").write_text(json.dumps(row))
    base.with_suffix(".progress").unlink(missing_ok=True)
    return row


def validate() -> list[dict]:
    rows = []
    for red, blue, seed in JOBS:
        base = OUT / f"{red}-{blue}-{seed}"
        row = json.loads(base.with_suffix(".result").read_text())
        replay = json.loads(base.with_suffix(".json").read_text(encoding="utf8"))
        info, actions = replay["game_info"], replay["actions"]
        assert info["game_over"] and info["max_turns"] is None
        assert info["seed"] == seed and info["initial_map"] == VALLEY
        assert (row["red"],row["blue"],row["seed"]) == (red,blue,seed)
        assert info["winner"] in (1,2) and row["winner"] == (red,blue)[info["winner"]-1]
        assert info["end_reason"] == row["reason"] in ("hq_capture","elimination","resign")
        assert info["total_turns"] == row["rounds"] == actions[-1]["turn"]
        assert row["final_round"] == row["rounds"] + 1
        assert row["actions"] == len(actions)
        assert row["winner_actions"] == sum(a["player"] == info["winner"] for a in actions)
        rows.append(row)
    return rows


def report(rows: list[dict]) -> None:
    target = Path("docs/crossplay")
    target.mkdir(parents=True, exist_ok=True)
    def export(name, items):
        with (target / name).open("w", newline="", encoding="utf8") as file:
            writer = csv.DictWriter(file, fieldnames=items[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)

    export("games.csv", rows)
    pairs = {}
    for a in NAMES:
        for b in NAMES:
            if a == b:
                continue
            games = [r for r in rows if {r["red"],r["blue"]} == {a,b}]
            wins = [r for r in games if r["winner"] == a]
            loss = sum(r["winner"] == b for r in games)
            assert len(games) == len(SEEDS)*2 == len(wins)+loss
            def avg(key):
                return round(mean(r[key] for r in wins),1) if wins else None
            pairs[a,b] = dict(agent=a,opponent=b,wins=len(wins),draws=0,losses=loss,
                              first_wins=sum(r["red"]==a for r in wins),
                              second_wins=sum(r["blue"]==a for r in wins),
                              mean_final_round=avg("final_round"),
                              median_final_round=median(r["final_round"] for r in wins) if wins else None,
                              mean_total_actions=avg("actions"),mean_winner_actions=avg("winner_actions"))
    export("pairs.csv",list(pairs.values()))
    reasons = Counter(r["reason"] for r in rows)
    longest = max(rows,key=lambda r:r["final_round"])
    lines = ["# 五种脚本 AI 的无回合上限对战", "",
             f"2026-12-17 · 15×15 山谷 · {len(rows)} 局 · 占领总部 {reasons['hq_capture']} · 全灭 {reasons['elimination']} · 投降 {reasons['resign']} · 平局 0",
             "", "行是观察方，列是对手。每格 6 局，行方先后手各 3 局。对角线留空，— 表示行方没有胜局。所有时长矩阵只统计行方获胜的对局。",
             "", "轮数从 1 起，含结束时尚未完成的那轮。动作取 action_history 的记录条数，包括主动结束回合。一次攻击及其反击属于同一记录。双方面对同一地图，局数少，排名只适用于这批对局。",""]
    for key,title in [("score","胜 / 平 / 负"),("mean_final_round","平均获胜轮数"),
                      ("median_final_round","获胜轮数中位数"),("mean_total_actions","胜局双方平均总动作数"),
                      ("mean_winner_actions","胜局行方平均动作数")]:
        lines.extend(["## "+title, "", "| 行方 | "+" | ".join(NAMES)+" |","|---|"+"---:|"*5])
        for a in NAMES:
            cells = []
            for b in NAMES:
                if a==b:
                    cells.append("")
                    continue
                pair = pairs[a,b]
                if key=="score":
                    cells.append(f"{pair['wins']} / {pair['draws']} / {pair['losses']}")
                else:
                    cells.append("—" if pair[key] is None else f"{pair[key]:,.1f}")
            lines.append("| "+a+" | "+" | ".join(cells)+" |")
        lines.append("")
    lines.extend(["## 最长对局","",f"{longest['red']} 先手对 {longest['blue']}，种子 {longest['seed']}。第 {longest['final_round']:,} 轮结束，双方共 {longest['actions']:,} 条动作。胜者 {longest['winner']}，原因 {longest['reason']}。",
                  "", "## 复现协议","",
                  f"上游 {REV}。沿用 demo.py 中 VALLEY 及 RandomBot、SimpleBot（Beginner）、MediumBot、AdvancedBot、MasterBot。官方菜单的 AdvancedDifficultyBot 与 MasterDifficultyBot 另有补招规则，本次未使用。",
                  "", "GameState(max_turns=None)，不经 Gym，无墙钟判罚、循环判平或人为裁决。保留原版 RandomBot 每个玩家回合最多 20 次尝试的策略。游戏种子 7、19、31，独立 Random 实例沿用 Demo 设置，RandomBot 用 seed+2，其余各用 seed+1。换边时各自种子不变。默认经济、全兵种、无迷雾。",
                  "", "项目根目录执行 python bootstrap.py，再运行 python -X utf8 crossplay.py。运行依赖本地 Tkinter 模块，无需打开窗口。不同版本或其他配置可能出现永不结束的对局。逐局原始回放写入 outputs/crossplay，重复执行会覆盖同名文件。汇总前校验每局回放元数据及动作数。",
                  "", "[逐局 CSV](games.csv) 中 rounds 为完成整轮数，final_round 为结束轮次。[分组 CSV](pairs.csv) 含先后手胜局拆分。"])
    (target/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__ == "__main__":
    if subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()!=REV:
        raise RuntimeError("Unexpected upstream revision")
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(3) as pool:
        for future in as_completed([pool.submit(play,job) for job in JOBS]):
            print(future.result(), flush=True)
    report(validate())
