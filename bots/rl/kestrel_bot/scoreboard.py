"""Build a paired, branch-safe Markdown evaluation table from local reports."""
import json
from collections import Counter
from pathlib import Path
from .compare_status import ARMS

SUITES={"dev":(("SimpleBot","MediumBot","AdvancedBot","K"),1001,2),
        "progress":(("AdvancedBot","MasterBot"),54001,4)}


def matched(root,mode):
    bots,first,n=SUITES[mode]
    expected={(b,s,p) for b in bots for s in range(first,first+n) for p in (1,2)}
    found={}
    for arm in ARMS:
        for path in root.glob(f"compare-*/{arm}/{mode}-*-4096.json"):
            d=json.loads(path.read_text())
            if (d["limit"]!=4096 or d["mode"]!=mode or d["board"]!="valley"
                or d.get("count_power") or d.get("round_limit") is not None):
                continue
            results={(g["opponent"],g["seed"],g["seat"]):g["result"] for g in d["games"]}
            if len(d["games"])!=len(expected) or results.keys()!=expected:
                continue
            group=found.setdefault(d["steps"],{})
            if arm in group and group[arm]!=results:
                raise ValueError(f"Conflicting results for {arm} at {d['steps']}")
            group[arm]=results
    return {s:v for s,v in sorted(found.items(),reverse=True) if len(v)==len(ARMS)}


def render(root):
    lines=["# KestrelBot 三组冻结评测","",
           "同一步数、同地图 valley、同种子换手。每格为胜 / 平 / 负 / 未完。己方最多 4096 次决策。只展示三组均完成的报告，训练胜率不参与排名。",""]
    for mode,(bots,first,n) in SUITES.items():
        lines.extend([f"## {mode} · 种子 {first}–{first+n-1}","",
                      "| 步数 | 奖励 | "+" | ".join(bots)+" | 合计 |",
                      "|---:|---|"+"---:|"*(len(bots)+1)])
        for step,arms in matched(root,mode).items():
            for arm,label in zip(ARMS,("终局与超时","人工势函数","学习势函数")):
                cells=[]
                for bot in (*bots,None):
                    counts=Counter(v for k,v in arms[arm].items() if bot is None or k[0]==bot)
                    cells.append(" / ".join(str(counts[k]) for k in ("win","draw","loss","open")))
                lines.append(f"| {step} | {label} | "+" | ".join(cells)+" |")
        lines.append("")
    return "\n".join(lines)


if __name__=="__main__":
    Path(__file__).with_name("scoreboard.md").write_text(
        render(Path("outputs/kestrel/ccnu")),encoding="utf-8")
