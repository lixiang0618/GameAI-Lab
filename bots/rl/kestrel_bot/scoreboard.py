"""Build a paired, branch-safe Markdown evaluation table from local reports."""
import json
from collections import Counter
from pathlib import Path
if __package__:
    from .compare_status import ARMS
else:
    from compare_status import ARMS

SUITES={"dev":(("SimpleBot","MediumBot","AdvancedBot","K"),1001,2),
        "progress":(("AdvancedBot","MasterBot"),54001,4)}


def matched(root,mode,extended=False):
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
            if extended and "open" in results.values():
                ext=path.with_name(f"extended-{path.stem}-8192.json")
                if not ext.exists():
                    continue
                extra=json.loads(ext.read_text())
                if (extra["steps"]!=d["steps"] or extra["limit"]!=8192 or
                    Path(extra["source"]).name!=path.name):
                    continue
                replay={(g["opponent"],g["seed"],g["seat"]):g["result"] for g in extra["games"]}
                if (len(replay)!=len(extra["games"]) or
                    replay.keys()!={k for k,v in results.items() if v=="open"}):
                    continue
                results.update(replay)
            group=found.setdefault(d["steps"],{})
            if arm in group and group[arm]!=results:
                raise ValueError(f"Conflicting results for {arm} at {d['steps']}")
            group[arm]=results
    return {s:v for s,v in sorted(found.items(),reverse=True) if len(v)==len(ARMS)}


def paired_history(root):
    groups={}
    for arm in ARMS:
        for path in root.glob(f"compare-*/{arm}/duel-*-valley-*-1-8192.json"):
            d=json.loads(path.read_text())
            games=d["games"]
            seed=d["first"]
            candidate=Path(d["candidate"])
            if (d["board"]!="valley" or d["limit"]!=8192 or d.get("round_limit") is not None
                or d["pairs"]!=1 or candidate.parent.name!=arm
                or [(g["seed"],g["seat"]) for g in games]!=[(seed,1),(seed,2)]):
                continue
            key=(int(candidate.stem[4:]),d["reference"],seed)
            group=groups.setdefault(key,{})
            if group.setdefault(arm,games)!=games:
                raise ValueError(f"Conflicting duels for {arm} at {key}")
    for key,group in sorted(groups.items(),reverse=True):
        if len(group)==len(ARMS):
            yield key,group


def render(root):
    lines=["# KestrelBot 三组冻结评测","",
           "同一步数、同地图 valley、同种子换手。每格为胜 / 平 / 负 / 未完。只展示三组均完成的报告。8192 列表仅替换 4096 预算下未完的对局，同一场不重复计数。",""]
    for mode,(bots,first,n) in SUITES.items():
        for limit in (4096,8192):
            reports=matched(root,mode,limit==8192)
            if not reports:
                continue
            lines.extend([f"## {mode} · 己方 {limit} 步 · 种子 {first}–{first+n-1}","",
                          "| 步数 | 奖励 | "+" | ".join(bots)+" | 合计 |",
                          "|---:|---|"+"---:|"*(len(bots)+1)])
            for step,arms in reports.items():
                for arm,label in zip(ARMS,("终局与超时","人工势函数","学习势函数")):
                    cells=[]
                    for bot in (*bots,None):
                        counts=Counter(v for k,v in arms[arm].items() if bot is None or k[0]==bot)
                        cells.append(" / ".join(str(counts[k]) for k in ("win","draw","loss","open")))
                    lines.append(f"| {step} | {label} | "+" | ".join(cells)+" |")
            lines.append("")
    history=list(paired_history(root))
    if history:
        lines.extend(["## 历史模型换手 · 任一方达到 8192 步即截断","",
                      "每格依次为结果、轮次、己方与对手 HP。不同种子或对手仅作独立诊断。","",
                      "| 步数 | 历史对手 | 种子 | 奖励 | 先手 | 后手 |",
                      "|---:|---|---:|---|---|---|"])
        for (step,ref,seed),group in history:
            for arm,label in zip(ARMS,("终局与超时","人工势函数","学习势函数")):
                cells=[]
                for g in group[arm]:
                    hp,enemy=g["position"]["hp"]
                    cells.append(f"{g['result']} · {g['round']} · {hp}/{enemy}")
                lines.append(f"| {step} | {ref} | {seed} | {label} | "+" | ".join(cells)+" |")
        lines.append("")
    return "\n".join(lines)


if __name__=="__main__":
    Path(__file__).with_name("scoreboard.md").write_text(
        render(Path("outputs/kestrel/ccnu")),encoding="utf-8")
