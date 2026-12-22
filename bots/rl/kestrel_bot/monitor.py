"""Read-only local Kestrel monitor. No torch, model access or remote writes."""
import json
import subprocess
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "outputs/kestrel"
if __package__:
    from .scoreboard import ARMS, SUITES, matched
else:
    from scoreboard import ARMS, SUITES, matched

REMOTE="/workspace/home/TempoForge/outputs/kestrel"
LOCK=threading.Lock()
status="本地快照"
last_sync=last_try=0
running=None
verified=False
pilot=""


def read(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True)
            if line.endswith(b"\n")]


def cached(arm):
    sources=[ROOT/"ccnu"/arm/"live.jsonl",*(ROOT/"ccnu").glob(f"compare-*/{arm}/metrics.jsonl")]
    return max((read(p) for p in sources),key=len,default=[])


def validate(arm,rows):
    for i,r in enumerate(rows,5707):
        if r["update"]!=i or r["steps"]!=512*i or r["reward_mode"]!=arm:
            raise ValueError("Mixed or discontinuous arm")


def sync():
    global status,last_sync,running,verified,pilot
    try:
        streams={a:cached(a) for a in ARMS}
        cmd=[f"cd {REMOTE} || exit 1",
             "if ps -p $(cat compare.pid) -o args= | grep -q bots.rl.kestrel_bot.compare; "
             "then echo active; "
             "elif test -s test70601.pid && ps -p $(cat test70601.pid) -o args= | grep -q 'entropy67201_trial --first 70601'; then echo weighttest $(ls test70601/*.json | wc -l); "
             "elif test -s weight69601.pid && ps -p $(cat weight69601.pid) -o args= | grep -q 'stream_trial 4 --extended --tether --rotate --longer --seat-weight'; then echo raretest; "
             "elif test -s shift68701.pid && ps -p $(cat shift68701.pid) -o args= | grep -q 'kestrel_bot[.]stream_trial 4 --extended --tether --rotate --longer --rare-shift'; then echo latecheck; "
             "elif test -s late61001.pid && ps -p $(cat late61001.pid) -o args= | grep -q 'late61001[.]sh'; then "
             "echo late $(grep '^PHASE ' late61001.log | tail -1); "
             "elif test -s mixcheck61101.pid && ps -p $(cat mixcheck61101.pid) -o args= | grep -q 'mixcheck61101[.]sh'; then "
             "echo mixcheck $(grep -E '^(DUEL|NATIVE |REFLECT |HISTORY |EXTENDING)' mixcheck61101.log | tail -1); "
             "elif test -s mixed6492.pid && ps -p $(cat mixed6492.pid) -o args= | grep -q 'mixed6492[.]sh'; then "
             "echo mixed $(grep -E '^(START |DUEL|NATIVE |REFLECT |HISTORY |EXTENDING)' mixed6492.log | tail -1); "
             "elif test -s streamcheck60501.pid && ps -p $(cat streamcheck60501.pid) -o args= | grep -q 'streamcheck60501[.]sh'; then "
             "echo streamcheck $(grep -E '^(DUEL|NATIVE |REFLECT |HISTORY )' streamcheck60501.log | tail -1); "
             "elif test -s streams6492.pid && ps -p $(cat streams6492.pid) -o args= | grep -q 'streams6492[.]sh'; then "
             "echo streams $(grep -E '^(START |DUEL|NATIVE |REFLECT |HISTORY )' streams6492.log | tail -1); "
             "elif test -s rematch59901.pid && ps -p $(cat rematch59901.pid) -o args= | grep -q 'rematch59901[.]sh'; then "
             "echo rematch $(grep -E '^(DUEL |NATIVE |REFLECT |HISTORY )' rematch59901.log | tail -1); "
             "elif test -s pool6492.pid && ps -p $(cat pool6492.pid) -o args= | grep -q 'pool6492[.]sh'; then "
             "echo pool $(grep -E '^(WAITING|START |VERIFIED |DUEL |NATIVE |REFLECT )' pool6492.log | tail -1); "
             "elif test -s repeat59401.pid && ps -p $(cat repeat59401.pid) -o args= | grep -q 'repeat59401[.]sh'; then "
             "echo repeat $(grep -E '^(DUEL|NATIVE |REFLECT |HISTORY )' repeat59401.log | tail -1); "
             "elif test -s credit6492.pid && ps -p $(cat credit6492.pid) -o args= | grep -q 'credit6492[.]sh'; then "
             "echo credit $(grep -E '^(START |NATIVE |REFLECT |DUEL )' credit6492.log | tail -1); "
             "elif test -s recheck59001.pid && ps -p $(cat recheck59001.pid) -o args= | grep -q 'recheck59001[.]sh'; then "
             "echo recheck $(grep -E '^(NATIVE |REFLECT |HISTORY )' recheck59001.log | tail -1); "
             "elif test -s tempo6492.pid && ps -p $(cat tempo6492.pid) -o args= | grep -q 'tempo6492[.]sh'; then "
             "echo tempo $(grep -E '^(START |NATIVE |REFLECT |DUEL )' tempo6492.log | tail -1); "
             "elif test -s validate58501.pid && ps -p $(cat validate58501.pid) -o args= | grep -q 'validate58501[.]sh'; then "
             "echo validate $(grep -E '^(PROBE|NATIVE |REFLECT |HISTORY )' validate58501.log | tail -1); "
             "elif test -s threat6492.pid && ps -p $(cat threat6492.pid) -o args= | grep -q 'threat6492[.]sh'; then "
             "echo threat $(grep -E '^(START |NATIVE |REFLECT |DUEL )' threat6492.log | tail -1); "
             "elif test -s probe58301.pid && ps -p $(cat probe58301.pid) -o args= | grep -q 'probe58301[.]sh'; then "
             "echo probe $(grep -E '^(PROBE_START|HISTORY )' probe58301.log | tail -1); "
             "elif test -s confirm57901.pid && ps -p $(cat confirm57901.pid) -o args= | grep -q 'confirm57901[.]sh'; then "
             "echo confirm $(grep -E '^(NATIVE |REFLECT |DUEL )' confirm57901.log | tail -1); "
             "elif test -s aligned6412.pid && ps -p $(cat aligned6412.pid) -o args= | grep -q 'aligned6412[.]sh'; then "
             "echo aligned $(grep -E '^(START |NATIVE |REFLECT |DUEL )' aligned6412.log | tail -1); "
             "elif test -s orient57601.pid && ps -p $(cat orient57601.pid) -o args= | grep -q 'orient57601[.]sh'; then "
             "echo orient $(grep '^ORIENT ' orient57601.log | tail -1); "
             "elif test -s recheck57401.pid && ps -p $(cat recheck57401.pid) -o args= | grep -q 'recheck57401[.]sh'; then "
             "echo recheck $(grep -E '^(NATIVE |REFLECT |HISTORY )' recheck57401.log | tail -1); "
             "elif test -s defense6412.pid && ps -p $(cat defense6412.pid) -o args= | grep -q 'defense6412[.]sh'; then "
             "echo defense $(grep -E '^(START |TRACE )' defense6412.log | tail -1); "
             "elif test -s reflect57301.pid && ps -p $(cat reflect57301.pid) -o args= | grep -q 'reflect57301[.]sh'; then "
             "echo reflect $(grep '^REFLECT ' reflect57301.log | tail -1); "
             "elif test -s hq57101.pid && ps -p $(cat hq57101.pid) -o args= | grep -q 'hq57101[.]sh'; then "
             "echo hq $(grep -E '^(HQ |REMATCH )' hq57101.log | tail -1); "
             "elif test -s formal56101.pid && ps -p $(cat formal56101.pid) -o args= | grep -q 'formal56101[.]sh'; then "
             "echo formal $(grep -E '^(CHAMPION|BASELINE) ' formal56101.log | tail -1); "
             "elif test -s anchor6332.pid && ps -p $(cat anchor6332.pid) -o args= | grep -q 'anchor6332[.]sh'; then "
             "if grep -q '^VERIFIED anchor_v1 ' anchor6332.log; then echo anchor_eval; "
             "elif test -s anchor_v1/control_v1/metrics.jsonl; then "
             "echo anchor $(wc -l < anchor_v1/control_v1/metrics.jsonl); "
             "else echo anchor 0; fi; "
             "elif test -s pilot6454.pid && ps -p $(cat pilot6454.pid) -o args= | grep -q 'pilot6454[.]sh'; then "
             "if grep -q '^EVAL ' pilot6454.log; then echo testing; "
             "elif test -s adaptive_v1/control_v1/metrics.jsonl; then "
             "echo pilot $(wc -l < adaptive_v1/control_v1/metrics.jsonl); "
             "else echo queued; fi; else "
             "log=$(ls -t compare[0-9]*.log | head -1); "
             "if tail -4 \"$log\" | grep -q '^VERIFIED learned_v1 '; then echo verified; "
             "else echo idle; fi; fi"]
        for a in ARMS:
            cmd.extend([f"echo ARM-{a}",f"wc -l < {a}/metrics.jsonl",
                        f"sed -n '{len(streams[a])+1},$p' {a}/metrics.jsonl"])
        data=subprocess.check_output(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=15",
            "ccnu-l40s","; ".join(cmd)],timeout=35,stderr=subprocess.DEVNULL)
        sections=data.split(b"ARM-")
        for a,section in zip(ARMS,sections[1:],strict=True):
            name,count,raw=section.split(b"\n",2)
            n=int(count)-len(streams[a])
            if name.decode()!=a or n<0 or len(raw.splitlines())<n:
                raise ValueError("Remote log inconsistent")
            streams[a].extend(json.loads(x) for x in raw.splitlines()[:n])
            validate(a,streams[a])
        for arm,rows in streams.items():
            path=ROOT/"ccnu"/arm/"live.jsonl"
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp")
            tmp.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in rows))
            tmp.replace(path)
        last_sync=time.time()
        phase=sections[0].strip()
        pilot={b"testing":"自适应联赛 · 换手评测中",b"queued":"自适应联赛 · 排队中"}.get(phase,"")
        if phase.startswith(b"pilot "):
            pilot=f"自适应联赛 · 训练 {int(phase.split()[1])}/80"
        if phase.startswith(b"anchor "):
            pilot=f"强旧版微调 · 训练 {int(phase.split()[1])}/80"
        if phase==b"anchor_eval":
            pilot="强旧版微调 · 换手评测中"
        if phase.startswith(b"formal "):
            candidate="微调版" if b"anchor_v1" in phase else "原版"
            stage="冠军换手" if b"CHAMPION" in phase else "基线复验" if b"repeat" in phase else "基线初验"
            pilot=f"正式评测 · {candidate} · {stage}"
        if phase.startswith(b"hq "):
            pilot="跨图换手复测" if b"REMATCH" in phase else "总部防守诊断 · "+("微调版" if b"anchor_v1" in phase else "原版")
        running=phase==b"active" or phase.startswith((b"pilot ", b"anchor "))
        if phase.startswith(b"defense"):
            running=b"START" in phase
            stage="训练" if running else "换手评测" if b"TRACE" in phase else "启动中"
            variant="总部势函数" if b"hq_v1" in phase else "稀疏奖励" if b"control_v1" in phase else "双图对照"
            pilot=f"{variant} · {stage}"
        if phase.startswith(b"reflect"):
            pilot="镜像坐标复测 · "+("总部势差" if b"hq_v1" in phase else "稀疏奖励" if b"control_v1" in phase else "排队中")
        if phase.startswith(b"weighttest ") and phase.split()[-1].isdigit():
            pilot=f"K 轮转 · 冠军与强旧版开发评测 {int(phase.split()[-1])}/480 局"
        elif phase==b"raretest":
            pilot="PPO 训练 · 按先后手动作数调整策略损失"
        elif phase==b"latecheck":
            pilot="低频布局训练"
        if phase.startswith(b"late "):
            pilot="镜像残局 · "+("切换朝向" if b"--align" in phase else "原生对照")
        if phase.startswith(b"mixcheck"):
            pilot="多对手复验 · "+("镜像消耗战" if b"EXTENDING" in phase else "换手评测")
        if phase.startswith(b"mixed"):
            running=b"START" in phase
            pilot="四路多对手 · "+("训练" if running else "镜像长局" if b"EXTENDING" in phase else "换手评测")
        if phase.startswith(b"streamcheck"):
            pilot="并行复验 · "+("直接对战" if b"DUEL" in phase else "强旧版换手" if b"HISTORY" in phase else "跨图评测")
        if phase.startswith(b"streams"):
            running=b"START" in phase
            pilot="并行对照 · "+("四路采样" if b"START 4" in phase else "逐路采样" if running else "换手评测")
        if phase.startswith(b"rematch"):
            pilot="联赛复验 · "+("直接对战" if b"DUEL" in phase else "强旧版换手" if b"HISTORY" in phase else "跨图评测")
        if phase.startswith(b"pool"):
            running=b"START" in phase
            stage=("长局复验中，联赛排队" if b"WAITING" in phase else
                   "PFSP 训练" if running and b"pfsp" in phase else
                   "均匀自博弈训练" if running else "换手对战" if b"DUEL" in phase else
                   "训练已核验" if b"VERIFIED" in phase else "跨图评测")
            pilot="对手池 · "+stage
        if phase.startswith(b"repeat"):
            pilot="长局复验 · "+("直接对战" if b"DUEL" in phase else "强旧版换手" if b"HISTORY" in phase else "冻结评测")
        if phase.startswith(b"credit"):
            running=b"START" in phase
            pilot="长局信用分配 · "+("训练" if running else "直接对战" if b"DUEL" in phase else "冻结评测")
        if phase.startswith(b"recheck"):
            stage="历史版换手" if b"HISTORY" in phase else "坐标反射" if b"REFLECT" in phase else "原生输入"
            pilot=f"独立复验 · {stage} · "+("总部势差" if b"hq_v1" in phase else "稀疏奖励")
        if phase.startswith(b"orient"):
            pilot="镜像与旋转图复测 · "+("总部势差" if b"hq_v1" in phase else "稀疏奖励")
        if phase.startswith(b"aligned"):
            running=b"START" in phase
            pilot="统一朝向 · "+("训练中" if running else "直接对战" if b"DUEL" in phase else "冻结评测")
        if phase.startswith(b"confirm"):
            pilot="训练朝向复验 · "+("直接对战" if b"DUEL" in phase else "镜像对齐" if b"REFLECT" in phase else "原生输入")
        if phase.startswith(b"recheck"):
            pilot="收尾奖励复验 · "+("强旧版换手" if b"HISTORY" in phase else "镜像对齐" if b"REFLECT" in phase else "原生输入")
        if phase.startswith(b"tempo"):
            running=b"START" in phase
            pilot="收尾奖励 · "+("训练" if running else "直接对战" if b"DUEL" in phase else "冻结评测")
        if phase.startswith(b"validate"):
            pilot="防守复验 · "+("历史版换手" if b"HISTORY" in phase else "同局面" if b"PROBE" in phase else "完整开局")
        if phase.startswith(b"probe"):
            pilot="总部防守 · "+("历史版换手" if b"HISTORY" in phase else "同局面复测")
        if phase.startswith(b"threat"):
            running=b"START" in phase
            stage="训练" if running else "直接对战" if b"DUEL" in phase else "换手评测"
            pilot=("常规开局" if b"ordinary" in phase else "总部防守场景")+" · "+stage
        verified=sections[0].strip()==b"verified" and len({len(s) for s in streams.values()})==1
        status="SSH 已同步"
    except (OSError,ValueError,KeyError,subprocess.SubprocessError):
        status="同步失败 · 远端状态未知 · 显示本地缓存"
        pilot=""
        running=None
        verified=False
    finally:
        LOCK.release()


def events(rows):
    games = []
    for r in rows:
        for g in r.get("completed", []):
            if not g["finish"]:
                games.append([r["steps"], g["opponent"], g["result"]])
        if r.get("cut") and not r.get("retained") and r.get("age",0)>=r.get("continuation_limit",4096):
            # A long game carried across batches is always the last encounter.
            name = list(r["opponents"])[-1].removeprefix("continued:")
            games.append([r["steps"], name, "open"])
    return games


def benchmarks():
    expected = {(o,s,p) for o in ("SimpleBot","MediumBot","AdvancedBot","K")
                for s in (1001,1002) for p in (1,2)}
    results = {}
    for folder in ("slow","ccnu"):
        for path in (ROOT/folder).glob("dev-*-4096.json"):
            try:
                d = json.loads(path.read_bytes())
                games = d["games"]
                if (d.get("board","valley")!="valley" or d["limit"]!=4096
                        or d.get("count_power",0) or len(games)!=16 or
                        {(g["opponent"],g["seed"],g["seat"]) for g in games}!=expected):
                    continue
                results[d["steps"]] = dict(Counter(g["result"] for g in games))
            except (KeyError,ValueError,OSError):
                continue
    return sorted(results.items())


def evaluations():
    reports={}
    for mode,(bots,_,_) in SUITES.items():
        for limit in (4096,8192):
            series=[]
            for step,arms in matched(ROOT/"ccnu",mode,limit==8192).items():
                scores={a:{b:Counter(v for k,v in games.items() if b=="all" or k[0]==b)
                           for b in (*bots,"all")} for a,games in arms.items()}
                series.append(dict(step=step,scores=scores))
            reports[mode+str(limit)]=series
    duels={}
    for a in ARMS:
        for p in (ROOT/"ccnu").glob(f"compare-*/{a}/duel-*-3241984-*-valley-*-8192.json"):
            d=json.loads(p.read_text())
            if d.get("round_limit") or d["limit"]!=8192:
                continue
            keys={(g["seed"],g["seat"]) for g in d["games"]}
            expected={(s,t) for s in range(d["first"],d["first"]+d["pairs"]) for t in (1,2)}
            if keys!=expected or len(keys)!=len(d["games"]):
                continue
            key=(int(p.name.split("-")[1]),d["first"],d["pairs"])
            duels.setdefault(key,{})[a]=Counter(g["result"] for g in d["games"])
    return reports,[dict(step=k[0],first=k[1],pairs=k[2],scores=v)
                    for k,v in sorted(duels.items(),reverse=True) if len(v)==3]


def snapshot():
    global last_try
    if time.time()-last_try>=25 and LOCK.acquire(blocking=False):
        last_try=time.time()
        threading.Thread(target=sync,daemon=True).start()
    streams={a:cached(a) for a in ARMS}
    common=min(map(len,streams.values()))
    arms={}
    for a,s in streams.items():
        validate(a,s)
        games=[[r["steps"],g["group"] if g["opponent"]=="self" else g["opponent"],g["result"]]
               for r in s for g in r["completed"] if not g["finish"]]
        arms[a]=dict(latest=s[-1]["steps"] if s else 2921472,games=games,
                     signals=sum(r["reward_nonzero"] for r in s[:common]),
                     seconds=round(sum(r["seconds"] for r in s[-30:])/max(1,len(s[-30:])),2))
    reports,duels=evaluations()
    return dict(status=status,sync=last_sync,running=running,pilot=pilot,verified=verified,common=2921472+512*common,
                arms=arms,reports=reports,duels=duels,legacy=benchmarks())


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=="/":
            data=Path(__file__).with_name("monitor.html").read_bytes()
            mime="text/html"
        elif self.path=="/data":
            data=json.dumps(snapshot(),allow_nan=False).encode()
            mime="application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(data)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    port=parser.parse_args().port
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    print(f"http://127.0.0.1:{port}",flush=True)
    server.serve_forever()
