"""Read-only local Kestrel monitor. No torch, model access or remote writes."""
import json
import subprocess
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "outputs/kestrel"
CACHE = ROOT / "ccnu/monitor.jsonl"
REMOTE = "/workspace/home/TempoForge/outputs/kestrel/slow"
LOCK = threading.Lock()
status = "缓存"
last_sync = 0
last_try = 0


def read(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_bytes().splitlines():
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeError):
            continue
    return rows


def sync():
    global status, last_sync, last_try
    if time.time()-last_try < 14:
        return
    last_try = time.time()
    # Only download new lines. Ignore any partial final record until next poll.
    offset = len(read(CACHE))
    cmd = (f"cd {REMOTE} && wc -l < metrics.jsonl && "
           f"sed -n '{offset+1},$p' metrics.jsonl")
    try:
        raw = subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
             "ccnu-l40s", cmd], timeout=14, stderr=subprocess.DEVNULL)
        count, _, data = raw.partition(b"\n")
        n = int(count)
        if n < offset:
            status = "远端日志已缩短，保留缓存"
            return
        lines = data.splitlines()[:n-offset]
        if len(lines) != n-offset:
            raise ValueError
        for line in lines:
            if not isinstance(json.loads(line)["update"], int):
                raise ValueError
        if lines:
            CACHE.parent.mkdir(exist_ok=True, parents=True)
            with CACHE.open("ab") as out:
                out.write(b"\n".join(lines)+b"\n")
        last_sync = time.time()
        status = "SSH 已连接"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        status = "同步失败 · 显示缓存，请检查 VPN"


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


def snapshot():
    with LOCK:
        sync()
        remote = read(CACHE) or read(ROOT/"ccnu/metrics.jsonl")
        rows = read(ROOT/"slow/metrics.jsonl")+remote
        by_update = {r["update"]:r for r in rows}
        rows = [by_update[i] for i in sorted(by_update)]
        recent = rows[-50:]
        means = [round(sum(r[k] for r in recent)/max(len(recent),1),3)
                 for k in ("collect_s","optimize_s","seconds")]
        return dict(status=status,sync=last_sync,latest=rows[-1] if rows else {},
                    games=events(rows),bench=benchmarks(),means=means)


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
    server=ThreadingHTTPServer(("127.0.0.1",8765),Handler)
    print("http://127.0.0.1:8765",flush=True)
    server.serve_forever()
