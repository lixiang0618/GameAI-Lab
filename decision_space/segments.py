"""Resume the red BFS using compact, exact keys and budgeted gzip segments."""
from array import array
from functools import lru_cache
import gzip
import json
from pathlib import Path
from struct import Struct
import sys
from .third import LOG, read_seat, restore, rss, PROCESS
from .tree import OUTPUT, start, choices
from .distinct import Tokens
from .resources import check
from reinforcetactics.core.unit import Unit

DISK = 200_000_000
RESERVE = 2_000_000
SEG = OUTPUT / "red3"
HEADER = Struct("<IIII")


def usage():
    return sum((f.stat().st_size+4095)//4096*4096
               for root in (OUTPUT, Path("docs/tree")) for f in root.rglob("*") if f.is_file())


class Pages:
    """Append without copying the whole queue on allocation."""
    def __init__(self):
        self.blocks = []
        self.count = 0

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        return self.blocks[i >> 13][i & 8191]

    def append(self, value):
        if self.count % 8192 == 0:
            self.blocks.append(array("Q"))
        self.blocks[-1].append(value)
        self.count += 1


class Queue:
    def __init__(self, bits=25):
        self.bits = bits
        self.slots = array("I", [0]) * (1 << bits)
        self.keys = Pages()

    def put(self, key):
        pos = ((key * 11400714819323198485) & 0xffffffffffffffff) >> (64-self.bits)
        while True:
            value = self.slots[pos]
            if not value:
                self.keys.append(key)
                self.slots[pos] = len(self.keys)
                return len(self.keys)-1
            if self.keys[value-1] == key:
                return value-1
            pos = (pos+1) & (len(self.slots)-1)


def unpack(key):
    row = []
    while key:
        row.append(key & 65535)
        key >>= 16
    return row[::-1]


class Rules:
    def __init__(self):
        self.g = start()
        for _ in range(4):
            self.g.end_turn()
        self.book = Tokens(1)
        self.units = self.book.units
        self.cost = {k:v["cost"] for k,v in self.g.unit_data.items()}
        self.shops = [(2,1),(1,2)]
        for raw in read_seat(1)[2][1:]:
            u = Unit.__new__(Unit)
            vars(u).update(raw)
            self.book.token(u)

    @lru_cache(None)
    def moves(self, t):
        restore(self.g, [self.units[t]])
        return [(e.dst, self.book.move(t,e.dst)) for e in choices(self.g) if e.kind=="move"]

    @lru_cache(None)
    def recruits(self, gold, pos):
        return [self.book.recruit(k,pos) for k in self.g.enabled_units if self.cost[k]<=gold]

    def successors(self, key):
        row = unpack(key)
        units = [self.units[t] for t in row]
        occupied = {(u.x,u.y) for u in units}
        assert all(u.x+u.y < 15 for u in units)
        gold = 950 - sum(self.cost[u.type] for u in units)
        if gold >= 200:
            assert len(row)<4
            for pos in self.shops:
                if pos not in occupied:
                    for t in self.recruits(gold,pos):
                        yield (key<<16)|t
        for i,t in enumerate(row):
            if units[i].can_move:
                shift = 16*(len(row)-1-i)
                base = key ^ (t<<shift)
                for dst, token in self.moves(t):
                    if dst not in occupied:
                        yield base | (token<<shift)
        if any(u.type=="S" and u.can_attack for u in units):
            restore(self.g, units)
            for e in choices(self.g):
                if e.kind in ("create_unit","move","end_turn"):
                    continue
                if e.kind not in ("haste","attack_buff","defence_buff"):
                    raise ValueError(e)
                after = self.book.step(tuple(row),(e.kind,e.src,e.dst,e.unit,None))
                code = 0
                for t in after:
                    code = (code<<16)|t
                yield code
        yield -1


def previous():
    index = 0
    with gzip.open(LOG,"rt") as f:
        for line in f:
            index += 1
            yield json.loads(line)
    for path in sorted(SEG.glob("*.gz")):
        with gzip.open(path,"rb") as f:
            first,n,_,_ = HEADER.unpack(f.read(HEADER.size))
            if int(path.stem)!=first or (index and first!=index):
                raise ValueError("non-contiguous graph segments")
            index=first+n
            for _ in range(n):
                count = int.from_bytes(f.read(2),"little")
                row = array("i")
                row.frombytes(f.read(4*count))
                assert len(row)==count
                yield row.tolist()
            assert not f.read()


def run():
    assert sys.byteorder=="little" and array("i").itemsize==4
    check(LOG)
    SEG.mkdir(exist_ok=True)
    rules = Rules()
    q = Queue()
    for i,(row,_) in enumerate(read_seat(1)[0]):
        code = 0
        for t in row:
            code = (code<<16)|t
        if q.put(code)!=i:
            raise ValueError(i)
    old = previous()
    boundary = len(q.keys)
    i = edges = depth = 0
    resumed = False
    reason = "complete"
    used=usage()
    blocks=0
    while i<len(q.keys):
        check(LOG)
        if rss()>475_000_000 or len(q.keys)>24_000_000:
            reason="memory"
            break
        block = bytearray()
        first = i
        while i<min(first+4096,boundary):
            targets = [q.put(k) if k>=0 else -1 for k in rules.successors(q.keys[i])]
            if not resumed:
                prior = next(old,None)
                if prior is None:
                    resumed=True
                    first=i
                    print("resuming",i,flush=True)
                elif prior != targets:
                    raise ValueError((i,prior[:12],targets[:12]))
            if resumed:
                block.extend(len(targets).to_bytes(2,"little"))
                block.extend(array("i",targets))
            edges+=len(targets)
            i+=1
        if block:
            payload = gzip.compress(HEADER.pack(first,i-first,len(q.keys),edges)+block,1)
            if blocks%16==0:
                used=usage()
            allocated=(len(payload)+4095)//4096*4096
            if used+allocated+RESERVE>DISK:
                reason="disk"
                break
            path=SEG/f"{first:09}.gz"
            temp=path.with_suffix(".partial")
            with temp.open("xb") as f:
                f.write(payload)
            temp.rename(path)
            blocks+=1
            used+=allocated
        if i==boundary:
            depth+=1
            boundary=len(q.keys)
            print("layer",depth,i,boundary,edges,rss(),usage(),flush=True)
        if resumed and i%100000<4096:
            print("progress",i,len(q.keys),edges,rss(),usage(),flush=True)
    print(reason,usage(),PROCESS.memory_info().peak_wset,flush=True)


if __name__=="__main__":
    run()
