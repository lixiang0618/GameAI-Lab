"""Resume a saved breadth-first prefix with a rolling exact-match cache."""
from array import array
from collections import deque
import gzip
from .segments import (LOG, SEG, HEADER, Rules, previous, usage, read_seat,
                       DISK, RESERVE, check, rss, PROCESS)


class Window:
    """Drop processed keys. Eviction may duplicate a node, never an action loss."""
    def __init__(self, bits=22):
        self.bits = bits
        self.queue = deque()
        self.front = self.count = 0
        self.keys = array("Q",[0])*(1<<bits)
        self.ids = array("I",[0])*(1<<bits)

    def append(self,k):
        if self.count%8192==0:
            self.queue.append(array("Q"))
        self.queue[-1].append(k)
        self.count+=1

    def pop(self):
        pos = self.front%8192
        key = self.queue[0][pos]
        self.front+=1
        if pos==8191:
            self.queue.popleft()
        return key

    def put(self,k):
        if k==-1:
            return -1
        p=((k*11400714819323198485)&0xffffffffffffffff)>>(64-self.bits)
        if self.ids[p] and self.keys[p]==k:
            return self.ids[p]-1
        self.append(k)
        self.ids[p]=self.count
        self.keys[p]=k
        return self.count-1


def run():
    check(LOG)
    rules=Rules()
    q=Window()
    for row,_ in read_seat(1)[0]:
        key=0
        for t in row:
            key=(key<<16)|t
        q.append(key)
    boundary=q.count
    edges=depth=0
    for row in previous():
        key=q.pop()
        if q.front%131072==0:
            check(LOG)
        edges+=len(row)
        if max(row)>=q.count:
            for t,k in zip(row,rules.successors(key),strict=True):
                if t==q.count:
                    q.append(k)
                elif t>q.count:
                    raise ValueError(t)
        if q.front==boundary:
            depth+=1
            boundary=q.count
    print("resume",q.front,q.count,edges,boundary,rss(),flush=True)
    used=usage()
    blocks=0
    reason="complete"
    while q.front<q.count:
        check(LOG)
        if rss()>475_000_000:
            reason="memory"
            break
        first=q.front
        block=bytearray()
        while q.front<min(first+32768,boundary):
            targets=array("i",map(q.put,rules.successors(q.pop())))
            block.extend(len(targets).to_bytes(2,"little"))
            block.extend(targets)
            edges+=len(targets)
        payload=gzip.compress(HEADER.pack(first,q.front-first,q.count,edges)+block,1)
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
        used+=allocated
        blocks+=1
        if q.front==boundary:
            depth+=1
            boundary=q.count
            print("layer",depth,q.front,q.count,edges,rss(),used,flush=True)
        if blocks%32==0:
            print("progress",q.front,q.count,edges,rss(),used,flush=True)
    print(reason,usage(),PROCESS.memory_info().peak_wset,flush=True)


if __name__=="__main__":
    run()
