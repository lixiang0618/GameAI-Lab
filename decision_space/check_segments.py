"""Stream-check the stored adjacency lists, then replay sampled engine paths."""
from array import array
import gzip
from random import Random
from .segments import HEADER, SEG, previous, usage, DISK, Rules, unpack
from .third import read_seat, restore, choices, start
from .resources import check


def verify():
    paths = sorted(SEG.glob("*.gz"))
    with gzip.open(paths[-1],"rb") as f:
        first,n,discovered,edges = HEADER.unpack(f.read(HEADER.size))
    total=first+n
    check(paths[-1])
    assert usage()<=DISK
    assert discovered<70_000_000
    parents = array("I",[0])*discovered
    slots = bytearray(discovered)
    roots = read_seat(1)[0]
    seen = boundary = len(roots)
    count = links = 0
    levels = []
    rng = Random(23)
    samples = set(rng.sample(range(total),min(500,total))) | {total-1,33074}
    chosen = {}
    for row in previous():
        assert row[-1]==-1 and count<seen
        if count in samples:
            chosen[count] = row
        for slot,t in enumerate(row[:-1]):
            assert 0<=t<=seen
            if t==seen:
                parents[t],slots[t]=count,slot
                seen+=1
        links+=len(row)
        count+=1
        if count==boundary:
            levels.append(count)
            boundary=seen
        if count%100000==0:
            check(paths[-1])
    assert (count,seen,links)==(total,discovered,edges)
    book = Rules()
    def replay(i):
        path=[]
        while i>=len(roots):
            path.append(slots[i])
            i=parents[i]
        g=start()
        for _ in range(4):
            g.end_turn()
        restore(g,[book.units[t] for t in roots[i][0]])
        for s in reversed(path):
            g=choices(g)[s].apply(g)
        return g
    for i,row in chosen.items():
        g=replay(i)
        actual=choices(g)
        assert len(actual)==len(row) and actual[-1].kind=="end_turn"
        key=0
        for u in g.units:
            key=(key<<16)|book.book.token(u)
        predicted=list(book.successors(key))
        assert len(predicted)==len(row)
        for e,k in zip(actual[:-1],predicted[:-1]):
            child=e.apply(g)
            assert [book.book.token(u) for u in child.units]==unpack(k)
        if len(row)>1:
            slot=rng.randrange(len(row)-1)
            dest=replay(row[slot])
            assert [vars(u) for u in actual[slot].apply(g).units]==[vars(u) for u in dest.units]
    print(count,seen,links,levels,boundary,len(chosen),usage())


if __name__=="__main__":
    verify()
