"""Count joint histories without materialising the Cartesian product."""
import gzip
import json
from collections import Counter
from functools import lru_cache
from random import Random
from .tree import start, choices, OUTPUT
from .rounds import END
from .resources import check


def advance(a,b,seat,edge):
    handover = edge[0]==END
    target = edge[-1]
    return (target,b,seat^handover) if not seat else (a,target,seat^handover)


def counts(graph):
    nodes=graph["nodes"]

    # During red's second turn the only dependence on blue is its
    # pending suffix. Factor that suffix out to avoid product-size caches.
    @lru_cache(None)
    def local(i):
        if i%512==0:
            check(OUTPUT/"two-rounds.json.gz")
        paths,internal=Counter(),Counter({0:1})
        for e in nodes[i]:
            if e[0]==END:
                paths[1]+=1
            else:
                p,t=local(e[-1])
                for k,v in p.items():
                    paths[k+1]+=v
                for k,v in t.items():
                    internal[k+1]+=v
        return paths,internal

    def first(i,depth=0):
        for e in nodes[i]:
            if e[0]==END:
                yield depth+1,e[-1]
            else:
                yield from first(e[-1],depth+1)

    red,blue=graph["roots"]
    rp,bp=list(first(red)),list(first(blue))
    total,frontier=Counter(local(red)[1]),Counter()
    def add(dest, src, shift, factor=1):
        for k,v in src.items():
            dest[k+shift]+=v*factor
    for r,ri in rp:
        add(total,local(blue)[1],r)
        for b,bi in bp:
            add(total,local(ri)[1],r+b)
            for k,v in local(ri)[0].items():
                add(total,local(bi)[1],r+b+k,v)
                add(frontier,local(bi)[0],r+b+k,v)
    total.update(frontier)
    return dict(red_first=len(rp),blue_first=len(bp),histories=sum(frontier.values()),
                nodes=sum(total.values()),by_depth=dict(sorted(total.items())),
                frontier=dict(sorted(frontier.items())),templates=len(nodes),
                edges=sum(map(len,nodes)))


def replay(graph, samples=500):
    rng=Random(19)
    for _ in range(samples):
        g=start()
        a,b=graph["roots"]
        seat=0
        while (a,b)!=(-1,-1):
            assert seat+1==g.current_player
            options=graph["nodes"][(a,b)[seat]]
            actual=choices(g)
            encoded=[[e.kind,list(e.src) if e.src else None,list(e.dst) if e.dst else None,
                      e.unit] for e in actual]
            assert sorted(map(str,encoded))==sorted(str(e[:-1]) for e in options)
            e=rng.choice(options)
            g=actual[encoded.index(e[:-1])].apply(g)
            a,b,seat=advance(a,b,seat,e)
        assert g.turn_number==2 and not g.game_over


def load_graph():
    path = OUTPUT/"two-rounds.json.gz"
    check(path)
    nodes, pool = [], {}
    decoder = json.JSONDecoder()
    with gzip.open(path,"rt") as f:
        header, data = f.read(65536).split('"nodes":[',1)
        roots = json.loads(header.rstrip(",")+"}")["roots"]
        while True:
            data = data.lstrip(",")
            if data.startswith("]}"):
                break
            try:
                edges, end = decoder.raw_decode(data)
            except json.JSONDecodeError:
                block = f.read(65536)
                if not block or len(data)>1024**2:
                    raise
                data += block
                continue
            row = []
            for kind,src,dst,unit,target in edges:
                edge = kind,tuple(src or ()),tuple(dst or ()),unit,target
                row.append(pool.setdefault(edge,[kind,src,dst,unit,target]))
            nodes.append(row)
            data = data[end:]
            if len(nodes)%512==0:
                check(path)
    return dict(nodes=nodes,roots=roots)


if __name__=="__main__":
    graph=load_graph()
    print(json.dumps(counts(graph),indent=2),flush=True)
    replay(graph)
