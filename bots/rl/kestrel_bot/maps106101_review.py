from ablation105801_review import ROOT,json,Counter,np,summarize
import sys


def review(first,boards):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    pairs = []
    start = 106101 if first==106201 else first
    for seed in range(start,start+64):
        for seat in (1,2):
            data = json.loads((root/f"{seed}-{seat}.json").read_text())
            assert set(data)==set(boards)
            pair = [data[b] for b in boards]
            for r in pair:
                assert (r["seed"],r["seat"])==(seed,seat)
                limit = max(r["moves"])
                assert limit<=8192 and (r["result"]!="open" or limit==8192)
                assert ("4096" in r["marks"])==(limit>4096)
            pairs.append(pair)
    for board,rows in zip(boards,zip(*pairs)):
        print(board,Counter((r["reason"],r["result"]) for r in rows))
        d = np.array([(r["result"]=="win")-(r["result"]=="loss") for r in rows]).reshape(64,2)
        draws = np.random.default_rng(346).multinomial(64,[1/64]*64,size=10000)
        print("net",d.sum(),np.quantile(draws@d.sum(1),[.025,.975]))
    summarize(pairs)


if __name__=="__main__":
    review(int(sys.argv[1]),sys.argv[2:])
