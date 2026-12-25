"""Development-only paired script and frozen historical evaluation."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered
from .evaluate import match

PAIR = "pair77501/batch2048/step3569664.pt"
SHA = "f0176536aa4e7b5d4fe1e5ff0299a25cc4784a53a43676c4f3db26bb9bfb8d27"


NO_K = (("long65401/batch2048/step3569664.pt","f09f85d438fff677371f44f2e64b43230f67fb5bffdbbabdfbbbb32917c820d4"),
        ("pair77801/batch2048/step3569664.pt","976290b2f8293c7c04424de6698273881d10577d318d78a14dd01e89d26fe4c4"))


def run(replication=False,no_k=False,credit=False,repeat_credit=False,independent=False,crossed=False):
    if crossed and (independent or repeat_credit or credit):
        raise ValueError("Crossed evaluation uses original weights only")
    credit = crossed or independent or credit or repeat_credit
    if credit and (replication or no_k):
        raise ValueError('Separate credit experiment')
    replication = replication or no_k or credit
    torch.set_num_threads(1)
    models = {}
    pins = NO_K if no_k else ((PATH,PIN),(PAIR,SHA))
    if credit:
        from .credit78301_review import audit
        pins = audit(OUT,independent=independent).items()
    for path,pin in pins:
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==pin
        models[path],steps = load(path)
        assert steps==3569664
    ref,steps = load(REF)
    assert steps==3241984
    first = 78701 if independent or crossed else 78501 if repeat_credit else 78401 if credit else 77701 if replication else 77601
    root = OUT/("test78801" if crossed else "test77901" if no_k else f"test{first}")
    root.mkdir(exist_ok=False)

    def job(name,seed,board,seat):
        games = {}
        for path,net in models.items():
            games[path] = (duel(net,ref,seed,seat,16384,board) if name=="old"
                           else match(net,name,seed,seat,16384,board))
        return f"{seed}-{name}-{board}-{seat}.json",dict(games=games,board=board,opponent=name,reference=REF)

    names = ("B","K","old") if replication else ("B","K","AdvancedBot","MasterBot","old")
    jobs = list(product(names,range(first,first+(16 if replication else 8)),
                        ("valley","forward","open"),(1,2)))
    for name,g in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,*(x["result"] for x in g["games"].values()))
    print("TEST_COMPLETE")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--replication",action="store_true")
    parser.add_argument("--no-k",action="store_true")
    parser.add_argument("--credit",action="store_true")
    parser.add_argument("--repeat-credit",action="store_true")
    parser.add_argument("--independent",action="store_true")
    parser.add_argument("--crossed",action="store_true")
    run(**vars(parser.parse_args()))
