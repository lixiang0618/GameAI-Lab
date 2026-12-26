"""Paired frozen K actor credit on training layouts."""
from .coverage86601 import job as paired, s, ordered, json
from .credit83401 import summarize


def job(index,offset):
    return paired(index,offset,summarize)


def main(first=88201):
    s.torch.set_num_threads(1)
    root = s.train.OUT/f"test{first}"
    root.mkdir(exist_ok=False)
    jobs = [(i,first+100*j) for j in range(16) for i in range(4)]
    for name,row in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv)>1 else 88201)
