from .hq107001_eval import prefix, product, s, torch, ordered, json

if __name__=="__main__":
    torch.set_num_threads(1)
    models = {}
    for key in ("hq107701","hq108101"):
        models[key],step = s.load(key+"/span512/step3569664.pt")
        assert step==3569664
    root = s.train.OUT/"test108601"
    root.mkdir(exist_ok=False)

    def job(seed,seat,name):
        return f"{seed}-{seat}-{name}.json",{k:prefix(net,seed,seat,name,detail=True) for k,net in models.items()}

    jobs = product(range(108601,108665),(1,2),("K","B"))
    for name,row in ordered(job,jobs,108601):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
