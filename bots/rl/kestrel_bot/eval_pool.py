"""Ordered CPU-only evaluation. Only the parent writes reports."""
import multiprocessing as mp
import os
import sys
import torch
from .train import OUT


def _init(fn):
    global _job
    _job = fn


def _call(job):
    return _job(*job)


def ordered(fn, jobs, first):
    jobs = list(jobs)
    config = OUT / f"eval-workers-{first}.txt"
    workers = int(os.getenv("KESTREL_EVAL_WORKERS") or
                  (config.read_text().strip() if config.exists() else 1))
    if workers not in range(1, 5):
        raise ValueError("Use one to four workers")
    if (len(jobs) < 2 or workers == 1 or sys.platform != "linux"
            or torch.cuda.is_initialized() or torch.get_num_threads() != 1):
        for job in jobs:
            yield fn(*job)
        return
    # CLI evaluation only. Inherit read-only CPU policies; each job reseeds torch.
    with mp.get_context("fork").Pool(min(workers, len(jobs)), _init, (fn,)) as pool:
        print("EVAL_WORKERS", min(workers, len(jobs)), flush=True)
        yield from pool.imap(_call, jobs)
