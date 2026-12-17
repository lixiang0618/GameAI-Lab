"""Fail closed for local search jobs. Stop before replacing a completed artefact."""
import os
from pathlib import Path
import shutil
from contextlib import contextmanager
import gzip

MIB = 1024**2
MAX_FILE = 128*MIB


def check(path: Path, written: int = 0):
    import psutil
    if (psutil.Process().memory_info().rss >= 512*MIB
            or psutil.virtual_memory().available < 2048*MIB
            or shutil.disk_usage(path.parent).free < 20480*MIB
            or written >= MAX_FILE):
        raise RuntimeError("Search paused for resource safety. No game outcome assigned.")


@contextmanager
def guarded_output(path: Path):
    check(path)
    tmp = path.with_suffix(path.suffix+".partial")
    with gzip.open(tmp,"wt",compresslevel=1,encoding="utf8") as f:
        yield f
    check(tmp,tmp.stat().st_size)
    os.replace(tmp,path)
