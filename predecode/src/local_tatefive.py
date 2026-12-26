"""One-thread local run with cached checksummed E5."""
from runs import tatefive as t5
from pathlib import Path
import tempfile,os
def main():
    cache=Path('cache/multilingual-e5-small').absolute()
    for k,h in t5.HASH.items():assert t5.digest(cache/k)==h,k
    dest=Path('data/tatoeba');dest.mkdir(exist_ok=True,parents=True)
    os.chdir(dest)
    old=t5.download
    def load(job):
        url,path,sha=job
        if not sha:return old(job)
        os.link(cache/path.name,path)
        assert t5.digest(path)==sha
    t5.download=load
    t5.os.cpu_count=lambda:1
    t5.run()
if __name__=='__main__':main()
