"""Regenerate all random inputs for an existing S3 archive, without model inference."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from experiments.paths.direct import SOURCES, METHODS, inputs, check_designs


def verify_noise(root):
    assert check_designs() == len(METHODS)
    count=0
    for i,src in enumerate(SOURCES):
        for j in range(8):
            f=root/f'{src}_{j}.npz'
            with np.load(f) as saved:
                r,_ = inputs(i,j)
                assert hashlib.sha256(r.tobytes()).hexdigest()==str(saved['digest'])
                assert list(saved['methods'])==list(METHODS)
                count+=len(r)
        print(src,'successful, cumulative inputs',count,flush=True)
    return count


if __name__ == '__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--root',type=Path,default=Path('local/s3'))
    print('matched',verify_noise(a.parse_args().root))

