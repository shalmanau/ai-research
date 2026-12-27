"""Download UCI archives and define train-only preprocessing for T4."""
from pathlib import Path
import hashlib
from io import BytesIO
import json
import urllib.request
from zipfile import ZipFile
import numpy as np
import pandas as pd

RAW = {
    # UCI wavelet statistics, wind tunnel measurement, marine morphology, materials,
    # gamma telescope, industrial equipment.
    'banknote':'267/banknote+authentication.zip',
    'airfoil':'291/airfoil+self+noise.zip',
    'abalone':'1/abalone.zip',
    'concrete':'165/concrete+compressive+strength.zip',
    'magic':'159/magic+gamma+telescope.zip',
    'turbine':'551/gas+turbine+co+and+nox+emission+data+set.zip',
    'drybean':'602/dry+bean+dataset.zip',
    'wall':'194/wall+following+robot+navigation+data.zip'
}
SIZES = dict(banknote=(1372,4), airfoil=(1503,6), abalone=(4177,7),
             concrete=(1030,9), magic=(19020,10), turbine=(36733,11),
             drybean=(13611,16), wall=(5456,24))
BASE = 'https://archive.ics.uci.edu/static/public/'
MANIFEST = Path(__file__).with_name('t4_hashes.json')


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def source(root, name):
    """Fixed numeric subsets. No labels or identifiers as inputs."""
    root.mkdir(exist_ok=True,parents=True)
    file = root/f'{name}.zip'
    if not file.exists():
        with urllib.request.urlopen(BASE+RAW[name], timeout=100) as response:
            data = response.read()
        if not data.startswith(b'PK'):
            raise ValueError('not a zip archive')
        file.write_bytes(data)
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads(MANIFEST.read_text())[name]:
        raise ValueError('Upstream archive changed')
    with ZipFile(BytesIO(raw)) as z:
        def table(path, **kw):
            return pd.read_csv(BytesIO(z.read(path)), **kw).to_numpy()
        if name == 'banknote':
            x = table('data_banknote_authentication.txt', header=None, usecols=range(4))
        elif name == 'airfoil':
            x = table('airfoil_self_noise.dat', sep='\t', header=None)
        elif name == 'abalone':
            x = table('abalone.data', header=None, usecols=range(1,8))
        elif name == 'concrete':
            import xlrd
            book = xlrd.open_workbook(file_contents=z.read('Concrete_Data.xls'))
            sh = book.sheet_by_index(0)
            x = np.asarray([sh.row_values(r) for r in range(1,sh.nrows)])
        elif name == 'magic':
            x = table('magic04.data',header=None,usecols=range(10))
        elif name == 'turbine':
            x = np.concatenate([table(f'gt_{y}.csv') for y in range(2011,2016)])
        elif name == 'drybean':
            content = z.read('DryBeanDataset/Dry_Bean_Dataset.arff')
            start = next(i for i,s in enumerate(content.splitlines()) if s.strip().upper()==b'@DATA')
            x = pd.read_csv(BytesIO(content),header=None,skiprows=start+1,usecols=range(16)).to_numpy()
        elif name == 'wall':
            x = table('sensor_readings_24.data',header=None,usecols=range(24))
        else:
            raise KeyError(name)
    x = x.astype(float)
    if x.shape != SIZES[name] or not np.isfinite(x).all():
        raise ValueError((name,x.shape))
    return x


def split(name, root=Path('local/cache/t4')):
    x = source(root, name)
    # Normalize signed zeros to avoid bitwise near-duplicates across splits.
    x[x==0.] = 0.
    idx = np.sort(np.unique(x,axis=0,return_index=True)[1])
    rng = np.random.default_rng(90773)
    if name == 'wall':
        i,j = int(len(x)*.7),int(len(x)*.85)
        parts = [idx[idx<i-32],idx[(idx>=i)&(idx<j-32)],idx[idx>=j]]
        mode = 'record order with two 32-measurement gaps'
    elif name == 'turbine':
        i,j = 7411+7628+7152,7411+7628+7152+7158
        parts = [idx[idx<i],idx[(idx>=i)&(idx<j)],idx[idx>=j]]
        mode = 'train 2011-2013, select 2014, test 2015'
    else:
        cols = {'airfoil':slice(1,5),'concrete':slice(0,7)}.get(name, slice(None))
        group, ids = np.unique(x[idx,cols],axis=0,return_inverse=True)
        a,b = int(.7*len(group)),int(.85*len(group))
        order = rng.permutation(len(group))
        draws = np.split(order,[a,b])
        parts = [idx[np.isin(ids,v)] for v in draws]
        mode = f'shuffle {len(group)} groups on {cols}'
    yy = [x[ix] for ix in parts]
    sets = [set(map(tuple, arr)) for arr in yy]
    for i, a in enumerate(sets):
        assert len(a)==len(yy[i])
        for b in sets[:i]:
            assert not (a&b)
    train = yy[0]
    mean = train.mean(0)
    scale = train.std(0)
    standardized = [(arr-mean)/scale for arr in yy]
    cov = np.cov(standardized[0], rowvar=False, ddof=0)
    chol = np.linalg.cholesky(cov)
    result = [np.linalg.solve(chol,arr.T).T.copy() for arr in standardized]
    np.testing.assert_allclose(np.cov(result[0],rowvar=False,ddof=0),
                               np.eye(train.shape[1]), atol=2.e-8)
    info = dict(name=name, n_raw=len(x), d=x.shape[1], duplicate=len(x)-len(idx),
                mode=mode, seed=90773, n_sets=list(map(len,yy)),
                raw_sha=list(map(sha, yy)), idx_sha=list(map(sha,parts)),
                whitened_sha=list(map(sha,result)), train_correlation_cond=float(np.linalg.cond(cov)),
                max_abs=[float(np.abs(a).max()) for a in result])
    return (*result,info)


if __name__ == '__main__':
    data = [split(k)[-1] for k in RAW]
    print(json.dumps(data,indent=2))

