"""One-thread local source-routing experiment. Paths are relative to this directory."""
import os, sys
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'RAYON_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
CACHE=HERE/'cache'
CACHE.mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(CACHE),XDG_CACHE_HOME=str(CACHE))
sys.dont_write_bytecode=True
import hashlib, json
from tokenizers import Tokenizer
import numpy as np
BUDGET=HERE.parent/'budget'
sys.path.insert(0,str(BUDGET))
AD=HERE.parent/'data/learnloop'
DATA=HERE.parent/'cache/budget'
SEEDS=(21713,5711,8849)
T=96
V=4096
TOK=Tokenizer.from_file(str(BUDGET/'stories4096.json'))
def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def mark(line):
    return hashlib.sha256(' '.join(line.split()).casefold().encode()).digest()
def rowhash(ids):
    return hashlib.sha256(np.asarray(ids,'<u2').tobytes()).hexdigest()
def write_json(path,x):
    Path(path).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
def ids(text):
    return np.array([TOK.token_to_id('Ġ'+n) for n in text.split()],np.int64)
# Before adaptation disjoint pools. No part of a held-out ID may appear in any train window.
NAMES={
    'train':(ids('Tim Ben Timmy Tom Sam Max Jack Bob John Joe Benny Billy Tommy Jimmy Sammy Jake Johnny Peter Jim Pete Bobby Leo'),
             ids('Lily Sara Anna Mia Lucy Sue Jane Sarah Daisy Sally Lila Molly Jill Amy Emma Mary Jen Jenny Emily Susie Lisa Ann')),
    'dev':(ids('George Mark Dave Ted Tony'),ids('Alice Grace Bella Maria Rose')),
    'test':(ids('Toby Joey Fred Remy Alex Mike Jerry Andy'),ids('Polly Sandy Kate Lola Sophie Ella Rosie Kitty'))}
POOL={k:np.concatenate(p) for k,p in NAMES.items()}
GENDER={int(x):j for pair in NAMES.values() for j,p in enumerate(pair) for x in p}
ALL=set(GENDER)
HELD=set(POOL['dev'])|set(POOL['test'])
assert len(GENDER)==sum(len(p) for p in POOL.values())
ALPHA=[TOK.id_to_token(i)[0].isalpha() and not TOK.id_to_token(i).startswith('Ġ') for i in range(V)]
# A marker always requires a visible, non-letter word boundary to the right.
def visible_names(x):
    return [i for i,y in enumerate(x[:-1]) if int(y) in ALL and not ALPHA[x[i+1]]]
def renaming(x,positions,pool,seed):
    rng=np.random.default_rng(seed)
    supply=[list(rng.permutation(row)) for row in NAMES[pool]]
    out=x.copy()
    table={}
    for pos in positions:
        a=int(x[pos])
        if a not in table: table[a]=int(supply[GENDER[a]].pop())
        out[pos]=table[a]
    return out,table
def load(part,n=None):
    with np.load(CACHE/(part+'.npz'),allow_pickle=False) as src:
        return {k:v[:n].copy() for k,v in src.items()}
def take(d,ix):
    return {k:v[ix] for k,v in d.items()}
