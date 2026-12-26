"""Offline lightweight checks using real samples and a synthetic 4D causal decoder."""
import sys,os,hashlib
from pathlib import Path
os.environ['TOKENIZERS_PARALLELISM']='false'
root=Path(__file__).resolve().parents[2];os.chdir(root)
sys.path.insert(0,str(root/'native'))
import hstart as h
import numpy as np
from tokenizers import Tokenizer
t=h.t;t.set_num_threads(1);t.set_num_interop_threads(1)
class Decoder:
    def __init__(self):
        self.dev='cpu';self.tok=Tokenizer.from_file(str(h.get('llama','tokenizer.json')))
        self.E=t.randn(128000,4);self.W=t.randn(4,23)
    def enter(self,u):
        return self.E[u],None
    def step(self,x,a,k):
        return x+.03*t.tanh(x.cumsum(1))
    def exit(self,x):
        return x
    def unembed(self,h):
        return h@self.W
t.manual_seed(1213)
m=Decoder();best={};temps={};b=[t.randn(4) for _ in range(4)]
for name in ['validation','test','news']:
    n,extra=(6,0) if name=='validation' else (48,48)
    windows=h.sample(m,name,n,extra)
    for phase,batch in windows.items():
        ids=batch['ids']
        print('check',phase,ids.shape,h.digest(ids),'articles',np.unique(batch['clusters']).size,'starts',np.unique(ids[:,0]).size)
        u=t.tensor(ids[:2]%23)
        stats,diag,fit=h.panels(m,u,b,phase,best,temps)
        print('max singleton relative',max(row['first_after'] for row in diag))
        assert all(row['first_after']<1e-6 for row in diag)
        rows=h.means(stats,phase)
        assert np.allclose(stats['10/native'][:,:,3],0)
        if name=='validation':
            for k in h.K:
                key=str(k)
                assert abs(min(fit[key].values())-stats[key+'/temp'][:,4:,2].mean())<1.e-4
                best[key]='foreign'
        print('passes',len(rows))
