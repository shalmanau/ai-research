"""Greedy decoding on 455M LoopLM. Direct loading of a pinned safetensors file, no remote Python."""
import json,sys,os,math,hashlib,time,argparse,urllib.request,tempfile,shutil
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
from tokenizers import Tokenizer
from safetensors import safe_open
from infer import Runtime
from knob_file import HASH,two
REPO='Mihara-bot/LoopLM-Llama3Arch-2x10-Muon'
REV='a61a18bab07d1f2fd09aa59fa76a47a17185aeb8'
EDIT_HASH='5935a8e5392919e8ef3d69620ca2ef4dda4f032dfbc9da8e2b1f68c0b865a886'
DEFAULT=Path('cache/native')/REPO.split('/')[-1]
TABLE={'model.safetensors':HASH,'tokenizer.json':'6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b',
       'config.json':'2c7ec16e010797ec48f877eb8401a06579d7810954f6c5dcd0624b1471073f66'}
KEY='model.layers.layers.0.mlp.up_proj.weight'
ROW=3051;COL=762;ORIGINAL=.49609375
def verified(home,key,fetch):
    path=home/key
    def check(p):
        with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=TABLE[key]:raise ValueError(f'Checksum failed for {key} ({actual}). This program expects the original public checkpoint.')
    if path.exists():check(path)
    else:
        if not fetch:raise FileNotFoundError(f'{path} is missing, use --download to get the three original files')
        home.mkdir(parents=True,exist_ok=True)
        url=f'https://huggingface.co/{REPO}/resolve/{REV}/{key}'
        print('Downloading '+key,file=sys.stderr,flush=True)
        with tempfile.TemporaryDirectory(dir=home) as folder:
            temp=Path(folder)/key
            with urllib.request.urlopen(url,timeout=240) as r,temp.open('xb') as f:shutil.copyfileobj(r,f,2**20)
            check(temp)
            # Never replace an unrelated existing file, even between check and open.
            try:os.link(temp,path)
            except FileExistsError:check(path)
    return path
def rotary(cfg,device):
    n=cfg['head_dim'];p=cfg['rope_scaling']
    inv=1./(cfg['rope_theta']**(t.arange(0,n,2,device=device).float()/n))
    ramp=((p['original_max_position_embeddings']*inv/(2*math.pi)-p['low_freq_factor'])/
          (p['high_freq_factor']-p['low_freq_factor'])).clamp(0,1)
    angle=t.outer(t.arange(2048,device=device).float(),inv*(ramp+(1-ramp)/p['factor']))
    return angle.cos(),angle.sin()
class Decoder:
    tag='llama';D=1536;d=128;L=10;lead=tail=0;core=2;dtype=t.float32
    def __init__(self,home,device='cpu',fetch=False,edited=None):
        self.dev=device
        cfg=json.loads(verified(home,'config.json',fetch).read_text())
        self.tok=Tokenizer.from_file(str(verified(home,'tokenizer.json',fetch)))
        self.eos=cfg['eos_token_id'];self.eps=cfg['rms_norm_eps']
        self.cs,self.sn=rotary(cfg,device)
        self.w={}
        if edited is None:
            self.initial=ORIGINAL
            file=verified(home,'model.safetensors',fetch)
        else:
            file=Path(edited)
            self.initial=-24.
            with file.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=EDIT_HASH:raise ValueError('Expected the verified two-byte patch to -24')
        with safe_open(file,framework='pt',device='cpu') as src:
            for name in src.keys():self.w[name]=src.get_tensor(name).to(device=device,dtype=self.dtype)
        self.E=self.w['model.embed_tokens.weight']
        if float(self.w[KEY][ROW,COL])!=self.initial:raise ValueError('Wrong source parameter')
    def unembed(self,h):return F.linear(h,self.w['lm_head.weight'])
    def norm(self,h,key):return F.rms_norm(h,(self.D,),self.w[key+'.weight'],self.eps)
    def linear(self,h,key):return F.linear(h,self.w[key+'.weight'])
    def exit(self,h):return self.norm(h,'model.norm')
    def step(self,h,anchor,i):
        # This branch calculates only the autonomous history of position zero for lead mode.
        assert h.shape[1]==1 and anchor is None
        for b in range(2):
            s=f'model.layers.layers.{b}.'
            v=self.linear(self.norm(h,s+'input_layernorm'),s+'self_attn.v_proj')
            a=v.view(len(h),1,3,128).repeat_interleave(4,2).flatten(2)
            h=h+self.linear(a,s+'self_attn.o_proj')
            y=self.norm(h,s+'post_attention_layernorm')
            h=h+self.linear(F.silu(self.linear(y,s+'mlp.gate_proj'))*self.linear(y,s+'mlp.up_proj'),s+'mlp.down_proj')
        return h
def barriers(device):
    if str(device).startswith('cuda'):t.cuda.synchronize(device)
@t.inference_mode()
def generate(m,prompt,method='edit',k=8,value=-24.,count=16,top=5):
    if method not in ('edit','lead','raw','full','file'):raise ValueError(method)
    if (method=='file')!=(m.initial!=ORIGINAL):raise ValueError('Choose file mode only for a patched file')
    if not (1<=k<=10 and 1<=top<=50 and count>=1):raise ValueError('Use K in [1,10], top in [1,50], tokens >= 1')
    two(value)
    ids=m.tok.encode(prompt,add_special_tokens=False).ids
    if not ids or len(ids)+count-1>2048:raise ValueError('Need a nonempty prompt, 2048 tokens maximum including generated tokens')
    u=t.tensor([ids],device=m.dev,dtype=t.long)
    horizon=10 if method=='full' else k
    rt=Runtime(m,k=horizon,cue='lead' if method=='lead' else 'normal')
    rt.allocate(1,len(ids)+count-1)
    source=m.w[KEY]
    if float(source[ROW,COL])!=m.initial:raise RuntimeError('Model has already been modified')
    adjustment=float(value) if method=='edit' else m.initial
    continuation=[];scores=None
    try:
        if method=='edit':source[ROW,COL]=adjustment
        barriers(m.dev);start=time.perf_counter()
        for i in range(count):
            logit=m.unembed(rt.consume(u)[:,-1]).squeeze(0)
            if i==0:scores=logit.clone()
            u=logit.argmax().view(1,1);token=int(u[0,0])
            continuation.append(token)
            if token==m.eos:break
        barriers(m.dev);elapsed=time.perf_counter()-start
        if not t.isfinite(scores).all():raise ArithmeticError('Nonfinite output')
        vals,idx=scores.softmax(-1).topk(top)
        winners=[{'id':i,'token':m.tok.decode([i],skip_special_tokens=False),'p':p} for i,p in zip(idx.tolist(),vals.tolist())]
        return dict(method=method,k=horizon,weight=adjustment,extra_initial_steps=10-k if method=='lead' else 0,
            tokens=len(ids),cache_bytes=rt.cache_bytes(),seconds=elapsed,first=winners,ids=continuation,
            continuation=m.tok.decode(continuation,skip_special_tokens=False)),scores.cpu()
    finally:
        if method=='edit':source[ROW,COL]=ORIGINAL
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path',type=Path,default=DEFAULT)
    parser.add_argument('--edited',type=Path,help='read the verified -24 edited copy directly, without changes in memory')
    parser.add_argument('--download',action='store_true',help='allow downloading missing original files')
    parser.add_argument('--text',default='The name of my dog is Max. My dog is called')
    parser.add_argument('--mode',choices=['compare','full','edit','raw','lead','all'],default='compare')
    parser.add_argument('--k',type=int,default=8)
    parser.add_argument('--weight',type=float,default=-24.)
    parser.add_argument('--tokens',type=int,default=12)
    parser.add_argument('--top',type=int,default=5)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--json',action='store_true')
    a=parser.parse_args();t.set_num_threads(a.threads)
    t.backends.cuda.matmul.allow_tf32=False
    names={'compare':['raw','edit','full'],'all':['raw','edit','lead','full']}.get(a.mode,[a.mode])
    if a.edited is not None:
        if a.mode!='compare' or a.weight!=-24.:parser.error('--edited runs by itself, omit --mode and --weight')
        names=['file']
    m=Decoder(a.path,a.device,a.download,a.edited)
    out=[]
    for name in names:
        row,scores=generate(m,a.text,name,a.k,a.weight,a.tokens,a.top)
        out.append(row)
        if not a.json:
            print('\n'+name+'   K='+str(row['k'])+'   w='+str(row['weight'])+'   KV '+str(row['cache_bytes'])+' B')
            print(' | '.join(f"{r['token']!r} {100*r['p']:.3f}%" for r in row['first']))
            print(a.text+row['continuation'],flush=True)
    if a.json:
        print(json.dumps(dict(repo=REPO,revision=REV,text=a.text,experiments=out),ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
