import os,sys,random,numpy as np,torch as t,torch.nn as nn,torch.nn.functional as F,gzip,json,collections,time
from pathlib import Path
from score import *
from functools import lru_cache
from runs.corpus import sample
t.set_num_threads(int(os.environ.get('THREADS',2)))
@lru_cache(maxsize=12)
def examples(split,n):
    return sample(split,n)
def rows_from(root,model,split):
    stem=Path(root)/(model+'-'+split)
    meta=json.load(gzip.open(str(stem)+'.json.gz'))
    feats=np.load(str(stem)+'.npy',mmap_mode='r')
    assert sum(len(z[1]) for z in meta)==len(feats)
    rows=examples(split,len(meta))
    ptr=0
    for z,item in zip(meta,rows):
        uid,of,pred,ids=z[:4]
        assert item['id']==uid
        raw=feats[ptr:ptr+len(of)]
        ptr+=len(of)
        yield raw,of,item,ids,pred
def gold_boundary(item,of):
    ctx=item['context']
    selected=None
    for a,v in zip(item['answers']['answer_start'],item['answers']['text']):
        if a>=0 and ctx[a:a+len(v)]==v:
            selected=(a,v);break
    if selected is None:
        for a,v in zip(item['answers']['answer_start'],item['answers']['text']):
            indices=[m.start() for m in re.finditer(re.escape(v),ctx)]
            if indices:
                selected=(min(indices,key=lambda i:abs(i-a)),v);break
    if selected is None:return (-1,-1)
    a,v=selected
    b=a+len(v)
    left=next((i for i,(l,r) in enumerate(of) if r>a),len(of)-1)
    right=next((len(of)-1-i for i,(l,r) in enumerate(reversed(of)) if l<b),left)
    return left,max(left,right)
def choose(raw,mode):
    if mode in ('lmplus','attplus') and raw.shape[1]<74:raise ValueError('Requires measure() with token spelling correction.')
    if mode=="all":return raw[:,:73]
    if mode=="lmplus":return raw[:,73:74]
    if mode=="attplus":return np.concatenate([raw[:,:72],raw[:,73:74]],axis=1)
    if mode=="mid":return raw[:,18:54]
    if mode=="exit":return raw[:,:54]
    if mode=='att':return raw[:,:72]
    if mode=='last':return raw[:,0:72:3]
    if mode=='query':return raw[:,1:72:3]
    if mode=='mean':return raw[:,12:72:18]
    if mode=='late':return raw[:,36:72]
    if mode=='early':return raw[:,:36]
    if mode=='lm':return raw[:,72:73]
    if mode=='pool':return raw[:,12:72:18].mean(1,keepdims=True)
    raise ValueError(mode)
def prepare(root,model,split,mode):
    items=[]
    for raw,of,item,ids,pred in rows_from(root,model,split):
        x=choose(raw,mode).astype('f')
        if mode in ("all","lm","lmplus","attplus"):x[:,-1]=np.maximum(x[:,-1],-30)
        items.append((t.from_numpy(x),gold_boundary(item,of),item,of,ids,pred))
    return items
def batch(items):
    xs=t.nn.utils.rnn.pad_sequence([r[0] for r in items],batch_first=True)
    lengths=t.tensor([len(r[0]) for r in items])
    mask=t.arange(xs.shape[1])[None]>=lengths[:,None]
    y=t.tensor([r[1] for r in items])
    return xs,mask,y
class Net(nn.Module):
    def __init__(self,d,h=48,arch='conv'):
        super().__init__()
        self.register_buffer('mean',t.zeros(d));self.register_buffer('sd',t.ones(d))
        self.start=nn.Linear(d,h)
        self.body=nn.ModuleList(nn.Conv1d(h,h,5,padding=2) for _ in range(3 if arch=='conv' else 0))
        self.drop=nn.Dropout(.12)
        self.final=nn.Linear(h,3)
    def forward(self,x,mask):
        h=F.gelu(self.start(((x-self.mean)/self.sd).clamp(-8,8)))
        for layer in self.body:
            h=h.masked_fill(mask.unsqueeze(-1),0)
            h=h+self.drop(F.gelu(layer(h.transpose(1,2)).transpose(1,2)))
        return self.final(h).masked_fill(mask.unsqueeze(-1),-1e4)
def fit(rows,seed=3,epochs=10,arch='conv',width=48,verbose=1):
    assert all(0<=row[1][0]<=row[1][1]<len(row[0]) for row in rows)
    t.manual_seed(seed)
    g=random.Random(seed)
    net=Net(rows[0][0].shape[1],width,arch)
    X=t.cat([z[0] for z in rows])
    net.mean.copy_(X.mean(0));net.sd.copy_(X.std(0).clamp(min=1e-5));del X
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    bs=32
    order=sorted(rows,key=lambda y:len(y[0]))
    start=time.monotonic()
    for ep in range(epochs):
        net.train()
        losses=[]
        for i in range(0,len(order),bs*8):
            zone=order[i:i+bs*8];g.shuffle(zone)
            order[i:i+bs*8]=zone
        blocks=[order[j:j+bs] for j in range(0,len(order),bs)]
        g.shuffle(blocks)
        for group in blocks:
            x,mask,y=batch(group)
            score=net(x,mask)
            loss=(F.cross_entropy(score[:,:,0],y[:,0])+F.cross_entropy(score[:,:,1],y[:,1]))*.5
            ids=t.arange(mask.shape[1])[None,:]
            inside=(ids>=y[:,0,None])&(ids<=y[:,1,None])
            loss=loss+.4*F.cross_entropy(score[:,:,2],inside.float()/inside.sum(1,keepdim=True))
            opt.zero_grad(set_to_none=True);loss.backward();t.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step();losses.append(loss.item())
        if verbose:print('epoch',ep,round(np.mean(losses),3),round(time.monotonic()-start,1),flush=True)
    return net.eval()
def decode(s,limit=32):
    # Maximize start+end score among contiguous spans of <=limit tokens.
    n=len(s)
    vals=np.lib.stride_tricks.sliding_window_view(np.pad(s[:,1],(0,limit-1),constant_values=-1e4),limit)
    a,d=divmod(int(np.argmax(vals+s[:,0,None])),limit)
    return a,a+d
def render(x,a,b):
    _,_,r,of,_,_=x
    return r['context'][of[a][0]:of[b][1]].strip()
@t.inference_mode()
def predict(net,rows):
    outs=[]
    for j in range(0,len(rows),32):
        block=rows[j:j+32];x,m,y=batch(block)
        scores=net(x,m).numpy()
        outs.extend(z[:len(row[0])].copy() for row,z in zip(block,scores))
    return outs
def evaluate(scores,rows,lang='en',label=''):
    measures=[]
    for row,s in zip(rows,scores):
        a,b=decode(s)
        pred=render(row,a,b)
        em,f=score_prediction(pred,row[2],lang)
        l,r=row[1]
        measures.append([em,f]+([a==l,b==r,s[:,2].argmax() in range(l,r+1)] if l>=0 else [np.nan]*3))
    out=np.nanmean(measures,0)
    print(label,len(rows),'EM F1 start end hit',np.round(100*out,2),flush=True)
    return out
def store_net(name,net,mode,arch='conv'):
    t.save(dict(mode=mode,arch=arch,width=net.start.out_features,state=net.state_dict()),name)
def restore(name):
    ck=t.load(name,weights_only=True,map_location='cpu')
    net=Net(len(ck['state']['mean']),ck['width'],ck['arch'])
    net.load_state_dict(ck['state']);return net.eval(),ck['mode']
def trial():
    root='data/pilot'
    for m in ['q05','sm']:
        for mode in ('att','all','last','mean','lm'):
            rows=prepare(root,m,'learn',mode)
            net=fit(rows,verbose=int(mode=='att'))
            store_net('results/'+m+'-'+mode+'.pt',net,mode)
            del rows
            for z in ['q05','sm']:
                items=prepare(root,z,'dev',mode)
                evaluate(predict(net,items),items,'en',' '.join([m,mode,z]))
if __name__=='__main__':trial()
