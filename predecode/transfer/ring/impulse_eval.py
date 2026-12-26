"""Read-only confirmations and position interventions after frozen single-ID choices."""
from impulse_model import *
from impulse_pick import SEEDS
import resource
def rank3(v):return v.norm(dim=-1)
def error(x,ref):
    return float((rank3(x-ref)/rank3(ref).clamp_min(1.e-10)).max())
def key_id(e):return (e.j,e.row,e.col,e.before,e.after)
def decisions(tag):
    out=[]
    for seed in SEEDS:
        p=OUT/tag/str(seed)/'choice.json'
        a=json.loads(p.read_text())
        assert a['pin']==MODELS[tag][1]
        assert a['seed']==seed and a['model']==tag
        for f,d in a['raw'].items():assert sha(p.parent/f)==d
        out.append(Edit(**a['selected']) if a['selected'] is not None else None)
    return out

class Full(Core):
    def __init__(self,tag):
        super().__init__(tag)
        self.head=None
        if self.muon:
            # Llama 3 frequency scaling, independently generated from the pinned configuration.
            cfg=json.loads((self.root/'config.json').read_text())
            scale=cfg['rope_scaling'];L=scale['original_max_position_embeddings']
            f=1./(float(cfg['rope_theta'])**(t.arange(0,self.d,2).float()/self.d))
            wavelength=2*math.pi/f
            lo=scale['low_freq_factor'];hi=scale['high_freq_factor'];s=scale['factor']
            ratio=((L/wavelength-lo)/(hi-lo)).clamp(0,1)
            freq=ratio*f+(1.-ratio)*f/s
            angles=t.arange(128,dtype=t.float32)[:,None]*freq
            self.cs=angles.cos();self.sn=angles.sin()
        with safe_open(self.path,framework='pt',device='cpu') as fo:
            self.exit_w=fo.get_tensor('model.norm.weight').float() if self.muon else None
            self.head=fo.get_tensor('lm_head.weight' if self.muon else 'model.lm_head.weight').float()
            for j,b in enumerate(self.blocks):
                name=self.prefix+str(j)+('.self_attn.' if self.muon else '.attn.')
                b.update(q=fo.get_tensor(name+'q_proj.weight').float(),k=fo.get_tensor(name+'k_proj.weight').float())
                if not self.muon:b['rot']=fo.get_tensor(name+'rope.rotations').float()
    def rotate(self,y,b):
        n=y.size(-2)
        if self.muon:
            u,v=y.chunk(2,-1)
            c=self.cs[:n];s=self.sn[:n]
            return t.cat((u*c-v*s,u*s+v*c),dim=-1)
        return t.einsum('tdij,bhtdj->bhtdi',b['rot'][:n],y.unflatten(-1,(-1,2))).flatten(-2)
    def attention(self,h,b):
        z=self.norm(h,b['pre'])
        q,k,v=[F.linear(z,b[key]).unflatten(-1,(-1,self.d)).transpose(1,2) for key in ('q','k','v')]
        q=self.rotate(q,b);k=self.rotate(k,b)
        if self.rep>1:
            k=k.repeat_interleave(self.rep,1);v=v.repeat_interleave(self.rep,1)
        scale=self.d**-.5 if self.muon else 1./self.d
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=scale)
        return F.linear(y.transpose(1,2).flatten(-2),b['o'])
    def roll(self,h,n,edit=None,where='all',probe=None):
        """For partial interventions splice up projections computed with literal original/replacement weights."""
        assert where in ('all','first','other')
        if edit is not None:
            b=self.blocks[edit.j];w=b['up'].clone()
            assert float(w[edit.row,edit.col])==edit.before
            w[edit.row,edit.col]=edit.after
            assert edit.after==bf(edit.after)
        states=[h]
        for i in range(n):
            for j,b in enumerate(self.blocks):
                h=h+self.attention(h,b)
                x=self.norm(h,b['post']);g=F.silu(F.linear(x,b['gate']))
                if edit is not None and j==edit.j:
                    u=F.linear(x,w)
                    if where!='all':
                        old=F.linear(x,b['up'])
                        if where=='first':u[:,1:]=old[:,1:]
                        else:u[:,:1]=old[:,:1]
                else:u=F.linear(x,b['up'])
                if probe is not None:probe(i,j,h,x,g,u,b)
                h=h+F.linear(g*u,b['down'])
            states.append(h)
        return states
    def check_native(self,h):
        # The public native implementation is reused only for verification. No external weights are read.
        sys.path.insert(0,str(BASE/'native'))
        from llama import Llama
        from lee import Lee
        from stories import phases
        x=object.__new__(Llama if self.muon else Lee)
        x.w={};x.dtype=t.float32;x.dev='cpu';x.core=self.J
        if self.muon:
            cfg=json.loads((self.root/'config.json').read_text())
            x.cs,x.sn=phases(self.d,cfg['rope_theta'],128,'cpu',cfg['rope_scaling'])
        for j,b in enumerate(self.blocks):
            stem=self.prefix+str(j)+'.'
            names=('input_layernorm','post_attention_layernorm','mlp.gate_proj','mlp.up_proj','mlp.down_proj',
                     'self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj') if self.muon else (
                     None,None,'ffn.w1','ffn.w3','ffn.w2','attn.q_proj','attn.k_proj','attn.v_proj','attn.output_proj')
            for key,source in zip(('pre','post','gate','up','down','q','k','v','o'),names):
                if source is not None:x.w[stem+source+'.weight']=b[key]
            if not self.muon:x.w[stem+'attn.rope.rotations']=b['rot']
        states=self.roll(h,self.L)
        worst=0.
        for i in range(self.L):
            h=x.step(h,None,i)
            worst=max(worst,error(h,states[i+1]))
        assert worst<.002,worst
        return worst

def streams(m):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    tkr=Tokenizer.from_file(str(m.root/'tokenizer.json'))
    file=BASE/'cache/w2-train.parquet'
    articles=[];article=None
    for i,raw in enumerate(pq.read_table(file,columns=['text'],use_threads=False)['text'].to_pylist()):
        s=raw.strip()
        if not s:continue
        if s.startswith('=') and s.endswith('=') and s.count('=')==2:
            article=[i,[]]
            articles.append(article)
        if article:article[1].append(s+'\n')
    assert len(articles)>124
    rng=np.random.default_rng(711144);wiki=[];meta=[]
    for a in rng.permutation(len(articles)-100)+100:
        row,parts=articles[a]
        ids=[]
        for s in parts:ids.extend(tkr.encode(s,add_special_tokens=False).ids)
        if len(ids)<48:continue
        start=int(rng.integers(len(ids)-47))
        meta.append(dict(article=int(a),row=row,offset=start,tokens=len(ids)))
        wiki.append(ids[start:start+48])
        if len(wiki)==24:break
    assert len(wiki)==len({r['article'] for r in meta})==24
    noise=np.random.default_rng(711143).integers(0,m.vmax,size=(16,48),dtype='int64')
    return {'noise':noise,'wiki':np.asarray(wiki,dtype='int64')},dict(articles=meta,wiki=sha(file),tokenizer=sha(m.root/'tokenizer.json'))

def variants(m,picks):
    e=picks[0]
    if e is None:return {}
    def pert(j,r,c,delta):
        z=float(m.blocks[j]['up'][r,c])
        return Edit(j,r,c,z,bf(z+delta))
    cases={'chosen':e,'first':e,'other':e,
           'opposite':pert(e.j,e.row,e.col,-e.delta),
           'next_col':pert(e.j,e.row,(e.col+1)%m.D,e.delta),
           'next_row':pert(e.j,(e.row+1)%m.blocks[e.j]['up'].shape[0],e.col,e.delta)}
    if m.muon:cases['known']=Edit(0,3051,762,float(m.blocks[0]['up'][3051,762]),-24.)
    for i,arm in enumerate(picks[1:],start=2):
        if arm is not None:cases['replica'+str(i)]=arm
    return cases

class Probe:
    """All impulse coordinates below are measured at fixed, unedited inputs."""
    def __init__(self,e):self.e=e;self.trace=[]
    def __call__(self,i,j,h,x,g,u,b):
        if j!=self.e.j:return
        r=self.e.row;d=b['down'][:,r];a=g[:,:,r];c=x[:,:,self.e.col]
        s=self.e.delta*a*c
        impulse=s.abs()*d.norm()
        rel=impulse/h.norm(dim=-1).clamp_min(1.e-10)
        values=t.stack((a,c,u[:,:,r],s,impulse,rel),-1)
        self.trace.append(values)
    def pack(self):return t.stack(self.trace,dim=1).numpy()

def integrity(m,ids,picks):
    # Check every configuration against an exact direct single-token rollout and undo.
    e=picks[0];h=m.enter(ids)
    assert e is not None
    original=m.blocks[e.j]['up'].clone()
    details=[]
    def check_local(i,j,h,x,g,u,b):
        if j!=e.j:return
        r=e.row
        true=F.linear(x,mod)
        predicted=u[:,:,r]+e.delta*x[:,:,e.col]
        err=error(predicted[...,None],true[:,:,r:r+1])
        vec=F.linear(g*true,b['down'])
        z=F.linear(g*u,b['down'])+(g[:,:,r]*x[:,:,e.col]*e.delta).unsqueeze(-1)*b['down'][:,r]
        details.append(dict(i=i,up_rel=err,output_rel=error(z,vec)))
        assert (u[:,:,:r]==true[:,:,:r]).all() and (u[:,:,r+1:]==true[:,:,r+1:]).all()
    mod=original.clone();mod[e.row,e.col]=e.after
    assert int((original!=mod).sum())==1
    base=m.roll(h,m.L,probe=check_local);first=m.roll(h,m.L,e,'first')
    other=m.roll(h,m.L,e,'other');actual=m.roll(h,m.L,e)
    m.apply(e)
    edited=m.roll(h,m.L)
    single,_,_=m.single(h[:,0],m.L)
    m.apply(e,undo=True)
    assert t.equal(m.blocks[e.j]['up'],original)
    restored=m.roll(h,m.L)
    assert all(t.equal(x,y) for x,y in zip(actual,edited))
    assert all(t.equal(x,y) for x,y in zip(base,restored))
    assert all(t.equal(x[:,0],y[:,0]) for x,y in zip(base,other))
    assert all(t.equal(x[:,0],y[:,0]) for x,y in zip(actual,first))
    maxfirst=error(t.stack([z[:,0] for z in edited],1),single)
    assert maxfirst<.01 and max(q['output_rel'] for q in details)<1.e-4
    return dict(local=details,single_rel=maxfirst,native_rel=m.check_native(h),all_checks=True,
                one_weight=int((original!=mod).sum()),matrix_max=float(original.abs().max()),
                matrix_norm=float(original.norm()),delta_over_max=abs(e.delta)/float(original.abs().max()),
                delta_over_frob=abs(e.delta)/float(original.norm()))

def hidden(m,u,picks,cases):
    h=m.enter(u);p=Probe(picks[0])
    old=m.roll(h,m.L,probe=p)
    new=m.roll(h,m.L,picks[0])
    rows={'teacher':old[m.L],'ordinary':old[m.k],'chosen':new[m.k],'deep':new[m.L]}
    v=h.clone()
    v[:,0]=m.single(h[:,0],m.r)[0][:,-1]
    rows['advance']=m.roll(v,m.k)[-1]
    cache={picks[0]:rows['chosen']}
    for name,e in cases.items():
        if name in rows:continue
        if name in ('first','other'):
            rows[name]=m.roll(h,m.k,e,name)[-1]
            assert t.equal(rows[name][:,0],rows['chosen' if name=='first' else 'ordinary'][:,0])
        else:
            if e not in cache:cache[e]=m.roll(h,m.k,e)[-1]
            rows[name]=cache[e]
    assert all(t.isfinite(x).all() for x in rows.values())
    return rows,p.pack()

def scores(m,u,rows):
    # Reuse teacher logits only within a small vocabulary chunk. All reported positions are 4..46.
    gold=t.as_tensor(u[:,5:],dtype=t.long).flatten()
    y=m.norm(t.stack([z[:,4:-1] for z in rows.values()]).flatten(1,2),m.exit_w)
    assert y.size(1)==len(gold)==43*len(u)
    packed=[]
    size=max(1,128//len(rows))
    for start in range(0,len(gold),size):
        logits=F.linear(y[:,start:start+size].contiguous(),m.head)
        p=logits.log_softmax(-1)
        idx=gold[None,start:start+size].expand(len(rows),-1)
        best=logits.argmax(-1)
        kl=((p[:1]-p)*p[:1].exp()).sum(-1)
        nll=-p.gather(-1,idx[:,:,None]).squeeze(-1)
        z=t.stack((kl,nll,(idx==best).float(),(best==best[:1]).float()),-1)
        packed.append(z.numpy())
        del logits,p
    data=np.concatenate(packed,axis=1).reshape(len(rows),len(u),43,4)
    assert (data[0,:,:,0]==0).all() and (data[0,:,:,3]==1).all()
    return data

def verify_choices():
    lines=(OUT/'choices.sha256').read_text().splitlines()
    assert len(lines)==len(SEEDS)*len(MODELS)
    found=set()
    for line in lines:
        value,name=line.split()
        assert sha(Path(name))==value
        found.add(Path(name).resolve())
    assert found=={OUT/tag/str(seed)/'choice.json' for tag in MODELS for seed in SEEDS}

@t.inference_mode()
def evaluate(tag,batch=4):
    verify_choices()
    tic=time.perf_counter();dest=OUT/tag
    picks=decisions(tag)
    if picks[0] is None:
        print(tag,'declined',flush=True)
        return
    m=Full(tag)
    streams_data,source=streams(m)
    cases=variants(m,picks)
    checks=integrity(m,streams_data['noise'][:2,:16],picks)
    print(tag,'checks',checks,round(time.perf_counter()-tic,2),flush=True)
    metadata=dict(source=source,checks=checks,cases={k:asdict(v) for k,v in cases.items()},model=tag,
                  torch=t.__version__,numpy=np.__version__,batch=batch,metrics=['kl','nll','accuracy','agree'],
                  probe=['silu_gate','column','up','delta_product','delta_norm','relative_to_input'],
                  pin=m.pin,ids={},durations={})
    dump(metadata,dest/'eval.json')
    for split,ids in streams_data.items():
        metadata['ids'][split]=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
        probes=[];out=[];times=[]
        for start in range(0,len(ids),batch):
            file=dest/f'tmp-{batch}-{split}-{start}.npz'
            piece=ids[start:start+batch]
            if file.exists():
                with np.load(file) as data:
                    assert np.array_equal(data['ids'],piece)
                    out.append(data['scores']);probes.append(data['probe'])
                    times.append(data['times'].tolist());methods=data['methods'].tolist()
                continue
            t0=time.perf_counter()
            rows,p=hidden(m,piece,picks,cases)
            t1=time.perf_counter();obs=scores(m,piece,rows);t2=time.perf_counter()
            methods=list(rows)
            out.append(obs);probes.append(p);times.append([t1-t0,t2-t1])
            np.savez_compressed(file,ids=piece,methods=methods,scores=obs,probe=p,times=times[-1])
            print(tag,split,start+len(piece),'hidden/readout',np.round(times[-1],1),
                  'elapsed',round(t2-tic),'rss_MiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                  'KL',np.round(obs.mean((1,2))[:,0],4),flush=True)
        metadata['durations'][split]=times;metadata['methods']=methods
        np.savez_compressed(dest/f'{split}.npz',scores=np.concatenate(out,1),methods=methods,probes=np.concatenate(probes),
                            times=times)
        metadata['elapsed']=time.perf_counter()-tic
        metadata['peak_RSS_MiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        dump(metadata,dest/'eval.json')
        for start in range(0,len(ids),batch):
            # Temporary ID records are local to this job and are not part of the deliverable.
            (dest/f'tmp-{batch}-{split}-{start}.npz').unlink(missing_ok=True)
        print(tag,split,'totals',[(x,np.round(y,5)) for x,y in zip(methods,np.concatenate(out,1).mean((1,2)))],flush=True)

if __name__=='__main__':
    for tag in (sys.argv[1:] or list(MODELS)):evaluate(tag)
