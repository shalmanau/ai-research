"""Time real greedy verification. The timer never has access to a future answer."""
from pathlib import Path
import time,os,json,tempfile,hashlib,random,platform,gc,sys,subprocess
import numpy as np
from tokenizers import Tokenizer
from guard.engine import Engine,t
from guard.online import Table,Session,simulate
from guard import data
from guard.pack import pack
from guard.data import checksum,pq
from thought.assets import receive

MODELS={
 'q':('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775','fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'),
 'c':('Qwen/Qwen2.5-Coder-0.5B-Instruct','ea3f2471cf1b1f0db85067f1ef93848e38e88c25','f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44')}
SETS={
 'mbpp':('google-research-datasets/mbpp','4bb6404fdc6cacfda99d4ac4205087b89d32030c','sanitized/test'),
 'human':('openai/openai_humaneval','7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544','openai_humaneval/test'),
 'gsm':('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866','main/train'),
 'arc':('allenai/ai2_arc','210d026faf9955653af8916fad021475a3f00453','ARC-Easy/train')}
WIDTH=4
POLICIES=('deep','trim','fused','reinvest','always','single','safe')
def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()
def fetch_model(tag,root):
    name,rev,check=MODELS[tag]
    dest=root/name.split('/')[-1]
    for f in ('config.json','tokenizer.json','model.safetensors'):
        receive('https://huggingface.co/'+name+'/resolve/'+rev+'/'+f,dest/f,
                check if f=='model.safetensors' else None)
    return dest
def get_table(root):
    file=root/'table.bin'
    if not file.exists():
        data.download('bank');pack(['bank'])
        assert checksum(root/'bank.bin')=='dcf98904f73491babce99a32e5678251c106bb685ee4a1d4c7197ac703d61762'
        src=Path(__file__).parent
        subprocess.run(['g++','-std=c++17','-O3',str(src/'compilebank.cpp'),'-o',str(root/'makebank')],check=True)
        subprocess.run([str(root/'makebank'),str(root/'bank.bin'),str(file)],check=True)
    assert checksum(file)=='0d8c82da5aee103b9c0ea7d4bb7525543e25901e7f12350c4ecab5904ca0a5f9'
    return Table(file)
def inputs(root,tok,task,n,offset):
    name,revision,f=SETS[task]
    file=receive('https://huggingface.co/datasets/'+name+'/resolve/'+revision+'/'+f+'-00000-of-00001.parquet',root/('by-'+task+'.parquet'))
    rows=pq.read_table(file,use_threads=False).to_pylist();usable=[]
    for i in sorted(range(len(rows)),key=lambda i:sha(f'BYlive-v1/{task}/{i}')):
        r=rows[i]
        if task=='arc':
            ch=r['choices'];body=r['question']+'\n'+'\n'.join(x+'. '+q for x,q in zip(ch['label'],ch['text']))
            body+='\nExplain your reasoning, then give the correct letter.'
        elif task=='mbpp':
            body='Write a Python function for this problem. Output code only.\n'+r['prompt']
        elif task=='human':
            body='Complete this function. Reply with the Python function only.\n'+r['prompt']
        elif task=='gsm':
            body=r['question']+'\nSolve the problem step by step and give the final numerical answer.'
        prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n'
        p=tok.encode(prompt,add_special_tokens=False).ids
        if not (16<=len(p)<=324):continue
        usable.append((i,sha(prompt),p))
        if len(usable)>=n+offset:break
    assert len(usable)==n+offset
    return usable[offset:],checksum(file)

def run_one(model,tokens,lex,L,arm,*,timefn=time.perf_counter,width=WIDTH,details=False):
    begin=timefn();session=Session(arm,tokens,lex,width)
    out=[];counts=[];candidates=0;slots=0;front=len(tokens)-1
    draft_seconds=0.
    while len(out)<L:
        a=timefn();draft=session.plan()
        candidates+=len(draft)
        source=draft if arm in ('single','trim') else draft+[0]*(width-len(draft))
        args=[session.words[-1]]+source
        slots+=len(args)
        t0=timefn();draft_seconds+=t0-a
        guesses=model.predict(args,front+len(out))
        d=timefn()
        block=[]
        for i,v in enumerate(guesses):
            block.append(v)
            if v in model.eos or len(out)+len(block)>=L or i>=len(draft) or draft[i]!=v:break
        out.extend(block)
        stop=out[-1] in model.eos or len(out)==L
        session.commit(block,stop)
        if details:counts.append((len(block),d-t0))
        draft_seconds+=timefn()-d
        if stop:break
    secs=timefn()-begin
    checked=session.audit()
    row=dict(mode=arm,calls=session.verified,slack=session.credit,other=session.completed if checked else None,
             forced=session.forced,tokens=len(out),ended=out[-1] in model.eos,
             nodes=candidates,positions=slots,seconds=secs,overhead=draft_seconds,sha=sha(np.asarray(out,dtype='<i4').tobytes()))
    if details:row['times']=counts
    return row,out,session.ends,session.ref
def check(step,p,lex):
    row,out,ends,ref=step
    result=simulate(row['mode'],p,out,lex)
    shadow=simulate('deep',p,out,lex)
    row['ref_replay']=shadow.verified
    if row['other'] is not None:assert shadow.ends==ref
    assert (ends,result.verified)==(result.ends,row['calls'])
    idx=np.arange(1,len(out)+1)
    excess=np.searchsorted(ends,idx)-np.searchsorted(shadow.ends,idx)
    row['worst_prefix']=int(max(0,max(excess)));row['cost_diff']=row['calls']-shadow.verified
    return row
@t.inference_mode()
def live(tag,n=12,limit=96,time_limit=15600,threads=2,offset=0):
    t.set_num_threads(threads)
    start=time.monotonic();root=data.CACHE;root.mkdir(exist_ok=True,parents=True)
    file=Path.cwd()/(f'by-hardware-{tag}.json')
    modeldir=fetch_model(tag,root)
    tok=Tokenizer.from_file(str(modeldir/'tokenizer.json'))
    allrows={};hashes={}
    for task in SETS:
        allrows[task],hashes[task]=inputs(root,tok,task,n+1,offset)
    opt=dict(model=MODELS[tag],n=n,offset=offset,limit=limit,width=WIDTH,threads=threads,
             torch=str(t.__version__),numpy=str(np.__version__),platform=platform.platform(),cpu=platform.processor(),
             prompt_sets=hashes,policies=POLICIES,time_limit=time_limit)
    t0=time.monotonic();lex=get_table(root)
    opt['table_size']=len(lex.rows)
    opt['table_setup_s']=time.monotonic()-t0
    gc.collect()
    print('vocabulary',len(lex.rows),'setup',round(opt['table_setup_s'],1),flush=True)
    model=Engine(modeldir,cap=448)
    print('verifier',model.l,model.width,'threads',t.get_num_threads(),flush=True)
    for task in SETS:
        p=allrows[task][0][2]
        model.prompt(p);cache=model.cache[:,:,:,:len(p)-1,:].clone()
        small=[run_one(model,p,lex,10,arm) for arm in ['reinvest','deep','single']]
        for report in small:check(report,p,lex)
        assert t.equal(cache,model.cache[:,:,:,:len(p)-1,:])
        print('warm',task,[(a['mode'],a['calls'],round(a['seconds'],3),a['sha'][:9]) for a,*_ in small],flush=True)
    opt['warm_start_s']=time.monotonic()-start

    rows=[];rng=random.Random(741258)
    # Balanced rotations. The same prefetched prompt positions are read-only for every decoder.
    order=list(POLICIES);rng.shuffle(order)
    def save(complete):
        payload=dict(meta=opt,rows=rows,complete=complete,elapsed=time.monotonic()-start)
        temp=file.with_suffix('.partial')
        temp.write_text(json.dumps(payload,allow_nan=False,sort_keys=True,separators=(',',':')));temp.replace(file)
    for rep in range(1,n+1):
        block=time.monotonic();tasks=list(SETS);rng.shuffle(tasks)
        for task in tasks:
            i,key,p=allrows[task][rep]
            gc.collect()
            pre=time.perf_counter();model.prompt(p);prompt_s=time.perf_counter()-pre
            cache=model.cache[:,:,:,:len(p)-1,:].clone()
            shift=(list(SETS).index(task)+rep)%len(order)
            arms=order[shift:]+order[:shift]
            if ((rep-1)//len(order))%2:arms.reverse()
            reports=[]
            for arm in arms:
                r=run_one(model,p,lex,limit,arm)
                assert t.equal(cache,model.cache[:,:,:,:len(p)-1,:])
                reports.append(r)
            checks=[check(z,p,lex) for z in reports]
            ref=next(z[1] for z in reports if z[0]['mode']=='deep')
            for z,c in zip(reports,checks):
                assert id(z[0])==id(c)
                if z[1]==ref:c['divergence']=None
                else:
                    c['divergence']=next((d for d,(a,b) in enumerate(zip(ref,z[1])) if a!=b),min(len(ref),len(z[1])))
                if c['mode']=='reinvest' and z[1]==ref:
                    assert c['calls']<=next(r['calls'] for r in checks if r['mode']=='deep')
            rows.append(dict(task=task,index=i,rep=rep,code=key,prompt_s=prompt_s,length=len(p),data=checks))
            save(False)
            print('trial',rep,task,'n',len(ref),'same',sum(r['divergence'] is None for r in checks),
                  'spent',round(time.monotonic()-start,1),flush=True)
        passed=time.monotonic()-start
        if rep<n and passed+max(passed-opt['warm_start_s'],.1)/rep*1.35>time_limit:
            print('budget',rep,n,round(time.monotonic()-block,1),flush=True);break
    save(rep==n);print('finished',len(rows),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':live(sys.argv[1])
