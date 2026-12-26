"""One-file private Kaggle job. CPU self-test: python visiongrid.py --smoke
No account, local project imports or raw OCR strings in the outputs.
"""
from pathlib import Path
import csv, gc, hashlib, importlib.metadata, io, json, math, os, re, shutil
import subprocess, sys, tempfile, time, unicodedata, traceback
from dataclasses import dataclass
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS',
            'OMP_THREAD_LIMIT','NUMEXPR_MAX_THREADS','ARROW_NUM_THREADS'):
    os.environ[key]='1'
os.environ.update(TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_TELEMETRY='1',
                  TRANSFORMERS_NO_ADVISORY_WARNINGS='1', USE_TF='0', USE_FLAX='0')
START=time.monotonic()
SMOKE='--smoke' in sys.argv
OUT=Path.cwd()
CACHE=(OUT/'cache') if SMOKE else Path(tempfile.mkdtemp(prefix='vgrid-'))
CACHE.mkdir(exist_ok=True)
os.environ.update(HF_HOME=str(CACHE/'hf'),TMPDIR=str(CACHE))
import requests, numpy as np
from PIL import Image, ImageOps
import pyarrow as pa, pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

SROIE='datasets/jsdnrs/ICDAR2019-SROIE/resolve/bffe40c26759f3376ec2b3ae9031dbba54cd587c/'
JP='datasets/IngCrowd/japanese-receipts-detailed/resolve/206a9e77bfcd516a1d35933e5c3c87adf762a484/'
PARQUET={'train':(318620215,'b18c16b4d8481e5e4537a1700e4616907fe4acd92d6362a7e430b0e866213887'),
         'test':(191045976,'04f8f31b45944cc6e6459a7a95c851a721fc93ffec0a5c29ece9ded734a684c2')}
MODELS={
 'q3':('Qwen/Qwen3-VL-2B-Instruct','89644892e4d85e24eaac8bacfd4f463576704203',16,
       [('model.safetensors',4255140312,'7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0')]),
 'q25':('Qwen/Qwen2.5-VL-3B-Instruct','66285546d2b821cf421d4f5eb2576359d3770cd3',14,
       [('model-00001-of-00002.safetensors',3982649232,'41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8'),
        ('model-00002-of-00002.safetensors',3526688744,'365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4')])}
WIDTH,HEIGHT=448,224
PROMPT='Read the rightmost printed number. Reply with that number only, preserving all digits and decimal separators.'
PHASES=('zero','minus1','plus1','minus2','plus2')
DISP=dict(zip(PHASES,(0,-1,1,-2,2)))
PLAN={'version':'grid-v1','models':MODELS,'prompt':PROMPT,'canvas':[WIDTH,HEIGHT],
      'pilot_docs':64,'amounts_per_doc':2,'h':17,'scale_low':25,'scale_high':11,
      'primary':'NFKC digits exact, no edit tolerance, punctuation secondary',
      'go':'Qwen3 inside minus split >= .05 AND Qwen2.5 inside minus split > 0',
      'retest':'one unused cohort if Qwen3 centered accuracy <.20 or >.95',
      'heldout':'SROIE official test; Japanese tax, subtotal, total, payment, change',
      'fixed':'best of pilot y=0,+/-p,+/-2p and two x probes on pilot winner',
      'practical':'edge rule minus pilot-best fixed >=.03 and paired lower CI > 0, same sign in Japan',
      'budget':'pilot after first load 2700s, job incl downloads 21000s'}
INFO={'status':'initialized','plan':PLAN,'audit':{},'summaries':{},'checks':{},'timing':{}}
LOG=[]
START_PILOT=None
TIMER='setup'
def emit(*args):
    print(round(time.monotonic()-START,1),*args,flush=True)
def digest(x):
    return hashlib.sha256(x if isinstance(x,bytes) else str(x).encode()).hexdigest()
def filehash(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as stream:
        for b in iter(lambda:stream.read(2**20),b''): h.update(b)
    return h.hexdigest()
def save():
    INFO['runtime_s']=round(time.monotonic()-START,2)
    prefix='smoke_' if SMOKE else 'grid_'
    f=OUT/(prefix+'result.json')
    z=f.with_suffix('.tmp')
    z.write_text(json.dumps(INFO,indent=2,sort_keys=True,ensure_ascii=False))
    z.replace(f)
    if LOG:
        f=OUT/(prefix+'audit.csv')
        z=f.with_suffix('.tmp')
        with z.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=LOG[0])
            writer.writeheader()
            writer.writerows(LOG)
        z.replace(f)
class Limit(Exception): pass
def limit():
    if time.monotonic()-START>21000: raise Limit('job_time')
    if TIMER=='pilot' and START_PILOT and time.monotonic()-START_PILOT>2700:
        raise Limit('pilot_time')
def fetch(url,local,size=None,sha=None):
    """Use public immutable HF revisions. Resume interrupted large files if supported."""
    dst=CACHE/local
    dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.exists() and (size is None or dst.stat().st_size==size) and (not sha or filehash(dst)==sha):
        return dst
    part=dst.with_suffix(dst.suffix+'.part')
    for attempt in range(5):
        limit()
        try:
            n=part.stat().st_size if part.exists() and size and part.stat().st_size<size else 0
            headers={'Range':'bytes=%d-'%n} if n else {}
            with requests.get('https://huggingface.co/'+url,headers=headers,stream=True,timeout=(15,100)) as response:
                response.raise_for_status()
                if response.status_code==206:
                    assert response.headers['Content-Range'].startswith('bytes %d-'%n)
                else: n=0
                with part.open('ab' if n else 'wb') as stream:
                    for b in response.iter_content(2**20):
                        limit()
                        stream.write(b)
                        if size and stream.tell()>size: raise ValueError('oversize')
            if size and part.stat().st_size!=size: raise ValueError('wrong size')
            if sha and filehash(part)!=sha: raise ValueError('checksum')
            part.replace(dst)
            return dst
        except Limit: raise
        except Exception as e:
            emit('fetch retry',dst.name if 'jpg' not in dst.name else 'image',type(e).__name__)
            if attempt==4: raise RuntimeError('download_failed_'+dst.suffix) from None
            time.sleep(2**attempt)
def install(folder,*spec):
    if SMOKE: raise RuntimeError('smoke does not install packages')
    p=CACHE/folder
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-cache-dir',
                    '--no-deps','--quiet','--target',str(p),*spec],timeout=300,check=True)
    sys.path.insert(0,str(p))
def deps():
    global torch,tf
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(701441)
    if not SMOKE and not torch.cuda.is_available(): raise RuntimeError('GPU_required')
    if not SMOKE:
        try: matched=importlib.metadata.version('transformers')=='4.57.6'
        except importlib.metadata.PackageNotFoundError: matched=False
        if not matched:
            try: install('lib','transformers==4.57.6','tokenizers==0.22.1',
                         'huggingface_hub==0.36.0','safetensors==0.6.2')
            except Exception:
                emit('pinned installation unavailable; trying installed libraries')
    import transformers as tf
    iu=tf.utils.import_utils
    for lib in ('torchvision','librosa','sklearn','torchaudio'):
        if hasattr(iu,'_'+lib+'_available'): setattr(iu,'_'+lib+'_available',False)
    tf.logging.set_verbosity_error()
    INFO['deps']={'torch':str(torch.__version__),'transformers':tf.__version__,
                  'numpy':np.__version__,'pyarrow':pa.__version__,
                  'device':'CPU smoke, tiny random models' if SMOKE else torch.cuda.get_device_name(0)}
    emit(INFO['deps'])
def digits(s):
    return re.sub('[^0-9]','',unicodedata.normalize('NFKC',str(s)))
def exact(s):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',str(s))).replace(',','.')
def amount(s):
    return re.fullmatch(r'\d{1,5}[.,]\d{2}',s) is not None
@dataclass
class Example:
    doc:str
    idx:int
    image:object
    label:str
    group:str
def stream(split,skip=0,count=None):
    """Return original GT crops, no transcript or selection info in the image."""
    assert not (SMOKE and split!='train')
    path=fetch(SROIE+'data/'+split+'-00000-of-00001.parquet',split+'.parquet',*PARQUET[split])
    p=pq.ParquetFile(path)
    meta=p.read(columns=['key','entities','words','bboxes','image_size'],use_threads=False).to_pylist()
    chosen=[]
    for i,r in enumerate(meta):
        doc=digest('vgrid01/'+r['key'])
        candidates=[]
        w,h=r['image_size']['width'],r['image_size']['height']
        for k,(label,b) in enumerate(zip(r['words'],r['bboxes'])):
            label=label.strip()
            if not amount(label): continue
            x,y,X,Y=b
            if not (0<=x<X<=w and 0<=y<Y<=h and Y-y>=9 and 1.15<(X-x)/(Y-y)<6.7):continue
            candidates.append((digest(doc+'#'+str(k)),k,b,label))
        unique={}
        for _,k,b,label in sorted(candidates):unique.setdefault(digits(label),(k,b,label))
        fields=list(unique.values())[:2]
        if len(fields)==2 or (fields and split!='train'):
            group=digest(re.sub(r'\W','',''.join(r['entities'].get('company') or '').upper()) or doc)[:16]
            chosen.append((doc,i,fields,group))
    chosen=sorted(chosen)[skip:skip+count if count else None]
    ids={i:(doc,k,g) for doc,i,k,g in chosen}
    idx=0
    out=[]
    for rg in range(p.num_row_groups):
        n=p.metadata.row_group(rg).num_rows
        use=sorted(i for i in ids if idx<=i<idx+n)
        if use:
            images=p.read_row_group(rg,columns=['image'],use_threads=False)['image']
            for i in use:
                doc,fields,g=ids[i]
                with Image.open(io.BytesIO(images[i-idx].as_py()['bytes'])) as im:
                    for k,b,label in fields:
                        out.append(Example(doc[:16],k,im.crop(b).convert('RGB'),label,g))
            del images
        idx+=n
    out.sort(key=lambda e:(e.doc,e.idx))
    if split=='train' and count: assert len(out)==2*count
    INFO['audit'][f'{split}_{skip}']={'available_docs':len(meta),'eligible_selected_docs':len(ids),'examples':len(out),
            'crop_manifest':digest(''.join(f'{r.doc}/{r.idx}/{digest(r.image.tobytes())}' for r in out))}
    return out

def japanese():
    assert not SMOKE
    rows=json.loads(fetch(JP+'annotations.json','jp.json').read_text())
    out=[]
    for i,r in enumerate(rows):
        limit()
        path=r['data']['image'].lstrip('./')
        assert re.fullmatch(r'images/[A-Za-z0-9_-]+\.jpg',path)
        rr=r['annotations'][0]['result']
        txt={t['id']:t['value']['text'][0] for t in rr if t['type']=='textarea' and t['value'].get('text')}
        choices=[]
        for k,t in enumerate(rr):
            if t['type']!='rectanglelabels':continue
            v=t['value']
            if v['rectanglelabels'][0] not in ('total','tax','subtotal','payment','change','taxable_amount'):continue
            tr=unicodedata.normalize('NFKC',txt.get(t['id'],'')).strip()
            if '\n' in tr:continue
            match=re.search(r'([0-9][0-9,]*[0-9])\s*(?:円)?\s*$',tr)
            if not match or not 3<=len(digits(match[1]))<=7:continue
            if abs((v.get('rotation',0)+180)%360-180)>12:continue
            choices.append((digest('jp'+str(i)+'/'+str(k)),k,t,match[1]))
        if not choices:continue
        with Image.open(fetch(JP+path,'jp/'+str(i)+'.jpg')) as im:
            doc=digest('jp'+str(i))[:16]
            used=set()
            for _,k,t,ref in sorted(choices):
                if digits(ref) in used:continue
                v=t['value']
                assert im.size==(t['original_width'],t['original_height'])
                x,y=v['x']*im.width/100,v['y']*im.height/100
                w,h=v['width']*im.width/100,v['height']*im.height/100
                if h<9 or not 1.15<w/h<25:continue
                degrees=(v.get('rotation',0)+180)%360-180
                theta=math.radians(degrees)
                u,z=math.cos(theta),math.sin(theta)
                crop=im.convert('RGB').transform((round(w),round(h)),Image.Transform.AFFINE,
                    (u,-z,x,z,u,y),resample=Image.Resampling.BICUBIC,fillcolor=(255,255,255))
                out.append(Example(doc,k,crop,ref,doc))
                used.add(digits(ref))
                if len(used)==2:break
    INFO['audit']['jp']={'available_docs':len(rows),'eligible_selected_docs':len({e.doc for e in out}),
        'examples':len(out),'crop_manifest':digest(''.join(f'{r.doc}/{r.idx}/{digest(r.image.tobytes())}' for r in out))}
    return out

def resize(image,h):
    scale=min(h/image.height,(WIDTH-80)/image.width)
    return image.resize((max(2,round(image.width*scale)),max(2,round(image.height*scale))),Image.Resampling.LANCZOS)
def choose(image,p):
    """Choose one shift without OCR, labels or model queries. Target weak ink on merger boundaries."""
    a=np.asarray(image.convert('L'),dtype=float)
    strength=np.maximum(0,np.percentile(a,88)-a)
    def shift(v,n,mid):
        weights=np.pad(v,(1,1))
        boundary=(weights[:-1]+weights[1:])*.5
        off=mid-n//2
        def penalty(d):
            ix=np.arange((-off-d)%(2*p),n+1,2*p)
            return (float(boundary[ix].sum()),abs(d),d)
        return min(range(-p,p+1),key=penalty)
    return shift(strength.sum(0),image.width,WIDTH//2),shift(strength.sum(1),image.height,HEIGHT//2)
def paint(im,delta):
    dx,dy=delta
    x,y=WIDTH//2-im.width//2+dx,HEIGHT//2-im.height//2+dy
    assert min(x,y)>=0 and x+im.width<=WIDTH and y+im.height<=HEIGHT
    result=Image.new('RGB',(WIDTH,HEIGHT),'white')
    result.paste(im,(x,y))
    return result
def offset(name,p,im,doc,k,win=(0,0)):
    if name in DISP:return (0,DISP[name]*p)
    if name=='best':return win
    if name=='edge':return choose(im,p)
    if name=='wrong':return choose(im,14 if p==16 else 16)
    if name=='zoom':return (0,0)
    if name=='random':
        h=int(digest('shift'+doc+'/'+str(k)),16)
        return (h%(2*p)-p,h//(2*p)%(2*p)-p)
    if name in ('xleft','xright'):return (-p//2 if name=='xleft' else p//2,win[1])
    raise ValueError(name)

def modelpath(tag):
    name,rev,p,weights=MODELS[tag]
    base=name+'/resolve/'+rev+'/'
    files=['config.json','preprocessor_config.json','tokenizer_config.json','tokenizer.json','chat_template.json']
    if not SMOKE:
        if len(weights)>1:files.append('model.safetensors.index.json')
        for f,size,sha in weights:
            emit('fetching weights',tag,f)
            fetch(base+f,name+'/'+f,size,sha)
    for f in files:fetch(base+f,name+'/'+f)
    return CACHE/name
def toy_model(path,tag,model_cls):
    """Architectural plumbing check only. No pretrained tensors or accuracy estimates."""
    cfg=tf.AutoConfig.from_pretrained(path,local_files_only=True)
    t,v=cfg.text_config,cfg.vision_config
    t.hidden_size=128
    t.intermediate_size=160
    t.num_hidden_layers=1
    t.num_attention_heads=t.num_key_value_heads=1
    t.head_dim=128
    t.layer_types=['full_attention']
    v.hidden_size=32
    v.num_heads=2
    v.out_hidden_size=128
    v.intermediate_size=64
    v.depth=3
    if tag=='q3':v.deepstack_visual_indexes=[0,1,2]
    else:v.fullatt_block_indexes=[1]
    return model_cls(cfg).float().eval()

def translate_hidden(x,dy,dx):
    # Qwen3 temporary layout: (image, merged_y, merged_x, sub_y, sub_x, channel).
    h,w=HEIGHT//16,WIDTH//16
    assert x.ndim==2 and len(x)%(h*w)==0
    z=x.reshape(-1,h//2,w//2,2,2,x.shape[-1]).transpose(2,3).reshape(-1,h,w,x.shape[-1])
    z=torch.roll(z,(dy,dx),(1,2))
    return z.reshape(-1,h//2,2,w//2,2,x.shape[-1]).transpose(2,3).reshape_as(x)
class Reader:
    def __init__(self,tag):
        self.tag=tag
        self.p=p=MODELS[tag][2]
        self.h=HEIGHT//p
        self.w=WIDTH//p
        self.dev='cpu' if SMOKE else 'cuda:0'
        self.bs=2 if SMOKE else (10 if tag=='q3' else 6)
        self.dtype=torch.float32 if SMOKE else torch.float16
        path=modelpath(tag)
        self.tok=tf.AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.cfg=json.loads((path/'preprocessor_config.json').read_text())
        assert (self.cfg['merge_size'],self.cfg['patch_size'],self.cfg['temporal_patch_size'])==(2,p,2)
        self.proc=tf.Qwen2VLImageProcessor(patch_size=p,merge_size=2,temporal_patch_size=2,
                                   image_mean=self.cfg['image_mean'],image_std=self.cfg['image_std'])
        model_cls=tf.Qwen3VLForConditionalGeneration if tag=='q3' else tf.Qwen2_5_VLForConditionalGeneration
        with torch.inference_mode():
            if SMOKE:self.net=toy_model(path,tag,model_cls)
            else:
                self.net=model_cls.from_pretrained(path,dtype=self.dtype,local_files_only=True,
                                 attn_implementation='sdpa',use_safetensors=True).eval().to(self.dev)
        self.visual=self.net.model.visual
        self.shift=(0,0)
        self.hookcalls=0
        if tag=='q3':
            def move(module,inputs):
                if self.shift==(0,0):return
                self.hookcalls+=1
                return (translate_hidden(inputs[0],*self.shift),)+inputs[1:]
            paths=[self.visual.merger,*self.visual.deepstack_merger_list]
            assert len(paths)==4
            self.handles=[mod.register_forward_pre_hook(move) for mod in paths]
        msg='<|vision_start|><|image_pad|><|vision_end|>'+PROMPT
        text=self.tok.apply_chat_template([{'role':'user','content':msg}],tokenize=False,add_generation_prompt=True)
        count=self.h*self.w//4
        text=text.replace('<|image_pad|>','<|image_pad|>'*count)
        ids=self.tok(text,add_special_tokens=False,return_tensors='pt').input_ids
        assert int((ids==self.net.config.image_token_id).sum())==count
        assert count==(98 if p==16 else 128)
        self.ids=ids.to(self.dev)
        INFO['checks'][tag]={'visual_tokens':count,'input_ids_sha256':digest(ids.numpy().tobytes()),
            'prompt_tokens':int(ids.shape[1]),'model_params':sum(v.numel() for v in self.net.parameters())}
        self.validated=False
        emit('loaded',tag,INFO['checks'][tag])
    def pixels(self,images):
        p,h,w=self.p,self.h,self.w
        a=np.stack([np.asarray(x) for x in images],axis=0).astype(np.float32)
        assert a.shape==(len(images),HEIGHT,WIDTH,3)
        a=(a/255.-np.array(self.cfg['image_mean'],dtype='f'))/np.array(self.cfg['image_std'],dtype='f')
        a=a.reshape(len(images),h//2,2,p,w//2,2,p,3).transpose(0,1,4,2,5,7,3,6)
        a=np.repeat(a[...,None,:,:],2,axis=-3).reshape(-1,6*p*p)
        if not self.validated:
            off=self.proc(images=images[:1],return_tensors='np',do_resize=False)
            diff=float(np.abs(off.pixel_values-a[:h*w]).max())
            assert off.image_grid_thw.tolist()==[[1,h,w]] and diff<2e-6,(off.image_grid_thw,diff)
            INFO['checks'][self.tag]['processor_max_abs_diff']=diff
            self.validated=True
        return torch.from_numpy(a).to(self.dev,dtype=self.dtype)
    def predict(self,images,shift=(0,0)):
        """The only inputs available to inference are RGB canvases and the intervention."""
        with torch.inference_mode():
            n=len(images)
            grid=torch.tensor([[1,self.h,self.w]]*n,device=self.dev,dtype=torch.long)
            ids=self.ids.repeat(n,1)
            self.shift=shift
            before=self.hookcalls
            px=self.pixels(images)
            seq=self.net.generate(input_ids=ids,attention_mask=torch.ones_like(ids),pixel_values=px,
                image_grid_thw=grid,max_new_tokens=2 if SMOKE else 14,pad_token_id=151643,
                eos_token_id=[151645,151643],use_cache=True,do_sample=False,
                return_dict_in_generate=True,output_logits=True)
            if shift!=(0,0):assert self.hookcalls-before==4
            self.shift=(0,0)
            logits=torch.stack(seq.logits,dim=1)
            if not torch.isfinite(logits).all().item():raise FloatingPointError('nonfinite logits')
            tokens=seq.sequences[:,ids.size(1):]
            valid=(tokens!=151643)&(tokens!=151645)
            confident=logits.float().log_softmax(-1).gather(-1,tokens[...,None]).squeeze(-1)
            probs=((confident*valid).sum(1)/valid.sum(1).clamp(min=1)).exp().cpu().tolist()
            text=self.tok.batch_decode(tokens.cpu(),skip_special_tokens=True)
            return list(zip(text,probs))
    def batch(self,images,shift=(0,0)):
        retry=None
        try:return self.predict(images,shift)
        except torch.cuda.OutOfMemoryError:
            if len(images)==1:raise
            retry='smaller'
        except FloatingPointError:
            if SMOKE or next(self.visual.parameters()).dtype==torch.float32:raise
            retry='vision32'
        gc.collect()
        torch.cuda.empty_cache()
        if retry=='smaller':
            self.bs=max(1,len(images)//2)
            emit(self.tag,'retry with batch',self.bs)
            return self.batch(images[:self.bs],shift)+self.batch(images[self.bs:],shift)
        emit(self.tag,'nonfinite logits, using FP32 visual encoder')
        INFO['checks'][self.tag]['fp32_vision_fallback']=True
        with torch.inference_mode():self.visual.float()
        return self.batch(images,shift)
    def close(self):
        for h in getattr(self,'handles',[]):h.remove()
        del self.net,self.visual
        gc.collect()
        if not SMOKE:torch.cuda.empty_cache()

def score(source,tag,r,method,dx,dy,shift,out,prob,h):
    ref,guess=digits(r.label),digits(out)
    ok=int(ref==guess)
    LOG.append(dict(source=source,model=tag,document=r.doc,merchant=r.group,box=r.idx,method=method,
        dx=dx,dy=dy,hidden_y=shift[0],hidden_x=shift[1],crop_h=h,n_digits=len(ref),n_pred=len(guess),
        digits_correct=ok,printed_correct=int(exact(out)==exact(r.label)),confidence=round(prob,5)))
    return ok
def evaluate(reader,items,source,names,h,win=(0,0),shift=(0,0)):
    """Generate blind, then compare to the private in-memory key."""
    prepared=[resize(x.image,h) for x in items]
    records=[]
    t0=time.monotonic()
    keys=[(i,m) for i in range(len(items)) for m in names]
    # Hash order decouples batch membership and paired condition, including the final short batch.
    keys.sort(key=lambda t:digest(str(t[0])+'|'+t[1]))
    while len(records)<len(keys):
        limit()
        payload=[]
        images=[]
        for i,m in keys[len(records):len(records)+reader.bs]:
            e=items[i]
            im=resize(e.image,84) if m=='zoom' else prepared[i]
            dx,dy=offset(m,reader.p,im,e.doc,e.idx,win)
            images.append(paint(im,(dx,dy)))
            payload.append((i,m,dx,dy,im.height))
        guessed=reader.batch(images,shift)
        assert len(guessed)==len(payload)
        records.extend(zip(payload,guessed))
        if len(records)>=32 and 'first32' not in INFO['timing'].setdefault(reader.tag,{}):
            INFO['timing'][reader.tag]['first32']={'n':len(records),'elapsed':time.monotonic()-t0}
            emit(reader.tag,'first batches',INFO['timing'][reader.tag]['first32'])
        if len(records)%500<len(images):emit(source,reader.tag,len(records),'of',len(keys))
    elapsed=time.monotonic()-t0
    INFO['timing'][reader.tag]=INFO['timing'].get(reader.tag,{})
    INFO['timing'][reader.tag].setdefault('runs',[]).append({'set':source,'n':len(records),
                            'elapsed':round(elapsed,3),'throughput':round(len(records)/max(.001,elapsed),2)})
    ans={m:np.zeros(len(items),dtype=float) for m in names}
    for (i,m,dx,dy,height),(guess,confidence) in records:
        ans[m][i]=score(source,reader.tag,items[i],m,dx,dy,shift,guess,confidence,height)
    save()
    return ans
def paired(items,delta,groups=False):
    """Equal weight to each receipt. Optional merchant-cluster bootstrap weighted by document count."""
    assert len(items)==len(delta)
    docs={}
    cluster={}
    for e,d in zip(items,delta):
        docs.setdefault(e.doc,[]).append(d)
        cluster[e.doc]=e.group if groups else e.doc
    totals={}
    for k,v in docs.items():totals.setdefault(cluster[k],[]).append(float(np.mean(v)))
    sums=np.array([sum(v) for v in totals.values()])
    n=np.array([len(v) for v in totals.values()])
    rng=np.random.default_rng(180763)
    boot=[]
    for _ in range(20):
        draws=rng.integers(len(n),size=(100,len(n)))
        boot.append(sums[draws].sum(1)/n[draws].sum(1))
    low,high=np.quantile(np.concatenate(boot),[.025,.975])
    return {'diff':float(sums.sum()/n.sum()),'lo':float(low),'hi':float(high),
            'n_clusters':len(n),'n_docs':len(docs),'n_crops':len(items)}
def effect(ans,tag):
    """Positive for the hypothesized direction, never adjusted to observed sign."""
    x=ans['zero']-(ans['minus1']+ans['plus1'])/2
    return x if tag=='q3' else -x
def summary(source,tag,items,ans):
    stats={'accuracy':{k:float(v.mean()) for k,v in ans.items()}}
    if 'minus1' in ans:
        stats['inside_minus_split']=paired(items,effect(ans,tag))
        stats['merchant_clustered']=paired(items,effect(ans,tag),True)
        stats['sign_as_predicted']=stats['inside_minus_split']['diff']>0
    if 'plus2' in ans:
        stats['zero_minus_two']=paired(items,ans['zero']-(ans['plus2']+ans['minus2'])/2)
        stats['two_minus_one']=paired(items,
            ((ans['minus2']+ans['plus2'])-(ans['minus1']+ans['plus1']))/2*(1 if tag=='q3' else -1))
    if 'edge' in ans:
        for alt in ('zero','best','random','wrong','zoom','pp','tesseract'):
            if alt in ans:stats['edge_vs_'+alt]=paired(items,ans['edge']-ans[alt])
    INFO['summaries'][source+'/'+tag]=stats
    emit(source,tag,'n',len(items),'accuracy',{k:round(v,4) for k,v in stats['accuracy'].items()},
         stats.get('inside_minus_split'))
    save()
    return stats
def fixed(reader,items,source,ans,h):
    pick=max(PHASES,key=lambda m:float(ans[m].mean()))
    shift=(0,reader.p*DISP[pick])
    add=evaluate(reader,items,source,('xleft','xright'),h,win=shift)
    ans.update(add)
    winner=max((pick,'xleft','xright'),key=lambda m:float(ans[m].mean()))
    dx=0 if winner==pick else reader.p//2*(-1 if winner=='xleft' else 1)
    return (dx,shift[1])

class PaddleOCR:
    def __init__(self):
        try:import onnxruntime as ort
        except ImportError:
            install('ocr','onnxruntime>=1.20,<2','flatbuffers','coloredlogs','humanfriendly')
            import onnxruntime as ort
        import yaml
        base='PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b/'
        path=fetch(base+'inference.onnx','rec.onnx',7848423,'b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f')
        config=yaml.safe_load(fetch(base+'inference.yml','rec.yml').read_text())
        self.abc=['']+config['PostProcess']['character_dict']+[' ']
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
        self.key=self.net.get_inputs()[0].name
        INFO['deps']['onnxruntime']=ort.__version__
    def predict(self,images):
        x=np.zeros((len(images),3,48,320),dtype='f')
        for k,r in enumerate(images):
            w=min(320,math.ceil(r.width/r.height*48))
            im=r.resize((w,48),Image.Resampling.BILINEAR)
            x[k,:,:,:w]=np.asarray(im,dtype='f')[:,:,::-1].transpose(2,0,1)/127.5-1
        pred=self.net.run(None,{self.key:x})[0]
        assert pred.shape[-1] in (len(self.abc),len(self.abc)-1)
        result=[]
        for y in pred.argmax(-1):
            result.append(''.join(self.abc[int(j)] for i,j in enumerate(y) if j and (not i or j!=y[i-1])))
        return result

def conventional(items,source,h):
    def tess(im):
        data=io.BytesIO()
        ImageOps.expand(resize(im,64),border=12,fill='white').save(data,format='PNG')
        out=subprocess.run(['tesseract','stdin','stdout','--psm','7','-l','eng','-c',
                     'tessedit_char_whitelist=0123456789.,'],input=data.getvalue(),capture_output=True,timeout=10)
        out.check_returncode()
        return out.stdout.decode(errors='ignore').strip()
    if not SMOKE or (CACHE/'rec.onnx').exists():
        try:pp=PaddleOCR()
        except Exception as e:
            INFO['checks']['pp_failed']=type(e).__name__
            emit('PP-OCR failed',type(e).__name__)
            pp=None
    else:pp=None
    scores={}
    for name in (['pp'] if pp else [])+(['tesseract'] if shutil.which('tesseract') else []):
        try:
            for variant in ('matched','native'):
                if name=='tesseract' and variant=='native':continue
                key=name if variant=='matched' else name+'_native'
                preds=[]
                for b in range(0,len(items),8):
                    limit()
                    ims=[resize(e.image,h) if variant=='matched' else e.image for e in items[b:b+8]]
                    if name=='pp':preds.extend(pp.predict(ims))
                    else:preds.extend(tess(im) for im in ims)
                assert len(preds)==len(items)
                scores[key]=np.array([score(source,name,e,key,0,0,(0,0),pred,-1,h if variant=='matched' else e.image.height)
                         for e,pred in zip(items,preds)],dtype=float)
        except Limit:raise
        except Exception as e:
            INFO['checks'][name+'_failed']=type(e).__name__
            emit('OCR failed',name,type(e).__name__)
    if not scores:INFO['checks']['missing_ocr']=True
    summary(source,'ocr',items,scores)
    return scores

def control(reader,items,h,normal):
    effects={}
    for axis,dy,dx in (('up1',-1,0),('down1',1,0),('up2',-2,0),('down2',2,0),('left',0,-1),('right',0,1)):
        cond=evaluate(reader,items,'hook_'+axis,PHASES[:3],h,shift=(dy,dx))
        effects[axis]=effect(cond,'q3')
    ref=effect(normal,'q3')[:len(items)]
    deltas={'unmodified':ref,'one':(effects['up1']+effects['down1'])/2,
            'two':(effects['up2']+effects['down2'])/2,'horizontal':(effects['left']+effects['right'])/2}
    res={k:paired(items,v) for k,v in deltas.items()}
    res['one_minus_two']=paired(items,deltas['one']-deltas['two'])
    res['predicted_pattern']=bool(res['unmodified']['diff']>0 and res['one']['hi']<0
             and res['two']['diff']>0 and res['horizontal']['diff']>0)
    INFO['summaries']['intervention']=res
    INFO['checks']['hook_calls']=reader.hookcalls
    save()

def smoke():
    data=stream('train',0,64)
    assert len({e.doc for e in data})==64
    INFO['checks']['smoke_only']=True
    INFO['checks']['random_network_results_not_evidence']=True
    tests=data[:2]
    # Check canvas roundtrip for every field and all intervention phases.
    checks=0
    for e in data:
        im=resize(e.image,17)
        for p in (16,14):
            for m in PHASES+('edge','wrong','random'):
                dx,dy=offset(m,p,im,e.doc,e.idx)
                view=paint(im,(dx,dy))
                x=WIDTH//2-im.width//2+dx
                y=HEIGHT//2-im.height//2+dy
                assert view.crop((x,y,x+im.width,y+im.height)).tobytes()==im.tobytes()
                checks+=1
    INFO['checks']['lossless_crop_roundtrips']=checks
    # Trace the pre-merge indexing including two independent images.
    z=torch.arange(2*14*28).reshape(2,14,28,1)
    def pack(a):return a.reshape(2,7,2,14,2,1).transpose(2,3).reshape(-1,1)
    for dy,dx in [(1,0),(-1,0),(2,0),(0,1),(0,-1)]:
        assert torch.equal(translate_hidden(pack(z),dy,dx),pack(torch.roll(z,(dy,dx),(1,2))))
    INFO['checks']['shift_roundtrip']=True
    for tag in MODELS:
        r=Reader(tag)
        ans=evaluate(r,tests,'toy',PHASES,17)
        win=fixed(r,tests,'toy',ans,17)
        evaluate(r,tests,'toy',('edge','best','random','wrong','zoom'),17,win=win)
        if tag=='q3':
            control(r,tests,17,ans)
            assert INFO['checks']['hook_calls']==72
        r.close()
    # Do not let generated gibberish masquerade as an empirical score.
    LOG.clear()
    INFO['summaries'].clear()
    conventional(data,'train_ocr',17)
    INFO['status']='smoke_passed'
    save()

def run():
    global TIMER,START_PILOT
    h=17
    data=stream('train',0,64)
    reader=Reader('q3')
    TIMER='pilot'
    START_PILOT=time.monotonic()
    stage='pilot17'
    a=evaluate(reader,data,stage,PHASES,h)
    if a['zero'].mean()<.2 or a['zero'].mean()>.95:
        summary(stage,'q3',data,a)
        h=25 if a['zero'].mean()<.2 else 11
        stage='pilot'+str(h)
        data=stream('train',64,64)
        a=evaluate(reader,data,stage,PHASES,h)
    win={'q3':fixed(reader,data,stage,a,h)}
    summary(stage,'q3',data,a)
    reader.close()
    del reader
    INFO['status']='q3_pilot_done'
    save()
    # Always measure both families, even if the primary pilot misses the threshold.
    reader=Reader('q25')
    b=evaluate(reader,data,stage,PHASES,h)
    win['q25']=fixed(reader,data,stage,b,h)
    summary(stage,'q25',data,b)
    go=bool(effect(a,'q3').mean()>=.05 and effect(b,'q25').mean()>0)
    INFO['chosen']={'h':h,'fixed':win,'go':go,'stage':stage,
       'q3':float(effect(a,'q3').mean()),'q25':float(effect(b,'q25').mean())}
    TIMER='confirmation' if go else 'stop'
    INFO['status']='pilot_go' if go else 'no_go'
    save()
    emit('PILOT DECISION',INFO['chosen'])
    ocr=conventional(data,stage,h)
    # A direct zoom and a one-pass heuristic serve as reference points even on a null pilot.
    b.update(evaluate(reader,data,stage,('zoom','edge','wrong','random'),h))
    b['best']=next(b[m] for m in (*PHASES,'xleft','xright')
             if tuple(offset(m,14,None,None,None,win['q25']))==tuple(win['q25']))
    summary(stage,'q25',data,{**b,**ocr})
    if not go:
        reader.close()
        INFO['decision']='Stop. Do not query either holdout. Pivot to an independent question.'
        save()
        return
    # A decision is sealed before either test source is read. No choices depend on test metrics.
    INFO['commitment']=digest(json.dumps([PLAN,INFO['chosen'],INFO['script_sha256']],sort_keys=True))
    save()
    test=stream('test')
    assert set(e.doc for e in test).isdisjoint(e.doc for e in data)
    try:jp=japanese()
    except Limit:raise
    except Exception as e:
        INFO['checks']['external_failure']=type(e).__name__
        emit('external source failed',type(e).__name__)
        jp=[]
    sets={'test':test}
    if jp:sets['jp']=jp
    baselines={name:conventional(group,name,h) for name,group in sets.items()}
    for tag in ('q25','q3'):
        if tag=='q3':reader=Reader(tag)
        for source,items in sets.items():
            ans=evaluate(reader,items,source,PHASES+('best','edge','wrong','random','zoom'),h,win[tag])
            summary(source,tag,items,{**ans,**baselines[source]})
            if source=='test':normal=ans
        if tag=='q3':
            subset=sorted(set(e.doc for e in test))[:64]
            control(reader,[e for e in test if e.doc in subset],h,normal)
        reader.close()
        del reader
    ss=INFO['summaries']
    def check(tag):
        s=ss['test/'+tag]
        edge=s['edge_vs_best']
        transfer=ss.get('jp/'+tag,{})
        return {'phase_sroie':s['inside_minus_split']['lo']>0 and s['two_minus_one']['diff']>0,
                'phase_jp':bool(transfer and transfer['inside_minus_split']['diff']>0),
                'practical':bool(edge['diff']>=.03 and edge['lo']>0 and transfer and transfer['edge_vs_best']['diff']>0),
                'beats_zoom':s['edge_vs_zoom']['lo']>0,
                'beats_specialist':bool('edge_vs_pp' in s and s['edge_vs_pp']['lo']>0)}
    INFO['decision']={t:check(t) for t in MODELS}
    INFO['status']='complete' if jp else 'partial_external_failure'
    save()

def main():
    INFO['script_sha256']=filehash(__file__)
    INFO['plan_sha256']=digest(json.dumps(PLAN,sort_keys=True))
    emit('preregistered',INFO['plan_sha256'])
    save()
    try:
        deps()
        if SMOKE:smoke()
        else:run()
    except Limit as e:
        INFO['status']='budget_stop_'+str(e)
    except Exception as e:
        INFO['status']='failed'
        INFO['failure']={'type':type(e).__name__,
             'frames':[(Path(t.filename).name,t.lineno,t.name) for t in traceback.extract_tb(e.__traceback__)[-10:]]}
        emit(INFO['failure'])
        if SMOKE:raise
        # Preserve partial measurements on Kaggle without printing any row, image, URL or model text.
    finally:
        if not SMOKE and 'torch' in globals() and torch.cuda.is_available():
            INFO['peak_reserved_GB']=torch.cuda.max_memory_reserved()/1e9
        save()
        emit('end',INFO['status'])
if __name__=='__main__':main()
