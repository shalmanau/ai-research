"""Generate within-language features independently. Alignment never sees feature dimensions."""
from pathlib import Path
import time,os,json,gzip,sys
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
from transformers import AutoModel,AutoTokenizer
import torch as t, numpy as np
t.set_num_threads(1)
models={'en':'all-MiniLM-L6-v2','ru':'rubert-tiny2','zh-CN':'bge-small-zh-v1.5','multi':'multilingual-e5-small'}
@t.inference_mode()
def run(modelname,lan,task,split,idx,file):
    short=models[modelname]
    start=time.monotonic()
    tk=AutoTokenizer.from_pretrained('cache/'+short,local_files_only=True)
    m=AutoModel.from_pretrained('cache/'+short,local_files_only=True).eval()
    print(short,'loaded',flush=True)
    for lang in lan:
        if task=='massive':
            rows=[json.loads(line) for line in gzip.open('dissent/data/massive-'+lang+'-'+split+'.json.gz')]
            texts=[r['text'] for r in rows]
            ids=[str(r['id']) for r in rows]
        else:
            rows=[json.loads(line) for line in gzip.open('dissent/data/tat.'+lang+'.gz')]
            texts=[r['sentence2' if modelname=='en' else 'sentence1'].strip() for r in rows]
            ids=[str(i) for i in range(len(rows))]
        if idx is not None:
            ind=np.random.default_rng(8329).permutation(len(rows))[:idx]
            texts=[texts[i] for i in ind];ids=[ids[i] for i in ind]
        if modelname=='multi':texts=['query: '+s for s in texts]
        order=np.argsort([len(s) for s in texts]);h=[]
        for i in range(0,len(order),64):
            batch=tk([texts[j] for j in order[i:i+64]],padding=True,truncation=True,max_length=512,return_tensors='pt')
            out=m(**batch).last_hidden_state
            mask=batch['attention_mask'].unsqueeze(-1).float()
            mean=(out*mask).sum(1)/mask.sum(1)
            h.append(t.stack([out[:,0],mean],1))
        v=t.cat(h)[np.argsort(order)]
        dest='cache/'+file+'_'+modelname+'_'+lang+'_'+task+'_'+split+'.npz'
        np.savez(dest,ids=ids,vec=t.nn.functional.normalize(v,dim=2).numpy())
        print(dest,tuple(v.shape),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    args=sys.argv[1:]
    for key in args[1].split(','):
        run(key,[key] if key!='multi' else ['en','ru','zh-CN','de','es','ar'],'massive',args[0],int(args[2]),'embed')
