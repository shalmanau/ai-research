import gzip
@t.inference_mode()
def specialist():
    import os
    os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
    from transformers import AutoModelForQuestionAnswering
    dev='cuda' if gpu else 'cpu'
    t.set_num_threads(2 if gpu else min(4,os.cpu_count() or 2))
    loc='distilbert';rev='dfb8fa0e03905f0b6ea92133e56b6fef138015f2'
    def dl(file):
        return fetch('distilbert/distilbert-base-uncased-distilled-squad/resolve/'+rev+'/'+file,loc+'/'+file)
    dl('config.json');w=dl('model.safetensors')
    model=AutoModelForQuestionAnswering.from_pretrained(str(w.parent),local_files_only=True).to(dev).eval()
    tok=Tokenizer.from_file(str(dl('tokenizer.json')))
    tok.enable_truncation(max_length=512,stride=128,strategy='only_second')
    print('model',digest(w),flush=True)
    for split,n in [('test',2048),('nq',1024),('nqs',1024)]:
        rows=sample(split,n if not smoke else 5)
        window=[]
        for i,row in enumerate(rows):
            enc=tok.encode(row['question'],row['context'])
            window.extend((i,part) for part in [enc]+enc.overflowing)
        best=[(-math.inf,'')]*len(rows)
        window.sort(key=lambda z:len(z[1].ids))
        t0=time.monotonic()
        for j in range(0,len(window),12):
            sub=window[j:j+12];size=max(len(z.ids) for _,z in sub)
            ids=t.tensor([z.ids+[0]*(size-len(z.ids)) for _,z in sub],device=dev)
            o=model(input_ids=ids,attention_mask=ids.ne(0).long())
            start=o.start_logits.cpu().float().numpy();end=o.end_logits.cpu().float().numpy()
            for u,(i,z) in enumerate(sub):
                at=np.where(np.array([s==1 for s in z.sequence_ids]))[0]
                if not len(at):continue
                l=start[u,at];r=end[u,at]
                vals=np.lib.stride_tricks.sliding_window_view(np.pad(r,(0,47),constant_values=-1e4),48)+l[:,None]
                a,d=divmod(int(np.argmax(vals)),48)
                score=float(vals[a,d])
                if score>best[i][0]:best[i]=(score,rows[i]['context'][z.offsets[at[a]][0]:z.offsets[at[a+d]][1]].strip())
            if j%300==0:print(split,j,len(window),round(time.monotonic()-t0,1),flush=True)
        with gzip.open(out/('db-'+split+'-extract.json.gz'),'wt') as f:json.dump([[row['id'],best[i][1],best[i][0]] for i,row in enumerate(rows)],f)
        print(split,len(rows),'done',time.monotonic()-t0,flush=True)
if __name__=='__main__':specialist()
