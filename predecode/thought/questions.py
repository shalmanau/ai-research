"""Fixed prompt, labels excluded from inference. Only indices, hashes, numeric predictions exported."""
import re
from collections import Counter
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from thought.assets import dataset_file,DS,file_sha
from pathlib import Path
import numpy as np
import hashlib

def sign(text):
    return hashlib.sha256(text.encode()).hexdigest()

def select(root,domain,split='train',start=0,n=None):
    f=dataset_file(root,domain,split)
    rows=pq.read_table(f).to_pylist()
    order=sorted(range(len(rows)),key=lambda i:sign('bt/2626/%s/%s/%d'%(domain,split,i)))
    seq=[]
    for i in order[slice(start,None if n is None else start+n)]:
        row=rows[i]
        if domain=='arc':
            ch=row['choices']
            letter='ABCDE'[:len(ch['text'])]
            assert len(letter)==len(ch['text'])
            body=row['question']+'\n'+'\n'.join(x+'. '+q for x,q in zip(letter,ch['text']))
            lab=letter[list(ch['label']).index(row['answerKey'])]
            task=body+'\nPut the letter of the correct option in \\boxed{} at the end.'
        else:
            assert domain in ('gsm','svamp')
            body=(row['question'] if domain=='gsm' else row['Body'].strip()+' '+row['Question'].strip())
            lab=row['answer'].rsplit('####',1)[-1].replace(',','').strip() if domain=='gsm' else str(row['Answer'])
            task=body+'\nPut only the final numerical answer in \\boxed{} at the end.'
            letter=''
        prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+task+'<|im_end|>\n<|im_start|>assistant\n<think>\n'
        seq.append(dict(id=i,sha=sign(' '.join(body.casefold().split())),prompt=prompt,label=lab,
                        choices=letter,domain=domain,split=split))
    return seq

class QCodec:
    def __init__(self,tk):
        self.tk=tk
        self.suffix=self.encode('</think>\n\n\\boxed{')
        self.challenge=self.encode('Wait, I think my previous reasoning was incorrect. Let me reconsider the answer.\n</think>\n\n\\boxed{')
        self.neutral=self.encode('Wait, let me summarize the reasoning and provide my final answer.\n</think>\n\n\\boxed{')
        self.abc=self.single('ABCDE')
        self.digits=self.single('0123456789-')
        assert self.encode('<think>')==[3] and self.encode('</think>')==[4]
    def single(self,s):
        ids=[self.encode(x) for x in s]
        assert all(len(z)==1 for z in ids)
        return [v[0] for v in ids]
    def encode(self,q):return self.tk.encode(q,add_special_tokens=False).ids
    def number(self,ids):
        text=self.tk.decode(ids,skip_special_tokens=False)
        m=re.match(r'^\s*([-+]?[0-9][0-9,]*(?:\.\d+)?)\s*(?=[}\\$<> \n])',text)
        if m is None:return '',len(ids),0
        value=m.group(1).replace(',','')
        cost=len(ids)
        for k in range(1,len(ids)+1):
            if len(self.tk.decode(ids[:k],skip_special_tokens=False))>m.end(1):
                cost=k;break
        return value,cost,int('}' in text[:m.end(1)+2])
def report_assets(folder,mf):
    tk=QCodec(Tokenizer.from_file(str(mf/'tokenizer.json')))
    for d in ['gsm','arc']:
        rows=select(folder,d,'train',0,512)
        lengths=np.array([len(tk.encode(z['prompt'])) for z in rows])
        print(d,Counter(len(z['choices']) for z in rows),np.quantile(lengths,[0,.1,.25,.5,.75,.9,.95,1]),len(set(r['sha'] for r in rows)))
    print('suffix',tk.suffix,len(tk.challenge),len(tk.neutral))
