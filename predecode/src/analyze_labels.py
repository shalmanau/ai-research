from runs.corpus import sample
from collections import Counter
import hashlib,csv
def check():
    table=[]
    for split,n in [('learn',4096),('dev',600),('test',2048),('nq',1024),('nqs',1024),('sber',1024)]+[('x-'+k,512) for k in ['ru','es','de','ar','zh']]:
        rows=sample(split,n)
        q=[(' '.join(r['question'].casefold().split())) for r in rows]
        literal=sum(any(a in r['context'] for a in r['answers']['text']) for r in rows)
        first=sum(r['context'][r['answers']['answer_start'][0]:][:len(r['answers']['text'][0])]==r['answers']['text'][0] and r['answers']['answer_start'][0]>=0 for r in rows)
        record=dict(split=split,n=len(rows),unique_ids=len({r['id'] for r in rows}),unique_questions=len(set(q)),unique_contexts=len({r['context'] for r in rows}),first_pos_exact=first,any_literal=literal,order_sha=hashlib.sha256('\n'.join(str(r['id']) for r in rows).encode()).hexdigest())
        if split=='learn':training=set(r['title'] for r in rows)
        if split in ['dev','test']:assert training.isdisjoint(r['title'] for r in rows)
        table.append(record);print(record,flush=True)
    with open('results/corpus.csv','w') as f:
        csvw=csv.DictWriter(f,fieldnames=list(table[0]));csvw.writeheader();csvw.writerows(table)
if __name__=='__main__':check()
