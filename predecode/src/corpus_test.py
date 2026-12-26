from runs.corpus import *
tok=Tokenizer.from_file('cache/Qwen2.5-0.5B-Instruct/tokenizer.json')
for split in ('nq','nqs','sber','x-ru','x-de','x-es','x-zh','x-ar','x-hi','test','x-en'):
    rows=sample(split,5000)
    print(split,len(rows),rows[0]['id'],rows[0]['question'],rows[0]['answers'])
    sizes=[len(x.ids) for x in tok.encode_batch([r['context'] for r in rows])]
    print(np.percentile(sizes,[0,50,95,100]))
