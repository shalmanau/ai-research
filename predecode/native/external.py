"""Public external continuation benchmarks. Read only the pinned data files."""
from texts import *
DATASETS={
 'lambada':('EleutherAI/lambada_openai','900124bf3b8235c6daf21033af9948b3f07346c4','default/test/default.parquet'),
 'hella':('Rowan/hellaswag','218ec52e09a7e7462a5400043bb9a69a41d06b76','data/validation-00000-of-00001.parquet'),
 'easy':('allenai/ai2_arc','210d026faf9955653af8916fad021475a3f00453','ARC-Easy/test-00000-of-00001.parquet'),
 'arc':('allenai/ai2_arc','210d026faf9955653af8916fad021475a3f00453','ARC-Challenge/test-00000-of-00001.parquet'),
 'human':('openai/openai_humaneval','7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544','openai_humaneval/test-00000-of-00001.parquet'),
 'mbpp':('google-research-datasets/mbpp','4bb6404fdc6cacfda99d4ac4205087b89d32030c','full/test-00000-of-00001.parquet'),
}
def getset(key):
    repo,rev,file=DATASETS[key]
    return download(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}',BASE/(key+'.parquet'))
def rows(key):
    p=getset(key)
    f=pq.ParquetFile(p)
    print(key,len(f.schema.names),f.metadata.num_rows,sha(p),flush=True)
    yield from f.read().to_pylist()
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as q:
        for i,k in zip(q.map(lambda name:next(rows(name)),DATASETS),DATASETS):
            print(k,[(f,type(a).__name__) for f,a in i.items()],flush=True)
