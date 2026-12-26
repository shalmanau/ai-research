def sq(split='train'):
    return pq.read_table(fetch('datasets/rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/'+split+'-00000-of-00001.parquet',split+'.parquet')).to_pylist()
def sample(split,n):
    if split in ('learn','dev'):
        rows=sq()
        # Stable, article-disjoint development split within official training set.
        rows=[r for r in rows if (int(hashlib.sha256(r['title'].encode()).hexdigest(),16)%10==0)==(split=='dev')]
    elif split=='test':rows=sq('validation')
    elif split.startswith('x-'):
        lang=split[2:]
        rows=pq.read_table(fetch('datasets/google/xquad/resolve/51adfef1c1287aab1d2d91b5bead9bcfb9c68583/xquad.'+lang+'/validation-00000-of-00001.parquet',split+'.parquet')).to_pylist()
    else:return extra(split,n)
    rows=sorted(rows,key=lambda x:hashlib.sha256(('bridge041'+str(x['id'])).encode()).digest())
    return rows[:n]
