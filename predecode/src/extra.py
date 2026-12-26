def extra(split,n):
    if split.startswith('nq'):
        rows=pq.read_table(fetch('datasets/pminervini/NQ-Swap/resolve/3801dbf037c6f58b0e79246f2a8073ebe5656dad/data/dev-00000-of-00001.parquet','nq.parquet')).to_pylist()
        out=[]
        k={'nq':'org','nqs':'sub'}[split]
        for j,r in enumerate(rows):
            ctx=r[k+'_context'];aa=r[k+'_answer']
            out.append(dict(id='n'+str(j),context=ctx,question=r['question'],answers=dict(text=aa,answer_start=[ctx.find(a) for a in aa])))
    elif split=='sber':
        out=pq.read_table(fetch('datasets/kuznetsoffandrey/sberquad/resolve/deb870ee29b280657470f2c3851e9b23899fdbc3/sberquad/validation-00000-of-00001.parquet','sber.parquet')).to_pylist()
    else: raise KeyError(split)
    return sorted(out,key=lambda x:hashlib.sha256(('bridge041'+str(x['id'])).encode()).digest())[:n]
