"""Application logic assembled in report/peers.py with original model choice pins."""
PEERS={
 'smol':(7,[3318,4689,5048,743,7,2462,448,1408],[4873,4723,466,1081,7,1961,1770,262],16),
 'qwen':(1243,[1243,5072,1618,1757,3196,4571,4338,4862],[1243,3301,4313,1908,1508,3758,4877,2486],8)
}
def replay():
    from tokenizers import Tokenizer
    parser=argparse.ArgumentParser(description='Does changing seven other requests change this answer?')
    parser.add_argument('--model',choices=['smol','qwen'],default='smol')
    parser.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'ghost-int8')
    parser.add_argument('--offline',action='store_true',help='check local files only')
    parser.add_argument('--repair',action='store_true',help='build and test the per-request version')
    parser.add_argument('--fast',action='store_true',help='per-client scales, keep the shared LM head. Use with --repair or --write-batch.')
    parser.add_argument('--check',action='store_true',help='require an observed difference and, with repair, exact restoration')
    parser.add_argument('--write-batch',type=Path,help='write new graph, fixed batch size 8, no overwrite')
    parser.add_argument('--prompt',help='replace selected text with the first 32 tokens of your own text')
    args=parser.parse_args()
    if args.fast and not (args.repair or args.write_batch):parser.error('--fast requires --repair or --write-batch')
    tag=args.model;root=args.cache
    if args.write_batch and args.write_batch.exists():raise FileExistsError(args.write_batch)
    doc,l,r,limit=PEERS[tag];j=l.index(doc)
    assert r.index(doc)==j and set(l)&set(r)=={doc}
    manifest=CATALOG[tag];files=manifest['files']
    def fetch(k):return retrieve(files[k],root/(tag+'-'+k.split('/')[-1]),args.offline)
    print(manifest['model'],rt.__version__,'CPUExecutionProvider, one thread, greedy')
    tok=Tokenizer.from_file(str(fetch('tokenizer.json')))
    cfg=json.loads(fetch('config.json').read_text())
    import pyarrow.parquet as pq
    p=retrieve(CATALOG['data'],root/'lambada.parquet',args.offline)
    data=pq.ParquetFile(p).read(columns=['text'],use_threads=False).column('text')
    prefix={i:tok.encode(data[i].as_py(),add_special_tokens=False).ids[:32] for i in set(l+r)}
    if args.prompt is not None:
        prefix[doc]=tok.encode(args.prompt,add_special_tokens=False).ids[:32]
        if len(prefix[doc])<32:parser.error('Please provide at least 32 tokens.')
    assert all(len(s)==32 for s in prefix.values())
    path=fetch('onnx/model_int8.onnx')
    print('model SHA-256 verified',files['onnx/model_int8.onnx'][-1])
    print('slot',j+1,'batches',l,r)
    base=session(str(path),True,1)
    def feed(net,indices,ix):
        row=generate(net,cfg,tok,[(i,prefix[i]) for i in indices],limit)['docs'][ix]
        assert row['document']==doc
        return row
    def text(row):return tok.decode(row['words'][:row['stop']],skip_special_tokens=True)
    ref=feed(base,[doc],0)
    print('isolated:',repr(text(ref)),flush=True)
    def test(name,model,corrected=False):
        a,b=[feed(model,z,j) for z in [l,r]]
        assert a['ids_digest']==b['ids_digest']==ref['ids_digest']
        print(name,'A:',repr(text(a)))
        print(name,'B:',repr(text(b)))
        print('same visible words',a['visible']==b['visible'],'| same complete logit and cache traces as isolated:',
              [all(y[k]==ref[k] for k in ('words','logits','kv')) for y in [a,b]],flush=True)
        if args.check:
            if corrected and args.fast:
                assert a==b,'not independent of peer group on this machine'
                print('Fast mode tests peer invariance only. No bitwise guarantee against batch size one.')
            elif corrected:assert a==b==ref,'not bit-identical on this machine'
            else:assert a['visible']!=b['visible'],'this run did not reproduce a visible difference'
    test('stock',base)
    if args.repair or args.write_batch:
        graph,meta=clients(path.read_bytes(),8)
        if args.fast:graph=cross(graph,False)
        print('per-request graph SHA-256',sha(graph),'shared MatMulInteger',meta['matmuls'],flush=True)
        if args.repair:test('local scales' if args.fast else 'repaired',session(graph,True,1),True)
        if args.write_batch:
            with args.write_batch.open('xb') as f:f.write(graph)
            print('wrote',args.write_batch)
if __name__=='__main__':replay()
