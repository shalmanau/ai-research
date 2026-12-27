"""Independent static checks plus optional whole-graph read-back on the released MiniLM fixture."""
from intsafe.doctor import inspect_model,exclusive,probe,o,H,A,I,np,sha,Path
import tempfile,sys,json
def test():
    # One shared initializer, unused-at-inference offsets, a declared input and a public graph output.
    rng=np.random.default_rng(411382)
    tests=0
    for k in (1,2,7,8,113,128):
        for n in (1,5,16):
            for supplied in (False,True):
                for nonzero in (False,True):
                    w=rng.integers(-128,128,(k,n),dtype='i1')
                    x=H.make_tensor_value_info('x',I.UINT8,[None,k])
                    out=[H.make_tensor_value_info(tag,I.INT32,[None,n]) for tag in ('y','z')]
                    a=[A.from_array(w,'w'),A.from_array(np.uint8(119),'az'),A.from_array(np.int8(nonzero),'bz')]
                    args=['x','w']+(['az','bz'] if supplied else [])
                    ops=[H.make_node('MatMulInteger',args,[tag]) for tag in ('y','z')]
                    net=H.make_model(H.make_graph(ops,'roundtrip',[x],out,initializer=a),ir_version=9,
                                     opset_imports=[H.make_opsetid('',17)])
                    blob=net.SerializeToString();info,nothing=inspect_model(blob)
                    assert nothing is None
                    if supplied and nonzero:
                        assert info['eligible']==0
                        try:inspect_model(blob,True)
                        except ValueError:pass
                        else:raise AssertionError
                        continue
                    assert info['eligible']==2
                    count=sum(1 for j in range(0,k-1,2) for l in range(n) if abs(int(w[j,l])+int(w[j+1,l]))>128)
                    assert info['unsafe_pairs']==2*count
                    after,data=inspect_model(blob,True)
                    assert after['verified_coefficients']==2*w.size
                    model=o.load_model_from_string(data)
                    table={t.name:A.to_array(t) for t in model.graph.initializer}
                    for q in model.graph.node:
                        assert len(q.input)==4 and table[q.input[1]].dtype==np.uint8
                        assert np.array_equal(table[q.input[1]].astype(int)-table[q.input[3]].astype(int),w)
                    assert inspect_model(data)[0]['eligible']==0
                    tests+=1
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'product'
        exclusive(path,b'keep this')
        try:exclusive(path,b'second')
        except FileExistsError:pass
        else:raise AssertionError
        assert path.read_bytes()==b'keep this'
    print('shared constants and offset tests',tests,'plus 18 exclusions and existing output refused')
def mini(file):
    # Only for a locally produced, pinned file. It is not executed until its hash matches.
    from intsafe.transfer import batch,encode,session,public_file
    import gzip
    blob=Path(file).read_bytes()
    meta=json.loads(Path('results/doctor-amd.json').read_text())['model']
    assert sha(blob)==meta['output_sha256'] and sha(public_file('s8'))==meta['source_sha256']
    ref=json.load(gzip.open('data/cglocal/cg-amd.json.gz'))
    q,info=encode();assert [t['idx'] for t in q]==ref['metadata']['ids']
    model=session(blob)
    z=np.concatenate([model.run(None,batch(q[i:i+6]))[0] for i in range(0,len(q),6)])
    y=np.asarray(ref['runs']['flag']['logits'],np.float32)
    assert np.array_equal(z,y)
    print('SHA validated MiniLM',len(q),'exact logits',z.size,'coefficient count',meta['verified_coefficients'])
if __name__=='__main__':
    test()
    if len(sys.argv)>1:mini(sys.argv[1])
