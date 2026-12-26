"""Verify isolated command-line decoding against stored full-vocabulary logits and an actual patched copy."""
from single_weight import *
from knob_file import patch
import gc,csv
def test():
    t.set_num_threads(1)
    prompts=json.load(open('demo/original/observations.json'))['sentences']
    comparisons=[]
    m=Decoder(DEFAULT)
    saved={}
    for ix,j in enumerate([0,3,12,22]):
        prompt=prompts[j]['prompt']
        for k,it,weight in [(8,0,ORIGINAL),(8,1,-24.),(8,2,-19.375),(10,0,ORIGINAL)]:
            if k==10:kind='full'
            elif it==0:kind='raw'
            else:kind='edit'
            row,v=generate(m,prompt,kind,k,weight,4 if it==1 else 1)
            assert m.initial==float(m.w[KEY][ROW,COL])==ORIGINAL
            if it==1:saved[j]=(row,v)
            ref=t.as_tensor(np.load(f'cache/weight/full-{it}-{k}.npy')[ix])
            err=float((ref-v).norm()/ref.norm())
            assert err<1.e-4 and row['first'][0]['id']==int(ref.argmax()) and len(v)==128256
            comparisons.append(dict(prompt_index=j,K=k,weight=weight,mode=kind,top=int(ref.argmax()),relative=err,cache=row['cache_bytes']))
        print('matches',j,max(q['relative'] for q in comparisons),flush=True)
    del m;gc.collect()
    preset=json.load(open('reports/native/knob-extra/plan.json'))['grid-24.0']
    with tempfile.TemporaryDirectory(dir='cache') as folder:
        tmp=Path(folder)/'copy.safetensors'
        info=patch(DEFAULT/'model.safetensors',preset,tmp)
        assert info['edited_sha256']==EDIT_HASH
        m2=Decoder(DEFAULT,edited=tmp)
        for j,(orig,v) in saved.items():
            row,z=generate(m2,prompts[j]['prompt'],'file',8,-24.,4)
            assert t.equal(z,v) and row['ids']==orig['ids'] and row['first']==orig['first']
            print('disk equals RAM',j,row['ids'],flush=True)
        del m2;gc.collect()
    with Path('results/cli-verify.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=comparisons[0]);w.writeheader();w.writerows(comparisons)
if __name__=='__main__':test()
