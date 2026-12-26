"""Larger public models, immutable safetensors only. Multi-GPU used only for the 8B verifier."""
from guard.hardware import MODELS,receive,Tokenizer,t
import os,json,gc,sys,traceback,tempfile
from pathlib import Path
ADDITIONAL={
 'l':('HuggingFaceTB/SmolLM2-1.7B-Instruct','31b70e2e869a7173562077fd711b654946d38674','f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8'),
 'u':('Qwen/Qwen2.5-1.5B-Instruct','989aa7980e4cf806f80c7fef2b1adb7bc71aa306','dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'),
 'h':('Qwen/Qwen3-8B','b968826d9c46dd6066d109eabc6255188de91218',[
    '31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f',
    '5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282',
    'c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836',
    'b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a',
    '20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff']),
 'f':('Qwen/Qwen3-4B','1cfa9a7208912126459214e8b04321603b3df60c',[
    '328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223',
    '6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5',
    'e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1'])}
MODELS.update(ADDITIONAL)
def multi(tag,threads,device,dtype):
    from guard import hardware as hw
    if isinstance(MODELS[tag][2],str):return hw.load(tag,threads,device,dtype)
    from transformers import AutoModelForCausalLM
    name,rev,checks=MODELS[tag];n=len(checks)
    if tag=='h' and t.cuda.device_count()<2:raise RuntimeError('8B needs two GPUs')
    root=Path(os.environ['CB_CACHE'])/name.split('/')[-1]
    url='https://huggingface.co/'+name+'/resolve/'+rev+'/'
    for key in ('config.json','model.safetensors.index.json','tokenizer.json'):
        receive(url+key,root/key,'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4' if key=='tokenizer.json' else None)
    names=[f'model-{k+1:05d}-of-{n:05d}.safetensors' for k in range(n)]
    idx=json.loads((root/'model.safetensors.index.json').read_text())
    assert sorted(set(idx['weight_map'].values()))==names
    for key,d in zip(names,checks):receive(url+key,root/key,d)
    mapping={'':0}
    if tag=='h':
        depth=json.loads((root/'config.json').read_text())['num_hidden_layers']
        mapping={'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':1,'lm_head':0,
                 **{f'model.layers.{i}':int(i>=depth//2) for i in range(depth)}}
    m=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,use_safetensors=True,
          dtype=getattr(t,dtype),attn_implementation='sdpa',trust_remote_code=False,device_map=mapping).eval()
    m.generation_config.do_sample=False
    for a in ('top_p','temperature','top_k'):setattr(m.generation_config,a,None)
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    print('loaded',name,'device_count',t.cuda.device_count(),'map',mapping,flush=True)
    return m,tok

def bigger(out,root):
    from guard import replicate
    assert t.cuda.is_available()
    replicate.load=multi
    print('gpu',t.cuda.device_count(),t.cuda.get_device_name(0),flush=True)
    info={}
    for tag in ('u','h','l','f'):
        if tag=='f' and info.get('h')=='ok':continue
        try:
            with tempfile.TemporaryDirectory(dir=root) as folder:
                os.environ['CB_CACHE']=folder
                replicate.main(tag,out,'cuda',3800,2,'gpu')
                info[tag]='ok'
        except Exception as e:
            traceback.print_exc(limit=5)
            info[tag]=type(e).__name__
        gc.collect();t.cuda.empty_cache()
        (out/'cb-gpu-status.json').write_text(json.dumps(info))
    return info
