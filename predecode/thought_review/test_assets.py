"""Offline BT protocol checks. Read only the pinned public config, tokenizer,
safetensors header and two train sets, never tensors or the test split."""
import sys, hashlib, json, struct, math, collections
from pathlib import Path
from test_branch import packed, OLD_Q, NEW_Q
from thought.questions import QCodec, Tokenizer, select
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
hashes={
    'ouro-14/config.json':'44e42ec2ed97f49f20f87985688b6e1be9dd61bbfe9f8a349daac192126e2c55',
    'ouro-14/tokenizer_config.json':'e41eafc6bf7269d6f90f2531124949073a57965f5f0765238a744c1c528e2448',
    'ouro-14/tokenizer.json':'fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d',
    'arc-train.parquet':'e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb',
    'gsm-train.parquet':'ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d'
}
def model_header(folder):
    cfg=json.loads((folder/'config.json').read_text())
    assert cfg['model_type']=='ouro' and cfg['hidden_act']=='silu'
    assert cfg['layer_types']==['full_attention']*24 and cfg['total_ut_steps']==4
    assert (cfg['num_attention_heads'],cfg['num_key_value_heads'],cfg['head_dim'])==(16,16,128)
    assert (cfg['rope_theta'],cfg['rms_norm_eps'],cfg['early_exit_threshold'])==(1e6,1e-6,1.)
    assert (cfg['hidden_size'],cfg['intermediate_size'],cfg['vocab_size'])==(2048,5632,49152)
    names={'model.embed_tokens.weight':[49152,2048],'lm_head.weight':[49152,2048],
           'model.early_exit_gate.bias':[1],'model.early_exit_gate.weight':[1,2048],
           'model.norm.weight':[2048]}
    for i in range(24):
        prefix=f'model.layers.{i}.'
        for n in ('input_layernorm','input_layernorm_2','post_attention_layernorm','post_attention_layernorm_2'):
            names[prefix+n+'.weight']=[2048]
        for n in 'qkvo':
            names[prefix+'self_attn.'+n+'_proj.weight']=[2048,2048]
        for n in ('gate','up','down'):
            names[prefix+'mlp.'+n+'_proj.weight']=[2048,5632] if n=='down' else [5632,2048]
    path=folder/'model.safetensors'
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        assert n==31080
        hdr=json.loads(f.read(n))
    assert {k:h['shape'] for k,h in hdr.items()}==names
    assert {h['dtype'] for h in hdr.values()}=={'BF16'}
    assert sum(math.prod(shape)*2 for shape in names.values())+n+8==path.stat().st_size
    print('Header:',len(hdr),'tensors,',sum(math.prod(v) for v in names.values()),'parameters, native BF16, shapes valid')
def parser(tk):
    direct=packed('btdirect',OLD_Q,True)
    replay=packed('btreplay',OLD_Q,True)
    pilot=packed('btpilot',NEW_Q,True)
    for s,target in [('1\n}','1'),('2\\frac{1}{3}}',''),('3\\text{kg}}',''),('12,34}',''),
                     ('-32,046.50}','-32046.50'),('+9 }','+9'),('7<|im_end|>',''),('1,2}',''),
                     ('88} more','88'),('7.5}','7.5'),('4/8}',''),('2 + 5}',''),('42','')]:
        ids=tk.encode(s)
        ids=(ids+[2]*12)[:12]
        a=direct(tk,ids);b=pilot(tk,ids)
        assert replay(tk,ids)==a
        assert b==tk.number(ids)==(target,12,int(bool(target))), (s,a,b)
        if s=='1\n}':
            assert ids[:3]==[33,198,109] and a==('1',2,1) and direct(tk,ids[:2])==('1',2,0)
        print(f'{s!r}: v1/v2={a} v3={b}')
def prompts(root,tk,d):
    # Compare against a literal transcription of the reviewed single-user
    # template. No third-party template or downloaded Python code is run.
    source=pq.read_table(root/f'{d}-train.parquet',use_threads=False).to_pylist()
    rows=select(root,d,'train',0,528)
    assert len(rows)==len(set(r['sha'] for r in rows))==528
    expected=sorted(range(len(source)),key=lambda i:hashlib.sha256(f'bt/2626/{d}/train/{i}'.encode()).digest())
    assert [r['id'] for r in rows]==expected[:528]
    stats=collections.Counter()
    lengths=[]
    for row in rows:
        rec=source[row['id']]
        if d=='arc':
            opts=rec['choices']
            letter='ABCDE'[:len(opts['text'])]
            task=rec['question']+''.join(f'\n{a}. {b}' for a,b in zip(letter,opts['text']))
            task+='\nPut the letter of the correct option in \\boxed{} at the end.'
            assert opts['label'][letter.index(row['label'])]==rec['answerKey']
            assert tk.encode(row['label'])==[tk.abc[letter.index(row['label'])]]
        else:
            task=rec['question']+'\nPut only the final numerical answer in \\boxed{} at the end.'
            label=rec['answer'].split('####')[-1].strip().replace(',','')
            assert label==row['label']
            assert tk.number((tk.encode(label+'}')+[2]*12)[:12])==(label,12,1)
        prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n'
        prompt+='<|im_start|>user\n'+task+'<|im_end|>\n<|im_start|>assistant\n<think>\n'
        assert prompt==row['prompt']
        tokens=tk.encode(prompt)
        assert tokens[:1]==[1] and tokens[-2:]==[3,198]
        assert [x for x in tokens if x<=4]==[1,2,1,2,1,3]
        stats[len(row['choices'])]+=1
        lengths.append(len(tokens))
    print(d,'train 128 pilot + 384 calibration + 16 isolated diagnostic, hashes unique, lengths',
          min(lengths),max(lengths),'choice counts',dict(stats),
          'pilot folds',sorted(collections.Counter(int(r['sha'][:8],16)%4 for r in rows[:128]).items()))
def main(root):
    for name,value in hashes.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value,name
    folder=root/'ouro-14'
    model_header(folder)
    cfg=json.loads((folder/'tokenizer_config.json').read_text())
    assert hashlib.sha256(cfg['chat_template'].encode()).hexdigest()=='e3578d45da91b4a0515c7654f13ee92380bf835b04c30135543de3dddb817cfc'
    tk=QCodec(Tokenizer.from_file(str(folder/'tokenizer.json')))
    assert tk.suffix==[4,198,198,76,4810,277,107]
    assert len(tk.neutral)==21 and len(tk.challenge)==24
    assert tk.abc==[49,50,51,52,53] and tk.digits==[*range(32,42),29]
    print('Pinned tokenizer: verified suffix/neutral/challenge lengths = 7/21/24; single letters and digits')
    parser(tk)
    for d in ('arc','gsm'):prompts(root,tk,d)
if __name__=='__main__':main(Path(sys.argv[1] if len(sys.argv)>1 else '/dev/shm/bt'))
