from thought.trial import *
from thought.questions import *
@t.inference_mode()
def smoke(tiny=True,task='arc',count=2):
    root=Path('/dev/shm/bt')
    folder=root/'ouro-14'
    t0=time.monotonic()
    tk=QCodec(Tokenizer.from_file(str(folder/'tokenizer.json')))
    m=Weights(None) if tiny else Weights(folder,'cpu',t.bfloat16)
    rows=select(root,task,'train',600,count)
    for r in rows:r['tokens']=tk.encode(r['prompt'])
    if tiny:
        for r in rows:r['tokens']=[1]+[z%m.V for z in r['tokens'][1:12]]
        tk.suffix=[4,5,6];tk.neutral=[6,7,8];tk.challenge=[12,13,14]
    cap=(3,4,8) if tiny else (48,120,192)
    s=Store(m,len(rows),max(len(z['tokens']) for z in rows)+max(cap)+28)
    dec=Decode(s,False)
    print('ready',tiny,'batch',s.B,'load',round(time.monotonic()-t0,1),[len(r['tokens']) for r in rows],flush=True)
    records,meters=runpack(s,dec,tk,[r['tokens'] for r in rows],[r['choices'] for r in rows],task,
                         caps=cap,verify=True,record=True)
    print(meters,flush=True)
    for r,data in zip(rows,records):
        print(r['id'],r['label'],[(k,w['answer'],w['used'],w['format']) for k,w in data.items()])
    if tiny:
        fresh=Store(m,len(rows),s.C)
        alternative,_=runpack(fresh,Decode(fresh),tk,[r['tokens'] for r in rows],[r['choices'] for r in rows],task,
                         caps=(max(cap),),arms=[],verify=False,record=False)
        for a,b in zip(records,alternative):
            assert a['8']['path']==b['8']['path'] and a['8']['answer']==b['8']['answer']
            assert a['8']['branches']['plain']['log']==b['8']['branches']['plain']['log']
        print('continuation exactly matches non-intervened generation')
    else:
        Path('logs/bt-smoke-'+task+'.json').write_text(json.dumps(records,allow_nan=False))
if __name__=='__main__':
    smoke(True,'arc',3);smoke(True,'gsm',2)
    if len(sys.argv)>1:smoke(False,sys.argv[1],int(sys.argv[2]))
