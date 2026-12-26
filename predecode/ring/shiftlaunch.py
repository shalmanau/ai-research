if __name__=='__main__':
    t.set_num_threads(3)
    print(t.__version__,flush=True)
    cfg=dict(N=66,D=96,H=4,L=4,B=32,V=4096,steps=1200,eval=96,evalbatch=48,rate=.0025)
    jobs=['binary','four','reverse','paired','eight']
    if os.getenv('SMOKE'):
        t.set_num_threads(1)
        cfg.update(B=3,steps=2,eval=2,D=32,evalbatch=6)
        data={s:t.randint(1,cfg['V'],(5000,)) for s in ['train','test','news']}
        out=Path('cache')
    else:data=corpus(cfg['V'])
    for job in jobs:train(job,data,'cpu',cfg)
