"""Cross-model private CPU scripts. Autonomous and noisy selectors, plus a matched grid baseline."""
from jobs import make
import sys
def pack(name,section):
    assert section in ['top','rest','extra','all','prime','late']
    body="""import multi_eval,gc
os.environ['PURGE_TEMP']='1'
if os.getenv('CHECK_ASSEMBLY'):
    print('pack OK',gc.collect(),flush=True)
else:
    t.set_num_threads(3)
    tags="""+{'prime':"multi_eval.MAIN[:5]",'late':"multi_eval.MAIN[6:]+['lee','lee4']",'top':"['2x10']+multi_eval.MAIN[:5]",'rest':"multi_eval.MAIN[5:]+['lee','lee4']",
        'extra':"multi_eval.OTHERS",'all':"['2x10']+multi_eval.MAIN+['lee','lee4']+multi_eval.OTHERS"}[section]+"""
    failed=[]
    for field in tags:
        try:
            multi_eval.run(OUT,[field],dev='cuda:0' if ng else 'cpu')
        except Exception as e:
            import traceback,gc
            print('FAIL',field,type(e).__name__,flush=True)
            traceback.print_exc()
            failed.append(field)
        gc.collect()
    print('unfinished',failed,flush=True)
    (OUT/'unfinished.json').write_text(__import__('json').dumps(failed))
"""
    make(name,body,'basepins family lee traverse rates scheduler_controls multidial multi_eval')
if __name__=='__main__':pack(*sys.argv[1:])
