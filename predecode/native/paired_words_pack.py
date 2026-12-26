"""The fixed BJ and BL inputs. Shared immutable model; one independent job phase per task."""
from jobs import make
from pathlib import Path
import sys,json
def pack(name):
    config=json.loads(Path('reports/native/wordpath/fixed.json').read_text())
    cbt=json.loads(Path('reports/native/choice/contract.json').read_text())
    body=f'plan={config!r}\nbl={cbt!r}\n'+"""
import wordstress as w,wordvariants,prove_words,choice_bench as c
import gc,traceback
t.set_num_threads(1)
prove_words.test()
if os.getenv('CHECK_ASSEMBLY'):
    print('dual package verified')
else:
    getfiles('llama')
    failures=[]
    out=OUT/'words';out.mkdir(exist_ok=True)
    try:
        tok=w.Tokenizer.from_file(str(w.get('llama','tokenizer.json')))
        assert wordvariants.contract(tok)==plan
        tasks([lambda d:w.job(out,['lambada','lambval','books'],d,plan),
               lambda d:w.job(out,['lambtest','identical'],d,plan)])
    except Exception:
        traceback.print_exc()
        failures.append('words')
    gc.collect();t.cuda.empty_cache()
    out=OUT/'cbt';out.mkdir(exist_ok=True)
    try:tasks([lambda d:c.run(out,d,'NE',bl),lambda d:c.run(out,d,'CN',bl)])
    except Exception:
        traceback.print_exc()
        failures.append('cbt')
    print('pending',failures,flush=True)
    if failures:raise RuntimeError('See entries above')
"""
    make(name,body,'external wordsources longtexts wordvariants wordchoice wordpath wordrun wordstress prove_words single knob knob_curve choicedata choicepath choice_bench')
if __name__=='__main__':pack(sys.argv[1])
