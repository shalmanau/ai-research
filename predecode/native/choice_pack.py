from jobs import make
import sys,ast,json
from pathlib import Path
def pack(name):
    plan_file=Path('reports/native/choice/contract.json')
    if not plan_file.exists():
        plan_file.parent.mkdir(parents=True,exist_ok=True)
        lines=Path('logs/bl-contract').read_text().splitlines()
        plan={s.split(' ',1)[0]:ast.literal_eval(s.split(' ',1)[1]) for s in lines if s.startswith(('NE {','CN {','ioi {'))}
        assert set(plan)=={'NE','CN','ioi'}
        plan_file.write_text(json.dumps(plan,indent=2))
    plan=json.loads(plan_file.read_text())
    assert plan['NE']['count']==plan['CN']['count']==2500
    body=f'plan={plan!r}\n'+"""
import choice_bench as c
t.set_num_threads(1)
if os.getenv('CHECK_ASSEMBLY'):
    print('CBT pack OK',flush=True)
else:
    getfiles('llama')
    tasks([lambda d:c.run(OUT,d,'NE',plan),lambda d:c.run(OUT,d,'CN',plan)])
"""
    make(name,body,'single knob knob_curve choicedata choicepath choice_bench')
if __name__=='__main__':pack(sys.argv[1])
