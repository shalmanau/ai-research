"""Group related runs so that they share the pip setup, with isolated model sessions."""
from pathlib import Path
from intsafe.package_cj import core,code
import hashlib,sys
def bundle(name='czmain',*tasks):
    if not tasks:tasks=['qwen','smol']
    files=core()+['factcheck/multi_worker_template.py','factcheck/multi_files.json','intsafe/micro.py',
                  'intsafe/combined.py','intsafe/causal.py','intsafe/doctor.py','intsafe/channel_audit.py',
                  'intsafe/cw_integer.cpp','intsafe/known_deberta.py','intsafe/zero_graph.py',
                  'intsafe/decoder_files.json','intsafe/decoder.py','intsafe/prefix.py']
    runner=Path('intsafe/duet.py')
    files.append(str(runner))
    code(files,"'intsafe.duet',str(out),"+','.join(repr(t) for t in tasks),name)
if __name__=='__main__':bundle(*sys.argv[1:])
