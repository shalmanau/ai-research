"""Independently execute the two DeBERTa tasks omitted by the generic scanner."""
from intsafe.package_cj import core,code
def package():
    files=core()+['factcheck/multi_worker_template.py','factcheck/multi_files.json','intsafe/micro.py',
                  'intsafe/combined.py','intsafe/causal.py','intsafe/doctor.py','intsafe/channel_audit.py',
                  'intsafe/cw_integer.cpp','intsafe/known_deberta.py','intsafe/zero_graph.py']
    code(files,"'intsafe.known_deberta',str(out)",'cwfix')
if __name__=='__main__':package()
