"""Assemble the private CPU replications with no user files or keys."""
import sys
from intsafe.package_cj import code
def build(name,*tasks):
    files=['intsafe/'+p for p in ('decoder_files.json','decoder.py','prefix.py','after_reject.py','ragged.py','da_check.py','db_suite.py','decoder_staged.py','dc_exact.py')]
    if 'factor' in tasks:files+=['factcheck/cpu_factor.py']
    code(files,"'intsafe.db_suite',str(out),"+','.join(repr(t) for t in tasks),name)
if __name__=='__main__':build(*sys.argv[1:])
