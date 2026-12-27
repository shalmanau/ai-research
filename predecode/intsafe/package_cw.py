from intsafe.package_cj import core,code
import sys
def package(job='cwscan',*names):
    files=core()+['factcheck/multi_worker_template.py','factcheck/multi_files.json','intsafe/micro.py',
                  'intsafe/combined.py','intsafe/causal.py','intsafe/doctor.py','intsafe/channel_audit.py','intsafe/cw_integer.cpp']
    code(files,"'intsafe.channel_audit',str(out)"+''.join(','+repr(name) for name in names),job)
if __name__=='__main__':package(*sys.argv[1:])
