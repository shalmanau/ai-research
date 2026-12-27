from intsafe.package_cj import core,code
import sys
def package(job='cvzero'):
    files=core()+['factcheck/multi_worker_template.py','factcheck/multi_files.json','intsafe/micro.py',
                  'intsafe/combined.py','intsafe/doctor.py','intsafe/zero_graph.py']
    code(files,"'intsafe.zero_graph',str(out)",job)
if __name__=='__main__':package(*sys.argv[1:])
