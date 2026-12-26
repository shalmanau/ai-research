"""An isolated script for all balanced name/role prompts. No test corpora in the archive."""
import sys
from jobs import make
def pack(name):
    make(name,"""import binding
if os.getenv('CHECK_ASSEMBLY'):
    print('pack OK',flush=True)
    t.set_num_threads(1)
    if os.getenv('FULL_CHECK'):binding.run(OUT,'cpu',quick=True)
else:
    t.set_num_threads(3)
    binding.run(OUT,'cuda:0' if ng else 'cpu')
""",'single knob knob_batch knob_model knob_curve binding')
if __name__=='__main__':pack(sys.argv[1])
