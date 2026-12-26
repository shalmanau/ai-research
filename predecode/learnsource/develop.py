"""The fixed development set is the only one available in this entry point."""
from terminal_eval import *
def pilot_arms():
    a=lambda kind,weight=.5,suffix='',n=512: Arm(kind=kind,exposures=n,strength=weight,trial=suffix)
    return [a('base'),a('clean'),a('clean',n=1024),a('noise'),a('jac',1),a('wrong',1),
            a('rename'),a('attn',.1),a('pointer'),a('pointmix'),a('choice',.1),a('retain',.1),
            a('finite',1),a('finite_wrong',1),a('contrast',.1,'01'),a('contrast',.5,'05'),
            a('contrast',1,'10'),a('opposite',.1),a('mass',.1)]
if __name__=='__main__':
    folder=Path('development')
    c,models=estimate(21713,pilot_arms(),folder)
    eval_all(c,models,'dev',folder)
    eval_all(c,models,'guard_dev',folder)
