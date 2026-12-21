"""Reproduce the observed start-state failure and zero-prefix workaround."""
import sys
import numpy as np
from demo import ROOT,play

def model():
    import itertools
    triples=list(itertools.combinations_with_replacement('0123456789',3))
    with np.load(ROOT/'machines.npz') as data:
        table=data['placebo_100']
    return {'table':{''.join(digits):row.tolist() for digits,row in zip(triples,table)},
            'start':3,'symbols':['A','B','C','START']}

if __name__=='__main__':
    data=model()
    numbers=sys.argv[1:] or ['01','02','02']
    standard,trace=play(data,numbers)
    shifted=[x+'0' for x in numbers]
    answer,trace_shift=play(data,shifted)
    print('Обычный старт:', ' + '.join(numbers),'→',standard)
    print(*trace,sep='\n')
    print('Добавлен столбец нулей:', ' + '.join(shifted),'→',answer)
    print(*trace_shift,sep='\n')
    print('После удаления последней цифры:',answer[:-1] or '0')
