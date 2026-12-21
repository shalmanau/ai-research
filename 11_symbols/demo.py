"""Small deterministic machine. Only the Python standard library is needed to play."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent

def play(data, values, substitute=None):
    if len(values)!=3 or any((not v.isascii()) or (not v.isdecimal()) for v in values):
        raise ValueError('Нужны три строки с десятичными цифрами')
    n=max(map(len,values))
    digits=[v.zfill(n+1)[::-1] for v in values]
    symbol=data['start']
    trace=[]
    answer=''
    for i,items in enumerate(zip(*digits)):
        column=''.join(sorted(items))
        digit,next_symbol=data['table'][column][symbol]
        if i==0 and substitute is not None:
            next_symbol=substitute
        trace.append((i,''.join(items),data['symbols'][symbol],digit,data['symbols'][next_symbol]))
        answer=str(digit)+answer
        symbol=next_symbol
    return answer.lstrip('0') or '0', trace

if __name__=='__main__':
    import sys
    d=json.loads((ROOT/'demo.json').read_text())
    values=sys.argv[1:] or ['79','68','97']
    print('Словарь:',dict(zip(d['symbols'],d['meaning'])))
    for intervention in (None,0,1,2):
        result,trace=play(d,values,intervention)
        print('Без замены' if intervention is None else 'После единиц поставить '+d['symbols'][intervention])
        print(' + '.join(values),'→',result)
        print('Разряд | вход | знак | цифра | память')
        for row in trace:
            print(*row,sep='  |  ')
