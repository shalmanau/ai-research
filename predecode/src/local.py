from runs import pilot as p
from pathlib import Path
p.dtype=p.t.bfloat16
p.t.set_num_threads(2)
p.out=Path('data/local')
m=p.Decoder('sm','cpu')
p.extract(m,'learn',288,1900)
p.extract(m,'dev',96,1900)
