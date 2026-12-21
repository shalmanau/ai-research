"""Offline inspection of executed studies. Does not launch training."""
from pathlib import Path
import re
import argparse
import nbformat
import pandas as pd
from PIL import Image
from urllib.parse import unquote
root=Path(__file__).parent
parser=argparse.ArgumentParser(description=__doc__)
checks=parser.add_mutually_exclusive_group()
checks.add_argument('--new',action='store_true',help='Only check studies 10, 11 and 12')
checks.add_argument('--loops',action='store_true',help='Only check study 13 and its two related notebooks')
args=parser.parse_args()
folders=sorted(root.glob('13_*/' if args.loops else '1[012]_*/' if args.new else '[0-9][0-9]_*/'))
ids=[13] if args.loops else range(10,13) if args.new else range(1,14)
assert [p.name[:2] for p in folders]==[f'{i:02}' for i in ids]
if not args.new:
    folders.extend([root/'13_loops'/'vision',root/'13_loops'/'text'])
    assert (root/'13_loops'/'lab.html').exists()
    assert (root/'12_transplant'/'mnist_14.npz').exists()
for folder in folders:
    for req in ['REPORT.md','study.ipynb','requirements.txt']:
        assert (folder/req).exists()
    book=nbformat.read(folder/'study.ipynb',as_version=4)
    nbformat.validate(book)
    cells=[c for c in book.cells if c.cell_type=='code' and c.source.strip()]
    assert all(c.execution_count is not None for c in cells), folder
    outputs=[o for c in cells for o in c.outputs]
    assert outputs and all(o.output_type!='error' for o in outputs)
    imgs=sum('image/png' in o.get('data',{}) for o in outputs)
    figures=list(folder.glob('*.png'))
    assert figures and imgs
    for p in figures:
        Image.open(p).verify()
    tables=list(folder.glob('*.csv'))+list(folder.glob('*.csv.gz'))
    assert tables
    for p in tables:
        assert len(pd.read_csv(p,nrows=1)),p
    print(folder.name,len(cells),'cells,',len(tables),'tables,',len(figures),'PNG,',imgs,'embedded')
docs=[] if args.loops else [root/'THREE.md'] if args.new else list(root.glob('*.md'))
for folder in folders:
    docs.extend(folder.glob('*.md'))
for p in docs:
    for href in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
        if not href.startswith(('https:','http:','#','mailto:')):
            assert (p.parent/unquote(href.split('#')[0])).exists(),(p,href)
print('OK')
