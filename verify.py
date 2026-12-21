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
parser.add_argument('--new',action='store_true',help='Only check studies 10, 11 and 12')
new=parser.parse_args().new
folders=sorted(root.glob('1[012]_*/' if new else '[0-9][0-9]_*/'))
assert [p.name[:2] for p in folders]==[f'{i:02}' for i in range(10 if new else 1,13)]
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
docs=[root/'THREE.md'] if new else list(root.glob('*.md'))
for folder in folders:
    docs.extend(folder.glob('*.md'))
for p in docs:
    for href in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
        if not href.startswith(('https:','http:','#','mailto:')):
            assert (p.parent/unquote(href.split('#')[0])).exists(),(p,href)
print('OK')
