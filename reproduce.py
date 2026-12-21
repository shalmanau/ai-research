"""Execute one or all studies with a separate kernel and working directory per topic."""
from pathlib import Path
import argparse
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parent
folders={p.name[:2]:p for p in root.glob('[0-9][0-9]_*/')}
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('topic',choices=[*sorted(folders),'all'])
args=parser.parse_args()
def execute(folder):
    print(folder.name,flush=True)
    file=folder/'study.ipynb'
    notebook=nbformat.read(file,as_version=4)
    client=NotebookClient(notebook,timeout=3600,kernel_name='python3',resources={'metadata':{'path':str(folder)}})
    client.execute()
    nbformat.validate(notebook)
    nbformat.write(notebook,file)

for name,folder in sorted(folders.items()):
    if args.topic not in ('all',name):
        continue
    execute(folder)
    if name=='13':
        import subprocess
        import sys
        for part in ('vision','text'):
            execute(folder/part)
        subprocess.run([sys.executable,str(folder/'demo.py')],check=True)
