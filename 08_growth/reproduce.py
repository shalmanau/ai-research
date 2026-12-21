"""Execute study.ipynb and save its outputs in place."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    path = folder / 'study.ipynb'
    doc = nbformat.read(path, as_version=4)
    NotebookClient(doc, timeout=900, kernel_name='python3').execute(cwd=str(folder))
    nbformat.validate(doc)
    nbformat.write(doc, path)
    print('Executed', sum(cell.cell_type == 'code' for cell in doc.cells), 'cells')
