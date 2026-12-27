"""Inventory of derived numbers only. Does not publish or copy any files."""
from pathlib import Path
import csv,hashlib,sys

HERE=Path(__file__).resolve().parent
SEEDS=(21713,5711,8849)
SUBDIRS=('pilot','development','mass-dev','dict-dev','confirmation','reserve','phrase',
         'trie','trie/rank','segments','routing','speed',
         *(f'{p}/source-{s}' for p in ('confirmation','reserve') for s in SEEDS))
LOGS=('speed/headers.log','phrase/math.log','trie/checks.log','dict-dev/controls.log',
       'dict-dev/white.log','reserve/event.log','development/run.log','segments/checks.log',
       'segments/ngram-check.log','segments/pilot.log','trie/rank/collect.log','trie/rank/test.log')
ROOT_FILES=('cases.tsv','cbt-index.csv','cbt-map-common.csv','cbt-map-common_random.csv',
            'cbt-map-rare.csv','cbt-source.json','cbt-transform.json','corpus.json',
            'dense-verification.json','selection.json','smoke.json','verified.json','verification.json')
PATTERNS={
    'phrase':('books','wikipedia'),
    'trie':('books','wikipedia','develop','extra-books','extra-wikipedia'),
    'trie/rank':('books','wikipedia','develop','independent'),
    'segments':('dev','books','wiki','stories','stream-books','stream-wiki','stream-stories'),
    'routing':('dev','books','wiki','stories'),
    'speed':('dev','books','wiki','stories','speed-prose','speed-wiki'),
}
OLD={'confirmation':('cbt-common','cbt-common_random','cbt-original','cbt-rare','guard',
         'many-alias','many-alias-capacity','many-clean','test-alias','test-alias-capacity','test-clean'),
     'reserve':('fresh-alias','fresh-clean','freshguard','wikipedia')}

def files():
    for name in ROOT_FILES:yield 'tables',HERE/name
    for name in LOGS:yield 'checks',HERE/name
    for dirname in SUBDIRS:
        for ext in ('.csv','.json'):
            for path in (HERE/dirname).glob('*'+ext):
                component='tables'
                if path.name.startswith(('weights-','models-','pilot-models-','training.json')):
                    component='coefficients'
                yield component,path
    for key,parts in PATTERNS.items():
        for seed in SEEDS:
            for part in parts:yield 'examples',HERE/key/f'{part}-{seed}.npz'
    for key,parts in OLD.items():
        for seed in SEEDS:
            for part in parts:yield 'examples',HERE/key/f'source-{seed}'/f'{part}.npz'
    yield 'examples',HERE/'segments'/'overlap.npz'
    yield 'examples',HERE/'segments'/'pilot-21713.npz'

def entries():
    for group,file in sorted(files()):
        if not file.is_file():continue
        rel=str(file.relative_to(HERE))
        assert not file.is_symlink() and file.resolve()==file and 'cache' not in file.parts
        with file.open('rb') as raw:
            digest=hashlib.file_digest(raw,'sha256').hexdigest()
        yield group,rel,str(file.stat().st_size),digest

def main():
    path=HERE/'release-list.tsv'
    columns=('group','path','bytes','sha256')
    rows=list(entries())
    assert len({q[1] for q in rows})==len(rows)
    if '--verify' in sys.argv:
        with path.open() as f:
            saved=csv.reader(f,delimiter='\t')
            assert tuple(next(saved))==columns
            assert rows==[tuple(q) for q in saved]
    else:
        with path.open('w') as f:
            writer=csv.writer(f,delimiter='\t',lineterminator='\n')
            writer.writerow(columns);writer.writerows(rows)
    for group in sorted({q[0] for q in rows}):
        matches=[q for q in rows if q[0]==group]
        print(group,len(matches),sum(int(q[2]) for q in matches))
if __name__=='__main__':main()
