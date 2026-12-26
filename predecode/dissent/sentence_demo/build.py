"""Pack graph-only portable examples and compare recomputed answers with saved predictions."""
from pathlib import Path
import numpy as np
import sys,json,time,hashlib
import align,score
ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
RESULTS = PARENT / 'results'
MODE = 'labse_labse'
CODES = ['rus', 'cmn', 'tha', 'ara']


def read(code):
    with np.load(RESULTS / 'tat_hidden_cross' / (code + '.npz')) as file:
        return dict(file)


def build():
    answers = {}
    receipt = json.loads((RESULTS / 'tatoeba_receipts.json').read_text())
    path = PARENT.parent / 'data/tatoeba/tatoeba_labse.npz'
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == receipt['labse']['npz']
    with np.load(path) as raw:
        for code in CODES:
            inputs = read(code)
            u, v = inputs['source'], inputs['target']
            a = raw[code + '_left'][np.ix_(u, u)]
            b = raw[code + '_right'][np.ix_(v, v)]
            assert a.shape == b.shape == (len(u), len(u))
            assert a.dtype == b.dtype == np.dtype('float16')
            np.savez_compressed(ROOT / (code + '.npz'), left=a, right=b)
            answers[code] = np.argsort(v)[u]
    np.savez_compressed(ROOT / 'answers.npz', **answers)


def verify():
    records = []
    for code in CODES:
        path = ROOT / (code + '.npz')
        raw = read(code)
        start = time.process_time()
        predictions = align.replay(path)
        # Ground truth and reference predictions are only used after computing the order.
        hits, direct = score.score(code, predictions)
        old = raw[MODE + '_bijection_left']
        assert np.array_equal(old, predictions['order'])
        for side in ['left', 'right']:
            assert np.array_equal(raw[MODE + '_' + side], predictions[side])
        records.append(dict(language=code, count=len(old), hits=hits,
            direct_hits=direct, bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print('Verified', code, 'in', round(time.process_time()-start,1), 'CPU seconds', flush=True)
    (ROOT / 'verification.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__ == '__main__':
    if not __debug__:raise SystemExit('Run without -O')
    if '--build' in sys.argv:build()
    verify()
