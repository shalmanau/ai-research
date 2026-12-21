"""Quick integrity and consistency checks on saved experiment results."""
import base64
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat

root = Path(__file__).resolve().parent
sets = []
for prefix, n in [('',1472), ('extra_',896)]:
    rows = pd.read_csv(root/(prefix+'runs.csv'))
    summary = pd.read_csv(root/(prefix+'summary.csv'), index_col=['dose','method'])
    assert len(rows)==n and rows.split.nunique()==16 and rows.seed.nunique()==32
    assert not rows.isna().any().any()
    assert not rows.duplicated(['split','seed','reverse','dose','method']).any()
    assert (rows.within_A >= rows.A).all() and (rows.within_B >= rows.B).all()
    assert np.allclose(rows.balanced, (rows.A+rows.B)/2, atol=1e-10)
    assert np.allclose(rows.calibrated, (rows.cal_A+rows.cal_B)/2, atol=1e-10)
    means = rows.groupby(['dose','method'])[list(summary.columns)].mean()*100
    pd.testing.assert_frame_equal(means, summary, check_exact=False, rtol=1e-11, atol=1e-11)
    sets.append(set(rows.old_digits))
assert len(sets[0] | sets[1]) == 64
nb = nbformat.read(root/'study.ipynb', as_version=4)
nbformat.validate(nb)
code = [cell for cell in nb.cells if cell.cell_type=='code']
assert all(cell.execution_count and cell.outputs for cell in code)
assert not any(out.output_type=='error' for cell in code for out in cell.outputs)
images = [base64.b64decode(out.data['image/png']) for cell in code for out in cell.outputs
          if 'image/png' in out.get('data',{})]
assert len(images)==4
for f in ['time.png','recovery.png','dreams.png','extra.png']:
    assert (root/f).read_bytes() in images
print('OK: 2,368 measurements, 32 distinct partitions, 4 figures, all cells executed.')
