"""Write a self-contained experiment bundle without weights, text or downloads."""
from pathlib import Path
import hashlib,zipfile,os,re
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'transfer/ring'
OUTPUT=ROOT/'transfer/results/ring/impulse'
ARCHIVE=OUTPUT.with_name('impulse-demo.zip')
INTRO="""# Один коэффициент для языковой модели с общей парой слоёв

Сначала откройте [основной результат](transfer/ring/impulse_results.md) и [проверку взаимозаменяемости](transfer/ring/impulse_equiv_results.md). [Расчёт адреса по знаку](transfer/ring/impulse_signed_results.md) объясняет известный коэффициент −24 и проверяет другие глубины. [Как запустить демонстрацию и перепроверить цифры](transfer/ring/impulse_reproduce.md). Вычисления и все команды выполняются из папки transfer.

В каталоге transfer/results/ring/impulse сохранены итоговые таблицы, численные измерения, журналы и иллюстрации. Для их пересчёта по готовым измерениям достаточно Python и NumPy, а для рисунков нужен matplotlib. Файлы native содержат использованную для сверки реализацию. Исходные веса и тексты не распространяются в архиве. Их публичные источники, версии и контрольные суммы указаны в инструкции.

Для проверки целостности архива после распаковки выполните в папке с этим файлом команду sha256sum -c SHA256SUMS. Сохраните исходные результаты отдельно перед повторным запуском.
"""
def build():
    files=[p for p in (ROOT/'native').glob('*.py') if p.stem in ('source','texts','stories','lee','llama','smallpins')]
    assert len(files)==6
    files+=[p for p in SRC.glob('impulse*') if p.is_file() and p.suffix in ('.md','.py','.sh','.txt')]
    files+=[p for p in OUTPUT.rglob('*') if p.is_file() and 'preview' not in p.name and not p.name.startswith('tmp-')]
    assert all(p.suffix not in ('.pt','.safetensors','.parquet') for p in files)
    required=['effects.csv','equiv/text_summary.csv','weighted_summary.csv','delay/scores.csv','pivots/scores.csv','signed/scores.csv','tail/summary.csv']
    assert all(OUTPUT/k in files for k in required)
    names={p.resolve() for p in files}
    for path in files:
        if path.suffix=='.md':
            for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
                if link.startswith(('https://','http://','#')):continue
                dst=(path.parent/link.split('#')[0]).resolve()
                assert dst in names,(path,link)
    data={'README.md':INTRO.encode()}
    for p in sorted(files):
        name=str(p.relative_to(ROOT))
        data[name]=p.read_bytes()
    checks='\n'.join(f'{hashlib.sha256(v).hexdigest()}  {k}' for k,v in sorted(data.items()))+'\n'
    data['SHA256SUMS']=checks.encode()
    with zipfile.ZipFile(ARCHIVE,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,value in data.items():
            info=zipfile.ZipInfo(name,date_time=(2026,12,26,0,0,0))
            info.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
            z.writestr(info,value,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None and len(z.namelist())==len(data)
    print(ARCHIVE,len(data),ARCHIVE.stat().st_size,hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())
if __name__=='__main__':build()
