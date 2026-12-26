"""Run a self-contained submitted script against a fresh directory, reusing downloaded weights only."""
from pathlib import Path
import tempfile,sys,runpy,os,re
def run(job,dest):
    root=Path(__file__).resolve().parents[1]
    assert re.fullmatch('[a-z0-9]+',job)
    directory=Path(dest).resolve();directory.mkdir(parents=True,exist_ok=True)
    file=root/f'runs/{job}.py'
    assert file.exists() and (root/'cache').is_dir()
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder)/'cache').symlink_to(root/'cache',target_is_directory=True)
        old=tempfile.mkdtemp
        def use_once(*a,**kw):
            tempfile.mkdtemp=old
            return folder
        env={'CHECK_ASSEMBLY':'1','FULL_CHECK':'1'}
        os.environ.update(env)
        tempfile.mkdtemp=use_once
        os.chdir(directory)
        try:runpy.run_path(str(file),run_name='__main__')
        finally:tempfile.mkdtemp=old
if __name__=='__main__':run(*sys.argv[1:])
