"""Stage a relocatable source-only decoder and run its pinned build."""
import os
import sys
import shutil
import subprocess
from pathlib import Path

def build(tree,official,out,project,challenger=True,mode='sparse'):
    if mode not in ('sparse','dense','parity'):
        raise ValueError(mode)
    shutil.copytree(tree,out)
    native=out/'dqi_source/src/pro1_controller_bundle/1_task'
    for dest,src in [('official/kickmix.so','kickmix/kickmix.so'),
                     ('verifiers/dqi/verify_submission_dqi.py','verifiers/dqi/verify_submission_dqi.py')]:
        path=native/dest
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(official/src,path)
    for p in (out/'code').glob('*.py'):
        s=p.read_text()
        if '@V218_' in s:
            p.write_text(s.replace('@V218_BUILD@',str(out)).replace('@V218_PROJECT@',str(project)))
    env={**os.environ,'V218_TRACE':mode,'V218_ACTIVE':str(int(challenger)),
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    cmd=[sys.executable,'-I','-B',str(out/'code/build_np.py'),'--src',str(out),
         '--official',str(official),'--out',str(out)]
    with (out/'build.log').open('w') as stream:
        result=subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError((out/'build.log').read_text()[-5000:])
    return out/'dqi.kmb'
