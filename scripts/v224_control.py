"""Restore the local pinned V218 capsule, check its fixture and stage the parent."""
import ast,hashlib,json,sys
from pathlib import Path
from scripts.v218_notebook import SETUP,RUN
from src.dqi.v218_build import build

def restore(project):
    project.mkdir(parents=True)
    notebook=json.loads(Path('notebooks/V218_Full_Decoder_Integration.ipynb').read_text())
    assigns=ast.parse(''.join(notebook['cells'][2]['source'])).body
    env={a.targets[0].id:ast.literal_eval(a.value) for a in assigns}
    exec(SETUP.split('mount =')[0],env)
    mount=Path('research/public_frontier/v218').resolve()
    data=(mount/'V218_decoder_fixtures.bin').read_bytes()
    if hashlib.sha256(data).hexdigest()!='71e49a06e9dbcfec1468cbc1a5a0d14a627447e426c372ecd34b4b91fc9cabd4':
        raise ValueError('Fixture hash mismatch')
    env.update(project=project,mount=mount)
    exec(RUN.split('def launch():')[0],env)
    return env['fixture_names']

if __name__=='__main__':
    official,workspace=map(lambda x:Path(x).resolve(),sys.argv[1:])
    project=workspace/'source'
    pins=json.loads(Path('configs/official-pins.json').read_text())
    for name in ('kickmix/kickmix.so','verifiers/dqi/verify_submission_dqi.py'):
        if hashlib.sha256((official/name).read_bytes()).hexdigest()!=pins[name]:
            raise ValueError('Wrong native runtime')
    restore(project)
    build(project/'decoder',official,workspace/'v218/restored-control',project,challenger=False)
