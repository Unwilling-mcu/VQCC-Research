"""Instrument a private copy of the already prepared V221 source tree."""
import json,os,shutil,subprocess,sys
from pathlib import Path
from collections import Counter

def profile(previous,official,out):
    tree=out/'tree'
    shutil.copytree(previous,tree,ignore=shutil.ignore_patterns('*.kmb','*.pyc','__pycache__'))
    for f in tree.rglob('*.py'):
        text=f.read_text()
        if str(previous) in text:
            f.write_text(text.replace(str(previous),str(tree)))
    hook,=tree.rglob('fusion_hook.py')
    text=hook.read_text()
    for marker,label in [('gauge=V.Adaptive.open_gauge','gauge'),('key=V.emit_key_prefix','key'),('data=run(builder,D,N)','convert'),('scan=V.Adaptive.emit_scan','scan'),('run(builder,D,N,True,data)','undo_convert'),('V.emit_key_closing(builder,key','undo_key'),('closure=V.Adaptive.close_gauge','undo_gauge')]:
        assert text.count(marker)==1,marker
        text=text.replace(marker,f"builder.info_tag('V222_{label}');"+marker)
    hook.write_text(text)
    env=dict(os.environ,V218_ACTIVE='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    subprocess.run([sys.executable,'-I','-B',tree/'code/component.py','--src',tree,'--official',official,'--out',tree,'fullnp'],env=env,check=True)
    sys.path.insert(0,str(official/'kickmix'))
    import kickmix as km
    circuit=km.Circuit.from_file(str(tree/'full.kmb'),format='kmb')
    circuit.to_file(str(out/'tagged.kmx'),format='kmx')
    counts=Counter()
    stage='preparation'
    with (out/'tagged.kmx').open() as stream:
        for line in stream:
            if 'V222_' in line:
                stage=line.split('V222_')[1].strip().strip('"')
            if line.startswith(('CCX ','CCZ ','CSWAP ')):
                counts[stage]+=1
    assert sum(counts.values())==circuit.operation_statistics().num_toffoli_like
    (out/'stages.json').write_text(json.dumps(dict(width=circuit.num_qubits,static=sum(counts.values()),stages=counts),indent=2)+'\n')

if __name__=='__main__':
    profile(*(Path(x).resolve() for x in sys.argv[1:]))
