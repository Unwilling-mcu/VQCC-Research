"""Instrument a private V218 restored-control tree. No organizer edits."""
import os, shutil, subprocess, sys
from pathlib import Path

HOOK = '''
    import sys, json, hashlib, os
    terms = tuple(tuple(map(int,t)) for t in terms)
    name = hashlib.sha256(json.dumps(terms).encode()).hexdigest()
    frame = sys._getframe(1)
    site = []
    while frame and len(site)<5:
        site.append(frame.f_code.co_name+":"+str(frame.f_lineno))
        frame = frame.f_back
    with open(os.environ["V224_LOG"],"a") as log:
        print(json.dumps([name,site,[[q.id for q in reg] for reg in (left,right,target)],terms]),file=log)
    builder.info_tag("V224_"+name[:12])
'''

def run(src,official,out):
    out.mkdir(exist_ok=False)
    tree=out/'tree'
    shutil.copytree(src,tree,ignore=shutil.ignore_patterns('*.kmb','__pycache__'))
    for f in tree.rglob('*.py'):
        s=f.read_text()
        if str(src) in s:
            f.write_text(s.replace(str(src),str(tree)))
    field,=tree.rglob('field_tensor.py')
    s=field.read_text()
    marker='    if len(set(left) | set(right) | set(target))'
    assert s.count(marker)==1
    driver=tree/'code/component.py'
    injection="""import field_tensor as ft, inspect
scope={}
exec(inspect.getsource(ft.accumulate_product).replace(%r,%r)+'\\n    builder.info_tag("V224_end")\\n',scope)
ft.accumulate_product.__code__=scope["accumulate_product"].__code__
""" % (marker,HOOK+marker)
    driver.write_text(driver.read_text().replace('b = km.CircuitBuilder()',injection+'b = km.CircuitBuilder()'))
    hook,=tree.rglob('fusion_hook.py')
    s=hook.read_text()
    for mark,label in [('key=V.emit_key_prefix','key'),('data=run(builder,D,N)','convert'),('scan=V.Adaptive.emit_scan','scan'),('run(builder,D,N,True,data)','undo_convert'),('V.emit_key_closing(builder,key','undo_key')]:
        assert s.count(mark)==1
        s=s.replace(mark,f"builder.info_tag('STAGE_{label}');"+mark)
    hook.write_text(s)
    subprocess.run([sys.executable,'-I','-B',tree/'code/component.py','--src',tree,'--official',official,'--out',tree,'fullnp'],check=True,env=dict(os.environ,V224_LOG=str(out/'calls'),V218_ACTIVE='0',OPENBLAS_NUM_THREADS='1'))
    sys.path.insert(0,str(official/'kickmix'))
    import kickmix as km
    km.Circuit.from_file(str(tree/'full.kmb'),format='kmb').to_file(str(out/'trace.kmx'),format='kmx')

if __name__=='__main__':
    run(*(Path(p).resolve() for p in sys.argv[1:]))
