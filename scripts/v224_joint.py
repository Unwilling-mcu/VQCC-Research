"""Joint tensor for two consecutive GF4096 products sharing an input."""
import json, sys, hashlib, subprocess, re
from pathlib import Path
from scripts.v224_polytof import run
from src.dqi.v224_tensor import table_of

def main(root,tools,out):
    h,site,q,terms=next(json.loads(l) for l in (root/'calls').read_text().splitlines()
                        if l.startswith('["61e5908d'))
    assert all(a==b for a,b,c in terms)
    # u,v -> x*u,x*v. The two nonshared inputs and two output words are disjoint.
    joint=terms+[[a,b<<12,c<<12] for a,b,c in terms]
    tab=table_of(terms,12,12,12)
    assert table_of(joint,12,24,24)==[r+[c<<12 for c in r] for r in tab]
    out.mkdir()
    cases=[]
    for shape,t in [([12,12,12],terms),([12,24,24],joint)]:
        cases.append([hashlib.sha256(json.dumps(t).encode()).hexdigest(),site,
                      [list(range(k)) for k in shape],t])
    path=out/'cases'
    path.write_text(''.join(json.dumps(c)+'\n' for c in cases))
    run(path,tools,out)
    report=json.loads((out/'summary.json').read_text())
    for i,r in enumerate(report,7100):
        args=[tools/'seeded',str(i),'--continue','--fgs','--plus','-p',500,
              '--verify','-s',32,'-m',200,'-f',50000,'-t',1]
        log=subprocess.check_output(list(map(str,args)),cwd=out,text=True,timeout=180)
        (out/f'{i}.extended').write_text(log)
        assert 'FAIL' not in log
        r['extended_rank']=int(re.search(r'Best rank: (\d+)',log)[1])
    (out/'extended.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main(*(Path(x).resolve() for x in sys.argv[1:]))
