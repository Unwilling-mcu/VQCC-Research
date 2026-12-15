"""Read-only baseline checks and conditional thresholds, never a score prediction."""
import hashlib,json,zipfile,sys
from pathlib import Path
def sha(stream):
    return hashlib.file_digest(stream,'sha256').hexdigest()
def run(official,archive):
    read=lambda n:json.loads(Path(n).read_text())
    base=read('receipts/v222-verified.json')
    for name,h in read('configs/official-pins.json').items():
        with (official/name).open('rb') as f:
            if sha(f)!=h: raise ValueError(name)
    with archive.open('rb') as f:
        if sha(f)!=base['archive']['sha256']: raise ValueError('archive')
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist())!=18:raise ValueError('wrong member count')
        for name,h in base['archive']['members'].items():
            with z.open(name) as f:
                if sha(f)!=h: raise ValueError(name)
    board=read('receipts/v225-board.json')['public']
    public=board[-1]['score']
    control=read('receipts/v224-audit.json')['control']
    caps={}
    for label,r in control['inherited'].items():
        caps[label]=dict(R=r['R'],Q=control['Q'],conditional_local_mean_gates={
          str(g):base['costs']['dqi']*(base['local']/g)**3/(r['R']*control['Q']**2)
          for g in [34,34.5,35,round(board[5]['score']+1e-5,5),round(board[0]['score']+1e-5,5)]})
    return dict(protected='V222 Kaggle version 251, owner-confirmed',archive=base['archive'],
                costs=base['costs'],local=base['local'],public=public,organizer_pins_match=True,
                hypothetical_12_8_4=public/(.88*.92*.96)**(1/3),parent_only=caps,new_score=None)
if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
