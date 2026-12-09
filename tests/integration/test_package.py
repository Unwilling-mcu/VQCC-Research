import hashlib,json,tempfile,unittest,zipfile
from pathlib import Path
from src.verification.publication import submission_run, verify_archive
from src.verification.package import package,MEMBERS,TASKS
from src.verification import official_runner_v164 as runner

class Packaging(unittest.TestCase):
    def test_exact_verified_bytes_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'dfthcsos').mkdir()
            for name in MEMBERS:
                (root/name).write_bytes(name.encode())
            proof=dict(baseline_members=json.loads(Path('baseline/members.json').read_text()),
                       members={n:hashlib.sha256(n.encode()).hexdigest() for n in MEMBERS},
                       full_official_pass=True,material_gain_reviewed=True,
                       before=dict.fromkeys(TASKS,2),after=dict.fromkeys(TASKS,1))
            proof['official_receipts']={}
            pins=json.loads(Path('configs/official-pins.json').read_text())
            # Synthetic verifier logs exercise packaging only.
            for label,hashes in [('before',proof['baseline_members']),('after',proof['members'])]:
                for task in TASKS:
                    identity=hashes.get(task+'.kmb')
                    if task=='dfthcsos':
                        listing=''.join(f'{Path(n).name}\t{hashes[n]}\n' for n in sorted(hashes) if n.startswith('dfthcsos/'))
                        identity=hashlib.sha256(listing.encode()).hexdigest()
                    raw=dict(status='PASS',verified_shots=runner.FULL_SHOTS[task],score=proof[label][task],
                             circuit_sha256=identity,value_errors=0,phase_errors=0)
                    log=root/(label+task+'.log')
                    log.write_text(json.dumps(raw))
                    sig=dict(artifact_sha256=identity,verifier_sha256=pins[runner.SCRIPTS[task]],
                             runtime=dict(kickmix_sha256=pins['kickmix/kickmix.so']))
                    proof['official_receipts'][label+'/'+task]=dict(signature=sig,raw=raw,returncode=0,
                        timed_out=False,salt='',stdout_path=str(log),stderr_path=str(log),
                        stdout_sha256=runner.sha(log),stderr_sha256=runner.sha(log),**{'pass':True})
            receipt=root/'review'
            receipt.write_text(json.dumps(proof))
            output=root/'test.zip'
            package(root,receipt,output)
            with zipfile.ZipFile(output) as z:
                self.assertEqual(set(z.namelist()),MEMBERS)
            working=root/'working'
            working.mkdir()
            previous=working/'submission.zip'
            previous.write_bytes(b'previous')
            with submission_run(working) as publication:
                self.assertFalse(previous.exists())
                self.assertEqual((publication.logs/'previous-portfolio.zip').read_bytes(),b'previous')
                publication.prepare(root,receipt)
                self.assertFalse(previous.exists())
            self.assertEqual(verify_archive(previous,proof['members']),runner.sha(output))
            with self.assertRaises(RuntimeError):
                with submission_run(working) as publication:
                    publication.prepare(root,receipt)
                    raise RuntimeError('Interrupted after staging')
            self.assertFalse(previous.exists())
            with submission_run(working):
                pass
            self.assertFalse(previous.exists())
            proof['after']['invsqrt']=0.5
            receipt.write_text(json.dumps(proof))
            with self.assertRaises(ValueError):
                package(root,receipt,root/'mismatch.zip')
            proof['after']['invsqrt']=1
            receipt.write_text(json.dumps(proof))
            (root/'dqi.kmb').write_bytes(b'stale')
            with self.assertRaises(ValueError):
                package(root,receipt,root/'changed.zip')
            self.assertFalse((root/'changed.zip').exists())
