"""Transactional Kaggle publication for V221 and subsequent campaigns."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

from .intake import digest
from .package import MEMBERS, package
from .official_runner_v164 import save_json


def verify_archive(path, members):
    if set(members) != MEMBERS:
        raise ValueError('Incomplete archive manifest')
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(members):
            raise ValueError('Archive contains missing, duplicate or unexpected entries')
        for name, expected in members.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    raise ValueError('Archive member changed: '+name)
    return digest(path)


class Publication:
    def __init__(self, working, logs):
        self.root = working/'submission.zip'
        self.logs = logs
        self.result = None

    def prepare(self, candidate, receipt):
        """Run evidence checks and pack privately. Commit only on clean context exit."""
        if self.result is not None:
            raise RuntimeError('A portfolio has already been prepared')
        staged = self.logs/'verified-portfolio.zip'
        package(candidate,receipt,staged)
        members = json.loads(receipt.read_text())['members']
        self.result = staged,verify_archive(staged,members),members

    def commit(self):
        if self.result is None:
            return
        staged,expected,members = self.result
        os.link(staged,self.root)
        try:
            if verify_archive(self.root,members) != expected:
                raise ValueError('Root archive SHA-256 mismatch')
            save_json(self.logs/'publication.json',dict(path=str(self.root),sha256=expected,members=members))
            print('READY_TO_SUBMIT',self.root,flush=True)
        except BaseException:
            self.root.unlink(missing_ok=True)
            raise


@contextmanager
def submission_run(working, prefix='campaign-'):
    """Serialize runs. Preserve old output under a distinct name before new work."""
    working = Path(working).resolve()
    with (working/'.submission.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run = Publication(working,Path(tempfile.mkdtemp(dir=working,prefix=prefix)))
        if os.path.lexists(run.root):
            run.root.replace(run.logs/'previous-portfolio.zip')
        yield run
        run.commit()
