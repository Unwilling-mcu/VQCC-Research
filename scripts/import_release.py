"""Store an approved original by content hash using a local provenance record."""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.verification.intake import digest, inspect_zip

def store(source, review, directory):
    for field in ('origin','version','license','reviewer','permission','sha256','bytes'):
        if not review.get(field):
            raise ValueError('Missing review field '+field)
    if review['permission'] != 'local research':
        raise ValueError('Require explicit local research rights')
    directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        copy=Path(tmp)/'input'
        shutil.copyfile(source,copy)
        if digest(copy)!=review['sha256'] or copy.stat().st_size!=review['bytes']:
            raise ValueError('Artifact differs from reviewed bytes')
        if source.suffix.lower()=='.zip':
            inspect_zip(copy)
        target=directory/review['sha256']
        target.mkdir(exist_ok=True)
        destination=target/source.name
        if not destination.exists():
            os.link(copy,destination)
        if digest(destination)!=review['sha256']:
            raise ValueError('Existing store mismatch')
        record=target/(source.name+'.review.json')
        data=json.dumps(review,sort_keys=True,indent=2)+'\n'
        metadata=Path(tmp)/'review'
        metadata.write_text(data)
        if not record.exists():
            os.link(metadata,record)
        if record.read_text()!=data:
            raise ValueError('Existing provenance differs')
        return destination

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','review','directory'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    print(store(args.source,json.loads(args.review.read_text()),args.directory))
