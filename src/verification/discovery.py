"""Recover protected bytes from loose files, ZIP members and wrapped submission ZIPs."""
import hashlib
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from .intake import inspect_zip, digest

def recover(mount, target, manifest, public_sha, log):
    target.mkdir(parents=True,exist_ok=False)
    by_name={Path(n).name:n for n in manifest}
    by_hash={h:n for n,h in manifest.items()}
    found={}
    public=target.parent/'public-invsqrt.kmb'
    def accept(filename, source, origin):
        member=by_name.get(filename)
        if member is None and Path(filename).suffix.lower() not in ('.kmb','.npz'):
            return
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as spool:
            temp=Path(spool.name)
            try:
                h=hashlib.sha256()
                size=0
                while chunk:=source.read(4<<20):
                    size+=len(chunk)
                    if size>1<<30:
                        raise ValueError('Oversize circuit member')
                    h.update(chunk)
                    spool.write(chunk)
                observed=h.hexdigest()
                spool.flush()
                member=by_hash.get(observed)
                if member is not None and member not in found:
                    dest=target/member
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    os.replace(temp,dest)
                    found[member]=dict(origin=origin,sha256=observed,bytes=size)
                elif observed==public_sha and not public.exists():
                    os.replace(temp,public)
                    log['public_invsqrt']=origin
            finally:
                temp.unlink(missing_ok=True)
    def scan_zip(path,origin,depth):
        with zipfile.ZipFile(path) as z:
            members=z.infolist()
            relevant=[e for e in members if Path(e.filename).suffix.lower() in ('.kmb','.npz') or
                      (depth<2 and Path(e.filename).suffix.lower()=='.zip')]
            if not relevant:
                return
        # Validate the entire archive before consuming any selected member.
        inspect_zip(path)
        with zipfile.ZipFile(path) as z:
            for item in relevant:
                filename=Path(item.filename).name
                with z.open(item) as stream:
                    location=origin+'!'+item.filename
                    if filename.lower().endswith('.zip'):
                        with tempfile.NamedTemporaryFile(dir=target.parent) as nested:
                            shutil.copyfileobj(stream,nested)
                            nested.flush()
                            scan_zip(Path(nested.name),location,depth+1)
                    else:
                        accept(filename,stream,location)
    log['accepted']=found
    log['errors']=[]
    archives=[]
    visited=set()
    for directory,children,files in os.walk(mount,followlinks=True):
        identity=Path(directory).stat()
        key=(identity.st_dev,identity.st_ino)
        if key in visited:
            children.clear()
            continue
        visited.add(key)
        for filename in sorted(files):
            path=Path(directory)/filename
            if filename.lower().endswith('.zip'):
                archives.append(path)
            elif path.suffix.lower() in ('.kmb','.npz'):
                try:
                    with path.open('rb') as stream:
                        accept(filename,stream,str(path))
                except (OSError,ValueError) as error:
                    log['errors'].append([str(path),str(error)])
    for path in sorted(archives,key=lambda p:(p.name!='submission.zip',str(p))):
        if len(found)==len(manifest):
            break
        try:
            scan_zip(path,str(path),0)
        except (OSError,ValueError,RuntimeError,zipfile.BadZipFile) as error:
            log['errors'].append([str(path),str(error)])
    missing=sorted(set(manifest)-set(found))
    log['missing']=missing
    if missing:
        raise ValueError('Attach accepted notebook output or dataset. Missing pinned members: '+', '.join(missing))
    if any(digest(target/n)!=h for n,h in manifest.items()):
        raise ValueError('Protected member changed after recovery')
    return public if public.exists() else None
