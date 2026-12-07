"""Read-only, bounded intake. No uploaded code is imported."""
import hashlib
import json
import re
import stat
import sys
import zipfile
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect_zip(path):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 50000 or sum(e.file_size for e in entries) > 4 * 1024**3:
            raise ValueError('Archive exceeds intake budget')
        names = set()
        files = set()
        parents = set()
        records = {}
        for e in entries:
            name = e.orig_filename.removesuffix('/')
            parts = name.split('/')
            mode = stat.S_IFMT(e.external_attr >> 16)
            if (any(p in ('', '.', '..') for p in parts) or re.search(r'[\\:\x00-\x1f]', name)
                    or mode not in (0, stat.S_IFREG, stat.S_IFDIR) or e.flag_bits & 1
                    or e.file_size > 1024**3):
                raise ValueError(f'Unsafe member {name!r}')
            key = name.casefold()
            ancestors = {p.as_posix() for p in Path(key).parents}
            if key in names or ancestors & files or (not e.is_dir() and key in parents):
                raise ValueError(f'Conflicting member {name!r}')
            names.add(key)
            parents.update(ancestors)
            if not e.is_dir():
                files.add(key)
                with archive.open(e) as stream:
                    records[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        if 'MANIFEST.sha256' in records:
            for line in archive.read('MANIFEST.sha256').decode().splitlines():
                expected, member = line.split(maxsplit=1)
                if records.get(member.removeprefix('*').removeprefix('./')) != expected:
                    raise ValueError(f'Manifest mismatch {member}')
        return records


def inventory(root):
    rows = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Symlink in incoming tree')
        if path.is_file():
            record = dict(name=path.name, bytes=path.stat().st_size, sha256=digest(path))
            if path.suffix.lower() == '.zip':
                members = inspect_zip(path)
                record.update(members=len(members), notices=[n for n in members
                              if Path(n).name.upper() in {'LICENSE', 'NOTICE', 'CREDITS.MD'}])
            rows.append(record)
    return rows


if __name__ == '__main__':
    print(json.dumps(inventory(Path(sys.argv[1])), indent=2))
