"""Capture a portable experiment receipt under a unique run directory."""
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from src.verification.intake import digest

def main():
    directory=root/'experiments'/'runs'
    directory.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix='v217-',dir=directory))
    config=root/'configs/v217.toml'
    process=subprocess.run([sys.executable,'-m','src.dqi.experiment'],cwd=root,
                           capture_output=True,text=True)
    (run/'stdout.json').write_text(process.stdout)
    (run/'stderr.txt').write_text(process.stderr)
    sources=list((root/'src').rglob('*.py'))+[config]
    meta=dict(exit_code=process.returncode,python=platform.python_version(),
              revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
              sha256={str(p.relative_to(root)):digest(p) for p in sorted(sources)})
    (run/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(run)
    return process.returncode

if __name__=='__main__':
    sys.exit(main())
