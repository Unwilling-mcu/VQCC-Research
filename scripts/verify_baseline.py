"""Validate every protected member in an external ZIP without extracting it."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from src.verification.intake import inspect_zip
if __name__=='__main__':
    actual=inspect_zip(Path(sys.argv[1]))
    expected=json.loads((root/'baseline/members.json').read_text())
    if actual!=expected:
        raise SystemExit('Protected member set or SHA-256 mismatch')
    print('All 18 protected members matched')
