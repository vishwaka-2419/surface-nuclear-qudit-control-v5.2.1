"""Write MANIFEST.sha256 for a deliberately new release of this tree.

Lists every file below the repository root except the manifest itself, caches and local
working folders, in the format read by scripts/check_release.py.

Usage: python scripts/write_manifest.py
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'__pycache__', '.pytest_cache', '.git', '.venv', 'venv', 'verification', 'exports', 'results_archived', 'build', 'dist'}

if __name__ == '__main__':
    files = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob('*')
                   if p.is_file() and p.name != 'MANIFEST.sha256' and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)
                   and not any(part.startswith('pytest-of-') for part in p.relative_to(ROOT).parts)
                   and not p.name.endswith('.egg-info'))
    lines = [f'{hashlib.sha256((ROOT / f).read_bytes()).hexdigest()}  {f}' for f in files]
    (ROOT / 'MANIFEST.sha256').write_text('\n'.join(lines) + '\n')
    print(f'{len(lines)} files listed in MANIFEST.sha256')
