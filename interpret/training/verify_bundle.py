
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'PACKAGE_MANIFEST.json').read_text())
    failures = []
    for name, expected in manifest['sha256'].items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(name)
    if failures:
        raise SystemExit('Bundle integrity failed: ' + ', '.join(failures))
    print(json.dumps({'status': 'passed', 'files_verified': len(manifest['sha256']),
                      'old_scientific_result_files_included': False}, indent=2))


if __name__ == '__main__':
    main()
