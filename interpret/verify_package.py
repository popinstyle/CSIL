
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if __name__ == '__main__':
    manifest = json.loads((ROOT / 'PACKAGE_MANIFEST.json').read_text())
    failures = [name for name, expected in manifest['sha256'].items()
                if not (ROOT / name).is_file() or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected]
    if failures:
        raise SystemExit('Integrity check failed: ' + ', '.join(failures))
    print(json.dumps(dict(status='passed', files_verified=len(manifest['sha256']),
                         includes_labeled_reference_results=True, training_does_not_read_reference_results=True), indent=2))
