
import argparse
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKS = {
    'torch': ((2, 2), (3, 0)), 'torch_geometric': ((2, 5), (3, 0)),
    'numpy': ((1, 24), (2, 0)), 'pandas': ((1, 5), (3, 0)),
    'sklearn': ((1, 2), (2, 0)), 'rdkit': ((2022, 9), None),
    'matplotlib': ((3, 7), (4, 0)), 'PIL': ((10, 0), None),
}


def validate_runtime():
    versions, errors = {}, []
    for name, (minimum, maximum) in CHECKS.items():
        try:
            version = importlib.import_module(name).__version__
            parts = tuple(int(v) for v in re.findall(r'\d+', version)[:2])
            if len(parts) == 1:
                parts += (0,)
            versions[name] = version
            if parts < minimum or (maximum is not None and parts >= maximum):
                errors.append(name + '=' + version + ' does not satisfy the supplied requirements')
        except ImportError:
            errors.append(name + ' is missing')
    if errors:
        raise RuntimeError('; '.join(errors) + '. Install requirements_training.txt in a suitable environment.')
    return versions


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    print(json.dumps(dict(runtime_versions=validate_runtime()), indent=2), flush=True)
    subprocess.run([sys.executable, str(ROOT / 'training/preflight.py'), '--device', a.device], check=True)
