import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
from train import verify_prepared


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    dependencies = {name: bool(importlib.util.find_spec(name)) for name in
                    ('torch', 'torch_geometric', 'rdkit', 'numpy', 'pandas', 'sklearn', 'matplotlib', 'PIL')}
    if not all(dependencies.values()):
        print(json.dumps({'dependencies': dependencies, 'status': 'missing_dependencies'}, indent=2))
        raise SystemExit(1)
    import torch
    manifest = verify_prepared(ROOT / 'data/prepared')
    ready = a.device != 'cuda' or torch.cuda.is_available()
    print(json.dumps(dict(status='ready' if ready else 'cuda_unavailable',
        data_integrity='passed', dependencies=dependencies,
        train_rows=manifest['train_rows'], validation_rows=manifest['validation_rows'],
        test_rows=manifest['test_rows'], epochs_default=20,
        torch_version=torch.__version__, requested_device=a.device,
        cuda_available=torch.cuda.is_available(), old_result_files_required=False), indent=2))
    if not ready:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
