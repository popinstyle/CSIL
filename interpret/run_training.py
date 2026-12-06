
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if __name__ == '__main__':
    if '--help' not in sys.argv and '-h' not in sys.argv:
        from preflight import validate_runtime
        validate_runtime()
    sys.path.insert(0, str(ROOT / 'training'))
    runpy.run_path(str(ROOT / 'training/run_training.py'), run_name='__main__')
