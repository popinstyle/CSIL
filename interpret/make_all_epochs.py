
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--metddi-results', type=Path, default=ROOT / 'reference_results/metddi')
    p.add_argument('--font-file', type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Use a new output directory')
    complete = json.loads((a.run_dir / 'COMPLETE.json').read_text())
    epochs = int(complete['epochs_completed'])
    for epoch in range(1, epochs + 1):
        cmd = [sys.executable, str(ROOT / 'make_figure.py'), '--run-dir', str(a.run_dir),
               '--epoch', str(epoch), '--output', str(a.output / ('epoch_%04d' % epoch)),
               '--metddi-results', str(a.metddi_results)]
        if a.font_file:
            cmd.extend(['--font-file', str(a.font_file)])
        subprocess.run(cmd, check=True)
    print('Rendered %d epochs. Final selection remains validation-only.' % epochs)


if __name__ == '__main__':
    main()
