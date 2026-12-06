
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
from train import parser, run


def training_parser():
    p = parser()
    p.prog = 'run_training.py'
    p.description = __doc__
    p.allow_abbrev = False
    p.set_defaults(prepared=ROOT / 'data/prepared', output=ROOT / 'outputs/fresh_run', epochs=20, device='cuda')
    return p


if __name__ == '__main__':
    print('Fresh training -> validation -> controlled R/S forwards -> motif masks -> new tables and figures', flush=True)
    run(training_parser().parse_args())
