
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'visualization'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--reference-results', action='store_true', help='Use included verified epoch-20 tables (default)')
    source.add_argument('--run-dir', type=Path, help='A completed new training run')
    source.add_argument('--epoch-dir', type=Path, help='Explicit explanation directory from run_checkpoint.py or an epoch')
    p.add_argument('--epoch', default='auto', help='auto selects the validation-best epoch; or an integer')
    p.add_argument('--metddi-results', type=Path, default=ROOT / 'reference_results/metddi')
    p.add_argument('--prepared', type=Path, default=ROOT / 'training/data/prepared')
    p.add_argument('--output', type=Path, default=ROOT / 'outputs/warfarin_abc')
    p.add_argument('--font-file', type=Path, help='Optional local Times New Roman .ttf file')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Use a new output directory: ' + str(a.output))
    if a.run_dir:
        complete = a.run_dir / 'COMPLETE.json'
        if a.epoch == 'auto':
            if not complete.is_file():
                raise ValueError('Training is incomplete; use --epoch N to draw an explicitly completed epoch')
            info = json.loads(complete.read_text())
            epoch = int(info['best_epoch_selected_by_validation_only']['epoch'])
        else:
            epoch = int(a.epoch)
        directory = a.run_dir / 'epochs' / ('epoch_%04d' % epoch)
    elif a.epoch_dir:
        directory = a.epoch_dir
    else:
        if a.epoch not in ['auto', '20']:
            raise ValueError('The included reference excerpt contains epoch 20 only')
        directory = ROOT / 'reference_results/csil_epoch_0020'
    from prepare_inputs import prepare
    audit = prepare(directory, a.metddi_results, a.prepared, a.output / 'source_data')
    cmd = [sys.executable, str(ROOT / 'visualization/render.py'), '--data-dir', str(a.output / 'source_data'), '--output', str(a.output)]
    if a.font_file:
        cmd.extend(['--font-file', str(a.font_file)])
    subprocess.run(cmd, check=True)
    print(json.dumps(dict(status='passed', epoch=audit['epoch'], figure=str(a.output / 'warfarin_motif_plate_abc.png')), indent=2))


if __name__ == '__main__':
    main()
