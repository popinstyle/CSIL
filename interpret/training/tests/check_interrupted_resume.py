
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'engine'), str(ROOT / 'tests')]
import torch
import analysis_epoch
import train
from make_smoke_data import make_subset
from run_training import training_parser


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workdir', type=Path, required=True)
    a = p.parse_args()
    make_subset(ROOT / 'data/prepared', a.workdir / 'prepared')
    args = training_parser().parse_args([
        '--prepared', str(a.workdir / 'prepared'), '--output', str(a.workdir / 'results'),
        '--device', 'cpu', '--epochs', '2', '--batch-size', '8', '--eval-batch-size', '4',
        '--drug-table-chunk', '16', '--num-conformers', '1', '--max-stereo-isomers', '1',
        '--hidden-dim', '32', '--atom-layers', '1', '--motif-layers', '1', '--cpu-threads', '2', '--log-every', '0'])
    original = analysis_epoch.evaluate_epoch
    def interrupted(*pos, **kw):
        staging = args.output / 'epochs/.epoch_0001.pending'
        staging.mkdir(parents=True)
        (staging / 'incomplete.txt').write_text('Injected partial output for recovery check')
        raise RuntimeError('injected evaluation interruption')
    analysis_epoch.evaluate_epoch = interrupted
    try:
        try:
            train.run(args)
        except RuntimeError as exc:
            assert str(exc) == 'injected evaluation interruption'
        else:
            raise AssertionError('Fault injection did not fire')
    finally:
        analysis_epoch.evaluate_epoch = original
    pending = torch.load(args.output / 'pending.pt', weights_only=False, map_location='cpu')
    assert pending['phase'] == 'pending_evaluation'
    original_audit = pending['training_audit']
    (args.output / 'checkpoints/epoch_0001.pt').unlink()
    args.resume = True
    train.run(args)
    recovered = json.loads((args.output / 'epochs/epoch_0001/training_audit.json').read_text())
    assert recovered == original_audit, 'Pending epoch trained twice'
    assert (args.output / 'checkpoints/epoch_0001.pt').is_file()
    assert not (args.output / 'epochs/.epoch_0001.pending').exists()
    assert not (args.output / 'pending.pt').exists()
    train.write_json(a.workdir / 'VALIDATION.json', dict(status='passed',
        pending_epoch_not_retrained=True, missing_snapshot_recovered=True,
        incomplete_evaluation_replaced=True, following_epoch_completed=True))


if __name__ == '__main__':
    main()
