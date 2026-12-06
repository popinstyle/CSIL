
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'engine'), str(ROOT / 'tests')]
from make_smoke_data import make_subset
from run_training import training_parser
import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    a = parser.parse_args()
    manifest = make_subset(ROOT / 'data/prepared', a.workdir / 'prepared')
    args = training_parser().parse_args([
        '--prepared', str(a.workdir / 'prepared'), '--output', str(a.workdir / 'results'),
        '--device', 'cpu', '--epochs', str(a.epochs), '--batch-size', '8', '--eval-batch-size', '4',
        '--drug-table-chunk', '16', '--num-conformers', '1', '--max-stereo-isomers', '1',
        '--hidden-dim', '32', '--atom-layers', '1', '--motif-layers', '1', '--cpu-threads', '2', '--log-every', '0'])
    train.run(args)
    summary = json.loads((args.output / 'training_summary.json').read_text())
    fingerprints = set()
    for epoch in range(1, a.epochs + 1):
        directory = args.output / 'epochs' / ('epoch_%04d' % epoch)
        center = train.read_csv(directory / 'center_sensitivity.csv')
        assert len(center) == 2
        assert len(train.read_csv(directory / 'motif_attention_changes.csv')) == 11
        assert len(train.read_csv(directory / 'motif_center_coupling.csv')) == 11
        assert len(train.read_csv(directory / 'condition_predictions.csv')) == 12
        audit = json.loads((directory / 'training_audit.json').read_text())
        assert audit['optimizer_steps'] == 2 and audit['sample_draws'] == 16
        fingerprints.add(audit['model_fingerprint_after'])
        assert len(list((directory / 'figures').glob('EU_*.svg'))) == 2
        assert len(list((directory / 'figures').glob('EU_*.png'))) == 2
        assert json.loads((directory / 'summary.json').read_text())['old_result_files_read'] is False
    assert len(fingerprints) == a.epochs
    before = train.digest(args.output / 'last.pt')
    args.resume = True
    train.run(args)
    assert train.digest(args.output / 'last.pt') == before
    train.write_json(a.workdir / 'VALIDATION.json', dict(status='passed', epochs=a.epochs,
        train_rows=16, validation_rows=8, test_rows=4, paired_groups=2,
        unique_weight_fingerprints=len(fingerprints), completed_resume_no_retraining=True,
        scope='Small real-data optimizer test; NOT the full 404 DDI experiment',
        full_formal_training_performed=False))


if __name__ == '__main__':
    main()
