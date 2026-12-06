#!/usr/bin/env python3

import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def config_arguments(training):
    arguments = []
    for name, value in training.items():
        if value is True:
            arguments.append('--' + name)
        elif value is False:
            if name == 'chiral_edge_features':
                arguments.append('--no_chiral_edge_features')
        elif value is not None:
            arguments.extend(['--' + name, str(value)])
    return arguments


def default_data_dir():
    if os.environ.get('DATA_DIR'):
        return Path(os.environ['DATA_DIR'])
    candidates = [
        ROOT / 'data' / 'task1_multiclass',
        ROOT.parent / 'data' / 'task1_multiclass',
        ROOT.parent.parent / 'outputs' / 'chiral_ddi_6952' / 'task1_multiclass',
    ]
    return next((p for p in candidates if (p / 'final.csv').is_file()), candidates[0])


def build_command(options, extra, config):
    command = [sys.executable, '-u', str(ROOT / 'train.py')]
    command += config_arguments(config['training'])
    command += ['--data_dir', str(options.data_dir), '--device', options.device,
                '--result_dir', str(options.result_dir)]
    command += extra
    if config['task'] != 'task4':
        command += ['--split_scenario', config['split_scenario']]
    if options.check_data:
        command.append('--dry_run')
    if options.help_training:
        command.append('--help')
    return command


def main(argv=None):
    config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(
        description='Run {} ({}) with config.json defaults. Extra training '
                    'arguments override those defaults.'.format(
                        config['task'], config['split_scenario']),
        allow_abbrev=False,
    )
    parser.add_argument('--data-dir', '--data_dir', type=Path, default=default_data_dir())
    parser.add_argument('--result-dir', '--result_dir', type=Path,
                        default=os.environ.get('RESULT_DIR'))
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu', 'mps', 'cuda:0', 'cuda:1'],
                        default=os.environ.get('DEVICE', 'cuda'))
    parser.add_argument('--gpu-id', default=os.environ.get(
        'GPU_ID', os.environ.get('CUDA_VISIBLE_DEVICES', '0')))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--print-command', action='store_true', help='Print only; no dependencies/data needed.')
    modes.add_argument('--check-data', '--dry-run', '--dry_run', action='store_true',
                       help='Audit all five folds in the scenario manifest; do not build graphs or train.')
    modes.add_argument('--help-training', action='store_true', help='Show the trainer options.')
    options, extra = parser.parse_known_args(argv)
    if any(arg == '--split_scenario' or arg.startswith('--split_scenario=') for arg in extra):
        parser.error('The split scenario is fixed by this task folder.')
    options.data_dir = options.data_dir.expanduser().resolve()
    if options.result_dir is None:
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        options.result_dir = ROOT / 'results' / (stamp + '_' + str(os.getpid()))
    options.result_dir = options.result_dir.expanduser().resolve()
    command = build_command(options, extra, config)
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = options.gpu_id
    print('Task: {} | scenario: {}'.format(config['task'], config['split_scenario']), flush=True)
    print('CUDA_VISIBLE_DEVICES={} {}'.format(shlex.quote(options.gpu_id), shlex.join(command)), flush=True)
    if options.print_command:
        return 0
    if options.help_training:
        return subprocess.call(command, env=environment)
    missing = [str(options.data_dir / name) for name in ['final.csv', 'two_drugs.txt']
               if not (options.data_dir / name).is_file()]
    if missing:
        parser.error('Missing data: {}. Set DATA_DIR or --data-dir.'.format(', '.join(missing)))
    if options.check_data:
        return subprocess.call(command, env=environment)
    if options.result_dir.exists() and any(options.result_dir.iterdir()):
        parser.error('Result directory is not empty; choose a new --result-dir: {}'.format(options.result_dir))
    options.result_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        'task': config['task'], 'split_scenario': config['split_scenario'],
        'inter_drug_coattention': config['inter_drug_coattention'],
        'preset': config['training'], 'command': command,
        'cuda_visible_devices': options.gpu_id,
        'python': sys.version,
        'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'RUNNING',
    }
    record = options.result_dir / 'launch.json'
    record.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    started = time.monotonic()
    return_code = 1
    try:
        with (options.result_dir / 'train.log').open('w', encoding='utf-8') as log:
            with subprocess.Popen(command, env=environment, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end='', flush=True)
                return_code = process.wait()
    finally:
        metadata['status'] = 'DONE' if return_code == 0 else 'FAILED'
        metadata['return_code'] = return_code
        metadata['elapsed_seconds'] = time.monotonic() - started
        record.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return return_code


if __name__ == '__main__':
    sys.exit(main())
