
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULT_FILES = ('motif_attention_changes.csv', 'center_sensitivity.csv', 'motif_center_coupling.csv',
                'paired_topk_transitions.csv', 'cohort_statistics.csv', 'motif_mask_effects.csv')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def verify_prepared(path):
    manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['protocol'] != 'chiral_anchor_attention_holdout':
        raise ValueError('Wrong prepared-data protocol')
    for name, expected in manifest['prepared_sha256'].items():
        if digest(path / name) != expected:
            raise ValueError('Prepared data changed: ' + name)
    supervised = read_csv(path / 'supervised_rows.csv')
    tests = read_csv(path / 'test_pairs.csv')
    excluded = {r['drug_id'] for r in read_csv(path / 'excluded_drugs.csv')}
    if any(r[k] in excluded for r in supervised for k in ('drugA', 'drugB')):
        raise ValueError('An excluded anchor is present in train or validation')
    train_keys = {tuple(sorted((r['drugA'], r['drugB']))) for r in supervised if r['partition'] == 'train'}
    val_keys = {tuple(sorted((r['drugA'], r['drugB']))) for r in supervised if r['partition'] == 'validation'}
    test_keys = {tuple(sorted((r['drugA'], r['drugB']))) for r in tests}
    if train_keys & val_keys or (train_keys | val_keys) & test_keys:
        raise ValueError('An unordered DDI pair overlaps between partitions')
    if not train_keys or not val_keys or not test_keys:
        raise ValueError('All three partitions must be nonempty')
    from subset_protocol import validate_subset, SCOPE
    if manifest['test_scope'] != SCOPE:
        raise ValueError('This package requires the C_affects_anchor subset; use its prepared/ directory')
    validate_subset(read_csv(path / 'test_comparisons.csv'), tests,
                    exact_counts=not manifest.get('smoke_test_only', False))
    return manifest


def load_core():
    spec = importlib.util.spec_from_file_location('chiral_attention_training_core', ROOT / 'training_core.py')
    core = importlib.util.module_from_spec(spec)
    previous = sys.argv
    try:
        sys.argv = [str(ROOT / 'training_core.py')]
        spec.loader.exec_module(core)
    finally:
        sys.argv = previous
    core.load_training_dependencies()
    return core


def cpu_state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def state_fingerprint(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def trainable_fingerprint(net):
    return state_fingerprint({name: p for name, p in net.named_parameters() if p.requires_grad})


def atomic_save(obj, path, torch):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def sampler_generator(loader):
    generator = getattr(loader.sampler, 'generator', None)
    if generator is None:
        generator = getattr(loader, 'generator', None)
    if generator is None:
        raise RuntimeError('Training sampler has no restorable generator')
    return generator


def capture_rng(torch, loader, device):
    return {'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
            'torch_rng': torch.get_rng_state(), 'sampler_rng': sampler_generator(loader).get_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
            'mps_rng': torch.mps.get_rng_state() if device.type == 'mps' and hasattr(torch.mps, 'get_rng_state') else None}


def restore_rng(saved, torch, loader, device):
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])
    torch.set_rng_state(saved['torch_rng'])
    sampler_generator(loader).set_state(saved['sampler_rng'])
    if device.type == 'cuda' and saved['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
    if device.type == 'mps' and saved.get('mps_rng') is not None:
        torch.mps.set_rng_state(saved['mps_rng'])


def verify_epoch_outputs(output, epochs):
    import torch
    index = []
    previous_parameters = None
    for epoch in range(1, epochs + 1):
        directory = output / 'epochs' / ('epoch_%04d' % epoch)
        complete = directory / 'complete.json'
        if not complete.is_file():
            raise RuntimeError('Missing completed attention evaluation: ' + str(directory))
        marker = json.loads(complete.read_text(encoding='utf-8'))
        if marker.get('epoch') != epoch:
            raise RuntimeError('Epoch completion marker does not match its directory')
        for name, expected in marker['artifacts_sha256'].items():
            if digest(directory / name) != expected:
                raise RuntimeError('Epoch artifact changed: ' + str(directory / name))
        snapshot_path = output / 'checkpoints' / ('epoch_%04d.pt' % epoch)
        snapshot = torch.load(snapshot_path, map_location='cpu', weights_only=False)
        fingerprint = state_fingerprint(snapshot['state_dict'])
        if snapshot['epoch'] != epoch or snapshot['model_fingerprint'] != fingerprint or marker['model_fingerprint'] != fingerprint:
            raise RuntimeError('Checkpoint and attention results do not use the same epoch weights')
        audit = json.loads((directory / 'training_audit.json').read_text(encoding='utf-8'))
        if (audit['epoch'] != epoch or audit['optimizer_steps'] <= 0 or audit['sample_draws'] <= 0
                or not audit['parameters_changed'] or audit['model_fingerprint_after'] != fingerprint
                or audit['parameters_before'] == audit['parameters_after']):
            raise RuntimeError('Epoch has no verified parameter update: ' + str(epoch))
        if previous_parameters is not None and audit['parameters_before'] != previous_parameters:
            raise RuntimeError('Epoch training does not continue from the preceding epoch weights')
        previous_parameters = audit['parameters_after']
        for result in RESULT_FILES:
            path = directory / result
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError('Missing epoch result: ' + str(path))
            index.append({'epoch': epoch, 'result': result, 'path': str(path.relative_to(output)), 'sha256': digest(path)})
    return index


def run(a):
    if a.epochs < 1 or min(a.batch_size, a.eval_batch_size, a.drug_table_chunk) < 1:
        raise ValueError('Epoch and batch sizes must be positive')
    if not 0 <= a.sampler_power <= 1:
        raise ValueError('sampler-power must be in [0, 1]')
    prepared, output = a.prepared.resolve(), a.output.resolve()
    manifest = verify_prepared(prepared)
    print('Prepared data verified: train=%d, validation=%d, test DDI=%d; actual optimizer training enabled.' %
          (manifest['train_rows'], manifest['validation_rows'], manifest['test_rows']), flush=True)
    try:
        import torch
        from rdkit import rdBase
        from attention_utils import load_model_module
        from analysis_epoch import evaluate_epoch
        core = load_core()
    except ImportError as exc:
        raise RuntimeError('Training dependencies missing. Install requirements.txt in the training environment. ' + str(exc)) from exc
    for name, value in dict(seed=a.seed, batch_size=a.batch_size, epoches=a.epochs,
                            lr=a.lr, min_lr=min(a.min_lr, a.lr), warmup_epochs=a.warmup_epochs,
                            patience=0, eval_every=1, device=a.device, event_num=manifest['event_num'],
                            drug_table_chunk=a.drug_table_chunk, infer_logit_adjust=a.infer_logit_adjust,
                            sampler_power=a.sampler_power, deterministic=a.deterministic).items():
        setattr(core.args, name, value)
    core.setup_seed()
    device = core.resolve_device()
    if a.cpu_threads:
        torch.set_num_threads(a.cpu_threads)
    graph_rows = read_csv(prepared / 'graph_drugs.csv')
    ids = [r['drug_id'] for r in graph_rows]
    lookup = {drug_id: i for i, drug_id in enumerate(ids)}
    if len(lookup) != len(ids):
        raise ValueError('Duplicate graph drug IDs')
    supervised = read_csv(prepared / 'supervised_rows.csv')
    tests = read_csv(prepared / 'test_pairs.csv')
    comparisons = read_csv(prepared / 'test_comparisons.csv')
    split = {role: [r for r in supervised if r['partition'] == role] for role in ('train', 'validation')}
    arrays = {role: (torch.tensor([[lookup[r['drugA']], lookup[r['drugB']]] for r in rr], dtype=torch.long),
                     torch.tensor([int(r['Map']) - 1 for r in rr], dtype=torch.long)) for role, rr in split.items()}
    code_files = ('train.py', 'prepare.py', 'epoch_attention.py', 'modeltask1 2.py',
                  'training_core.py', 'attention_utils.py', 'feature_evidence.py',
                  'smarts_evaluation.py', 'smarts_registry.json', 'subset_protocol.py',
                  'substructure_evaluation.py', '../substructure_core.py', '../substructure_registry.json',
                  '../analysis_epoch.py', '../interventions.py', '../statistics_utils.py', '../figures.py', '../run_training.py')
    identity = {
        'prepared_manifest_sha256': digest(prepared / 'manifest.json'),
        'code_sha256': {name: digest(ROOT / name) for name in code_files},
        'config': {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(a).items() if k != 'resume'},
        'runtime': {'python': sys.version, 'torch': torch.__version__, 'rdkit': rdBase.rdkitVersion, 'numpy': np.__version__,
                    'matplotlib': __import__('matplotlib').__version__, 'pillow': __import__('PIL').__version__},
    }
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / 'run_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Data, code, runtime or settings changed; use a new output directory')
    if not a.resume and ((output / 'pending.pt').exists() or (output / 'last.pt').exists()):
        raise FileExistsError('Training exists; use --resume or a new output directory')
    write_json(identity_path, identity)
    if (output / 'COMPLETE.json').exists():
        verify_epoch_outputs(output, a.epochs)
        print('All requested epochs and intervention results already exist:', output, flush=True)
        return

    model = load_model_module()
    cache_path = a.graph_cache.resolve() if a.graph_cache else output / 'graph_cache.pt'
    print('Preparing molecular graphs/conformers before epoch 1; graph cache: ' + str(cache_path), flush=True)
    store = model.load_or_build_graph_store(
        prepared / 'graph_drugs.csv', ids, cache_path, seed=a.seed,
        num_conformers=a.num_conformers, max_stereo_isomers=a.max_stereo_isomers,
        chiral_edge_features=a.chiral_edge_features, determinant_channels='full')
    graph_identity = {'settings': store.metadata['explain_graph_settings'], 'sha256': digest(cache_path),
                      'drug_ids': ids, 'path': str(cache_path)}
    graph_identity_path = output / 'graph_identity.json'
    if graph_identity_path.exists() and json.loads(graph_identity_path.read_text()) != graph_identity:
        raise ValueError('The molecular graph cache changed since the run began')
    write_json(graph_identity_path, graph_identity)
    store.prepare_device_cache(device if device.type == 'cuda' else torch.device('cpu'))
    model_kwargs = dict(event_num=manifest['event_num'], hidden_dim=a.hidden_dim, atom_layers=a.atom_layers,
                        motif_layers=a.motif_layers, heads=4, coattention_dim=32, dropout=.1)
    net = model.CSIL(store, **model_kwargs).to(device)
    train_x, train_y = arrays['train']
    val_x, val_y = arrays['validation']
    loss = core.LongTailedCrossEntropy(train_y.numpy(), manifest['event_num'], device, sampler_power=a.sampler_power)
    loader = core._make_train_loader(train_x, train_y, np.bincount(train_y.numpy(), minlength=manifest['event_num']), device.type == 'cuda', 1)
    validation_loader = core.DataLoader(core.TensorDataset(val_x, val_y), batch_size=a.eval_batch_size, shuffle=False)
    optimizer = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=core.args.weigh_decay)
    history, start, best = [], 1, None
    pending = None
    resume_path = output / 'pending.pt' if (output / 'pending.pt').exists() else output / 'last.pt'
    if a.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location='cpu', weights_only=False)
        if saved['identity'] != identity or saved['graph_identity'] != graph_identity:
            raise ValueError('Resume identity mismatch')
        net.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        history, best = saved['history'], saved['best']
        restore_rng(saved, torch, loader, device)
        if saved['phase'] == 'pending_evaluation':
            start, pending = saved['epoch'], saved
        else:
            start = saved['epoch'] + 1
        print('Resume phase=%s next_epoch=%d' % (saved['phase'], start), flush=True)

    write_json(output / 'training_history.json', history)

    checkpoint_dir = output / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    metadata_cache = {}
    for epoch in range(start, a.epochs + 1):
        if pending is None:
            begin = time.monotonic()
            parameters_before = trainable_fingerprint(net)
            optimizer_steps = 0
            learning_rate = core._set_epoch_learning_rate(optimizer, epoch - 1)
            net.clear_drug_table()
            net.train()
            print('epoch=%d/%d stage=TRAIN learning_rate=%.8g' % (epoch, a.epochs, learning_rate), flush=True)
            total, count = 0., 0
            for step, (batch, labels) in enumerate(loader, 1):
                batch, labels = batch.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                objective = loss(net(batch), labels)
                if not torch.isfinite(objective):
                    raise FloatingPointError('Nonfinite training loss')
                objective.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                optimizer.step()
                optimizer_steps += 1
                total += float(objective.detach()) * len(labels)
                count += len(labels)
                if a.log_every and step % a.log_every == 0:
                    print('epoch=%d batch=%d/%d loss=%.6f' % (epoch, step, len(loader), total / count), flush=True)
            parameters_after = trainable_fingerprint(net)
            if optimizer_steps == 0 or parameters_before == parameters_after:
                raise RuntimeError('No trainable parameter update occurred in epoch %d' % epoch)
            print('epoch=%d stage=VALIDATE optimizer_steps=%d sample_draws=%d parameters_changed=True' %
                  (epoch, optimizer_steps, count), flush=True)
            logits = core._collect_masked_logits(validation_loader, net, loss)
            metrics = core._metrics_from_logits(logits, val_y.numpy(), loss)
            if trainable_fingerprint(net) != parameters_after:
                raise RuntimeError('Validation changed the trained model parameters')
            record = {'fold': 1, 'epoch': epoch, 'train_loss': total / count, 'learning_rate': learning_rate,
                      'validation': metrics, 'training_validation_seconds': time.monotonic() - begin}
            if best is None or metrics['macro_f1'] > best['macro_f1'] + 1e-8 or (
                    abs(metrics['macro_f1'] - best['macro_f1']) <= 1e-8 and metrics['loss'] < best['loss']):
                best = {'epoch': epoch, 'macro_f1': metrics['macro_f1'], 'loss': metrics['loss']}
            state = cpu_state(net)
            training_audit = dict(epoch=epoch, optimizer_steps=optimizer_steps, sample_draws=count,
                parameters_before=parameters_before, parameters_after=parameters_after,
                parameters_changed=True, model_fingerprint_after=state_fingerprint(state),
                evaluation_source='live model after this epoch optimizer updates; no saved attention input')
            record['training_audit'] = training_audit
            pending = {'phase': 'pending_evaluation', 'identity': identity, 'graph_identity': graph_identity,
                       'state_dict': state, 'model_fingerprint': state_fingerprint(state), 'optimizer': optimizer.state_dict(),
                       'training_audit': training_audit,
                       'epoch': epoch, 'history': history, 'best': best, 'epoch_record': record,
                       **capture_rng(torch, loader, device)}
            atomic_save(pending, output / 'pending.pt', torch)
            atomic_save({'format': 'chiral-anchor-attention-epoch-v1', 'epoch': epoch, 'state_dict': state,
                         'model_fingerprint': pending['model_fingerprint'], 'model_kwargs': model_kwargs,
                         'supported_classes': loss.supported.cpu(), 'inference_bias': torch.as_tensor(loss.inference_bias).cpu(),
                         'prepared_manifest_sha256': identity['prepared_manifest_sha256'],
                         'graph_identity': graph_identity}, checkpoint_dir / ('epoch_%04d.pt' % epoch), torch)
        epoch_checkpoint = checkpoint_dir / ('epoch_%04d.pt' % epoch)
        if not epoch_checkpoint.exists():
            atomic_save({'format': 'chiral-anchor-attention-epoch-v1', 'epoch': epoch,
                         'state_dict': pending['state_dict'], 'model_fingerprint': pending['model_fingerprint'],
                         'model_kwargs': model_kwargs, 'supported_classes': loss.supported.cpu(),
                         'inference_bias': torch.as_tensor(loss.inference_bias).cpu(),
                         'prepared_manifest_sha256': identity['prepared_manifest_sha256'],
                         'graph_identity': graph_identity}, epoch_checkpoint, torch)
        evaluation_begin = time.monotonic()
        print('epoch=%d stage=EXPLAIN current_epoch_weights=%s' % (epoch, pending['model_fingerprint'][:12]), flush=True)
        evaluation = evaluate_epoch(
            net, tests, comparisons, lookup, output, epoch,
            batch_size=a.eval_batch_size, chunk_size=a.drug_table_chunk,
            supported_classes=loss.supported, inference_bias=loss.inference_bias,
            metadata_cache=metadata_cache, save_matrices=True, model_fingerprint=pending['model_fingerprint'],
            training_audit=pending['training_audit'], smoke_test_only=bool(manifest.get('smoke_test_only', False)))
        if trainable_fingerprint(net) != pending['training_audit']['parameters_after']:
            raise RuntimeError('Interpretability evaluation changed the trained model parameters')
        if getattr(net, '_drug_table', None) is not None:
            raise RuntimeError('Attention evaluation left a stale encoding cache')
        restore_rng(pending, torch, loader, device)
        record = dict(pending['epoch_record'], attention=evaluation,
                      evaluation_seconds=time.monotonic() - evaluation_begin)
        history = history + [record]
        saved = dict(pending, phase='completed', history=history, **capture_rng(torch, loader, device))
        atomic_save(saved, output / 'last.pt', torch)
        (output / 'pending.pt').unlink()
        pending = None
        write_json(output / 'training_history.json', history)
        print(json.dumps({'epoch': epoch, 'train_loss': record['train_loss'], 'validation': record['validation'],
                          'optimizer_steps': record['training_audit']['optimizer_steps'], 'parameters_changed': True,
                          'best_validation_epoch': best['epoch'], 'attention_directory': 'epochs/epoch_%04d' % epoch}), flush=True)

    if len(history) != a.epochs or [r['epoch'] for r in history] != list(range(1, a.epochs + 1)):
        raise RuntimeError('Not all requested epochs completed')
    write_json(output / 'training_history.json', history)
    index = verify_epoch_outputs(output, a.epochs)
    with (output / 'epoch_result_index.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index[0]))
        writer.writeheader()
        writer.writerows(index)
    summary = {'status': 'complete', 'folds': 1, 'epochs_completed': a.epochs, 'primary_result_tables': len(index),
               'train_rows': len(train_y), 'validation_rows': len(val_y), 'test_ddi_rows': len(tests),
               'test_comparison_groups': len(comparisons), 'best_epoch_selected_by_validation_only': best,
               'best_checkpoint': 'checkpoints/epoch_%04d.pt' % best['epoch'],
               'early_stopping': False, 'test_results_used_for_selection': False,
               'every_epoch_has_verified_training_update': True,
               'smoke_test_only': bool(manifest.get('smoke_test_only', False)),
               'supported_Map_labels': (torch.nonzero(loss.supported, as_tuple=False).flatten().cpu().numpy() + 1).tolist(),
               'interpretation': 'Controlled center R/S sensitivity and motif representation interactions; not atom attribution or biological enzyme causality.'}
    write_json(output / 'training_summary.json', summary)
    write_json(output / 'COMPLETE.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, default=ROOT / 'prepared')
    p.add_argument('--output', type=Path, default=ROOT / 'results')
    p.add_argument('--device', default='cuda')
    p.add_argument('--folds', type=int, choices=[1], default=1)
    p.add_argument('--epochs', type=int, default=20, help='No early stopping; every epoch computes fresh mirror/midpoint/motif-mask interventions and figures')
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--drug-table-chunk', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--min-lr', type=float, default=1e-5)
    p.add_argument('--warmup-epochs', type=int, default=3)
    p.add_argument('--sampler-power', type=float, default=.15)
    p.add_argument('--infer-logit-adjust', choices=['none', 'auto'], default='auto')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num-conformers', type=int, default=5)
    p.add_argument('--max-stereo-isomers', type=int, default=4)
    p.add_argument('--hidden-dim', type=int, choices=[32, 64, 96, 128], default=128)
    p.add_argument('--atom-layers', type=int, default=3)
    p.add_argument('--motif-layers', type=int, default=2)
    p.add_argument('--chiral-edge-features', action='store_true')
    p.add_argument('--graph-cache', type=Path)
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--cpu-threads', type=int, default=0)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--resume', action='store_true')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
