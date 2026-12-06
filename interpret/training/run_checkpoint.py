
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
import torch
from train import digest, read_csv, state_fingerprint, verify_prepared, write_json
from attention_utils import load_model_module
from analysis_epoch import evaluate_epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--graph-cache', type=Path, required=True)
    p.add_argument('--prepared', type=Path, default=ROOT / 'data/prepared')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--cpu-threads', type=int, default=0)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Use a new analysis directory')
    manifest = verify_prepared(a.prepared)
    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    fingerprint = state_fingerprint(ckpt['state_dict'])
    if fingerprint != ckpt['model_fingerprint']:
        raise ValueError('Checkpoint fingerprint mismatch')
    if digest(a.prepared / 'manifest.json') != ckpt['prepared_manifest_sha256']:
        raise ValueError('Checkpoint and prepared cohort do not match')
    if digest(a.graph_cache) != ckpt['graph_identity']['sha256']:
        raise ValueError('Use the exact graph cache paired with this checkpoint')
    payload = torch.load(a.graph_cache, map_location='cpu', weights_only=False)
    if payload['drug_ids'] != ckpt['graph_identity']['drug_ids'] or payload['settings'] != ckpt['graph_identity']['settings']:
        raise ValueError('Graph input identity mismatch')
    model = load_model_module()
    store = model.MolecularGraphStore(payload['drug_ids'], payload['graphs'],
        dict(payload.get('metadata', {}), explain_graph_settings=payload['settings']))
    if a.cpu_threads:
        torch.set_num_threads(a.cpu_threads)
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    net = model.CSIL(store, **ckpt['model_kwargs']).to(device)
    net.load_state_dict(ckpt['state_dict'], strict=True)
    net.eval()
    a.output.mkdir(parents=True)
    provenance = dict(checkpoint_sha256=digest(a.checkpoint), graph_cache_sha256=digest(a.graph_cache),
        prepared_manifest_sha256=digest(a.prepared / 'manifest.json'), epoch=ckpt['epoch'],
        torch=torch.__version__, python=sys.version, model_fingerprint=fingerprint,
        code_sha256={str(q.relative_to(ROOT)): digest(q) for q in ROOT.rglob('*.py')},
        old_attention_and_prediction_files_read=False,
        registry_sha256=digest(ROOT / 'substructure_registry.json'))
    write_json(a.output / 'analysis_identity.json', provenance)
    evaluate_epoch(net, read_csv(a.prepared / 'test_pairs.csv'), read_csv(a.prepared / 'test_comparisons.csv'),
        {d: i for i, d in enumerate(store.drug_ids)}, a.output, ckpt['epoch'], batch_size=a.batch_size,
        supported_classes=ckpt['supported_classes'], inference_bias=ckpt['inference_bias'],
        model_fingerprint=fingerprint, smoke_test_only=manifest.get('smoke_test_only', False))
    if state_fingerprint(net.state_dict()) != fingerprint:
        raise RuntimeError('Analysis altered model weights')
    write_json(a.output / 'COMPLETE.json', dict(status='complete', **provenance))


if __name__ == '__main__':
    main()
