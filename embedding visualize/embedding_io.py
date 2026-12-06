
import hashlib
import json
from pathlib import Path

import numpy as np


def collect_outputs(loader, net, loss_function, chunk_size, capture=False):
    import torch
    net.eval()
    net.build_drug_table(chunk_size=chunk_size)
    logits, embeddings = [], []
    handle = None
    if capture:
        handle = net.classifier.register_forward_pre_hook(
            lambda _module, inputs: embeddings.append(inputs[0].detach().float().cpu().clone()))
    try:
        with torch.no_grad():
            device = next(net.parameters()).device
            for pairs, _ in loader:
                logits.append(loss_function.mask_logits(net(pairs.to(device, non_blocking=True))).cpu())
    finally:
        if handle is not None:
            handle.remove()
        net.clear_drug_table()
    output = torch.cat(logits, dim=0)
    return (output, torch.cat(embeddings, dim=0)) if capture else output


def analysis_indices(labels, source_rows, seed=0, max_per_class=50, max_total=5000):
    
    labels, source_rows = np.asarray(labels), np.asarray(source_rows)
    classes, counts = np.unique(labels, return_counts=True)
    eligible = classes[counts >= 2]
    if len(eligible) < 2:
        return np.empty(0, dtype=np.int64)
    quota = min(int(max_per_class), int(max_total) // len(eligible))
    if quota < 2:
        raise ValueError("Sampling limits must allow at least two rows per eligible class")
    chosen = []
    for label in eligible:
        positions = np.flatnonzero(labels == label)
        positions = positions[np.argsort(source_rows[positions], kind="stable")]
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(label)]))
        chosen.extend(rng.choice(positions, size=min(quota, len(positions)), replace=False).tolist())
    chosen = np.asarray(chosen, dtype=np.int64)
    return chosen[np.argsort(source_rows[chosen], kind="stable")]


def representation_metrics(embedding, labels, source_rows, seed=0, max_per_class=50, max_total=5000):
    from sklearn.metrics import pairwise_distances
    x = np.asarray(embedding, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    rows = np.asarray(source_rows, dtype=np.int64)
    if x.ndim != 2 or len(x) != len(y) or len(y) != len(rows) or not np.isfinite(x).all():
        raise ValueError("Embeddings, labels and row identities must be finite and aligned")
    if len(np.unique(rows)) != len(rows):
        raise ValueError("Source rows must be unique within a fold")
    selected = analysis_indices(y, rows, seed, max_per_class, max_total)
    classes, counts = np.unique(y, return_counts=True)
    result = dict(status="ok" if len(selected) else "insufficient_classes_with_two_samples",
        space="classifier_input", normalization="row_L2", distance="euclidean",
        aggregation="equal_weight_per_true_class", labels="ground_truth",
        seed=int(seed), max_per_class=int(max_per_class), max_total=int(max_total),
        total_test_rows=len(y), sampled_rows=len(selected),
        excluded_singleton_classes=classes[counts == 1].tolist(),
        sample_source_rows_sha256=hashlib.sha256(rows[selected].astype("<i8").tobytes()).hexdigest(),
        zero_norm_test_rows=int((np.linalg.norm(x, axis=1) <= 1e-12).sum()),
        within_class_distance_macro=None, silhouette_macro=None,
        within_nearest_class_ratio_macro=None, neighbor_label_purity_macro=None,
        per_class=[])
    if not len(selected):
        return result, selected
    x, y = x[selected], y[selected]
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    distances = pairwise_distances(x, metric="euclidean")
    np.fill_diagonal(distances, 0.0)
    class_ids = np.unique(y)
    groups = [np.flatnonzero(y == c) for c in class_ids]
    class_means = np.column_stack([distances[:, group].mean(axis=1) for group in groups])
    nearest = distances.copy()
    np.fill_diagonal(nearest, np.inf)
    k = min(15, len(y) - 1)
    neighbors = np.argsort(nearest, axis=1, kind="stable")[:, :k]
    purity = (y[neighbors] == y[:, None]).mean(axis=1)
    for col, (label, group) in enumerate(zip(class_ids, groups)):
        a = class_means[group, col] * len(group) / (len(group) - 1)
        b = np.delete(class_means[group], col, axis=1).min(axis=1)
        silhouette = np.divide(b - a, np.maximum(a, b), out=np.zeros_like(a), where=np.maximum(a, b) > 0)
        ratios = np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
        result["per_class"].append(dict(class_index=int(label), map_label=int(label) + 1,
            sample_count=len(group), within_class_distance=float(a.mean()),
            silhouette=float(silhouette.mean()),
            within_nearest_class_ratio=float(ratios.mean()) if np.isfinite(ratios).all() else None,
            neighbor_label_purity=float(purity[group].mean())))
    for key in ("within_class_distance", "silhouette", "within_nearest_class_ratio", "neighbor_label_purity"):
        values = [r[key] for r in result["per_class"]]
        result[key + "_macro"] = float(np.mean(values)) if all(v is not None for v in values) else None
    result["neighbor_k"] = k
    return result, selected


def save_test_embeddings(fold_dir, embedding, labels, source_rows, pair_indices, drug_ids,
                         supported_classes, training_class_counts, metadata,
                         seed=0, max_per_class=50, max_total=5000):
    fold_dir = Path(fold_dir)
    x = np.asarray(embedding, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    metrics, selected = representation_metrics(x, labels, source_rows, seed, max_per_class, max_total)
    target = fold_dir / "pair_embeddings.npz"
    temporary = target.with_suffix(".npz.tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f, embedding=x, labels=labels, map_labels=labels + 1,
            source_rows=np.asarray(source_rows, dtype=np.int64),
            pair_indices=np.asarray(pair_indices, dtype=np.int64), drug_ids=np.asarray(drug_ids, dtype=str),
            supported_test_mask=np.asarray(supported_classes, dtype=bool)[labels],
            training_class_counts=np.asarray(training_class_counts, dtype=np.int64),
            analysis_indices=selected)
    temporary.replace(target)
    manifest = dict(metadata, format_version=1, representation="classifier_input_concat_za_zb",
        embedding_dimension=int(x.shape[1]), test_rows=int(x.shape[0]),
        evaluation_mode=True, weights_saved=bool(metadata.get("weights_saved", False)), split="test",
        label_mapping="class_index = final.csv Map - 1", sampling=metrics)
    for name, payload in (("embedding_metrics.json", metrics), ("embedding_manifest.json", manifest)):
        tmp = fold_dir / (name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(fold_dir / name)
