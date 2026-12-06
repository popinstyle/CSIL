
import hashlib
import json
import os
from pathlib import Path
import platform

import torch

from task_profiles import model_module


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def feature_dimensions(store):
    return {key: int(getattr(store, key + "_feature_dim"))
            for key in ("atom", "edge", "motif", "chiral")}


def checkpoint_context_from_args(args, store, config):
    
    cache = Path(args.graph_cache).resolve()
    return dict(
        model_profile=config.get("model_profile", "legacy"),
        model_kwargs=dict(event_num=args.event_num, hidden_dim=args.embedding_num,
            atom_layers=args.atom_layers, motif_layers=args.motif_layers,
            heads=args.attention_heads, coattention_dim=args.coattention_dim,
            dropout=args.dropout, ablation_arm=args.ablation_arm),
        config=config,
        graph_cache=dict(absolute_path=str(cache), sha256=file_sha256(cache),
            feature_dimensions=feature_dimensions(store)),
        runtime=dict(python=platform.python_version(), torch=str(torch.__version__)),
    )


def save_final_model(fold_dir, net, context, supported_classes, inference_bias,
                     class_counts, metadata):
    
    if context is None:
        raise ValueError("Saving weights requires a graph-cache/config context")
    fold_dir = Path(fold_dir).resolve()
    fold_dir.mkdir(parents=True, exist_ok=True)
    graph_reference = dict(context["graph_cache"])
    graph_reference["relative_path"] = os.path.relpath(graph_reference["absolute_path"], fold_dir)
    payload = dict(format_version=1, artifact_role="final_evaluation_model",
        state_dict={key: value.detach().cpu().clone() for key, value in net.state_dict().items()},
        model_kwargs=dict(context["model_kwargs"]), config=dict(context["config"]),
        model_profile=context.get("model_profile", "legacy"),
        graph_cache=graph_reference, drug_ids=list(net.graph_store.drug_ids),
        supported_classes=torch.as_tensor(supported_classes).detach().bool().cpu().clone(),
        inference_bias=torch.as_tensor(inference_bias).detach().float().cpu().clone(),
        class_counts=torch.as_tensor(class_counts).detach().cpu().clone(),
        unsupported_logit_value=-1e4, label_mapping="class_index = final.csv Map - 1",
        metadata=dict(metadata), runtime=context["runtime"],
        training_stage="refit_full_train" if metadata["refitted"] else "best_validation",
        optimizer_saved=False)
    target = fold_dir / "model.pt"
    temporary = target.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(target)
    manifest = {key: payload[key] for key in (
        "format_version", "artifact_role", "model_profile", "model_kwargs", "graph_cache", "metadata",
        "runtime", "training_stage", "optimizer_saved", "label_mapping")}
    manifest.update(model_file=target.name, model_sha256=file_sha256(target),
        source_sha256=context["config"]["source_sha256"],
        representation="classifier_input_concat_za_zb",
        embedding_dimension=2 * context["model_kwargs"]["hidden_dim"])
    temporary = fold_dir / "checkpoint_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(fold_dir / "checkpoint_manifest.json")
    return target


def load_saved_model(checkpoint_path, device="cpu", graph_cache=None):
    
    path = Path(checkpoint_path).expanduser().resolve()
    manifest_path = path.with_name("checkpoint_manifest.json")
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if file_sha256(path) != manifest["model_sha256"]:
            raise ValueError("Model fingerprint mismatch: " + str(path))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != 1 or saved.get("artifact_role") != "final_evaluation_model":
        raise ValueError("Unsupported final-model checkpoint format")
    reference = saved["graph_cache"]
    candidates = ([Path(graph_cache).expanduser()] if graph_cache is not None else
                  [path.parent / reference["relative_path"], Path(reference["absolute_path"])])
    cache = next((p.resolve() for p in candidates if p.is_file()), None)
    if cache is None:
        raise FileNotFoundError("Keep _graph_cache with the result tree, or pass graph_cache='/path/to/ensemble.pt'")
    if file_sha256(cache) != reference["sha256"]:
        raise ValueError("Graph cache fingerprint mismatch: " + str(cache))
    inputs = torch.load(cache, map_location="cpu", weights_only=False)
    if not inputs.get("complete", True) or inputs["drug_ids"] != saved["drug_ids"]:
        raise ValueError("Graph cache drug order or completeness differs from training")
    model_types = model_module(saved.get("model_profile", saved["config"].get("model_profile", "legacy")))
    store = model_types.MolecularGraphStore(inputs["drug_ids"], inputs["graphs"], inputs.get("metadata", {}))
    if feature_dimensions(store) != reference["feature_dimensions"]:
        raise ValueError("Graph feature dimensions differ from training")
    with torch.random.fork_rng(devices=[]):
        net = model_types.CSIL(graph_store=store, **saved["model_kwargs"])
    net.load_state_dict(saved["state_dict"], strict=True)
    net.to(torch.device(device)).eval()
    store.prepare_device_cache(torch.device("cpu"))
    saved["resolved_graph_cache"] = str(cache)
    return net, saved


def pair_ids_to_indices(saved, drug_pairs):
    
    lookup = {str(drug): index for index, drug in enumerate(saved["drug_ids"])}
    rows = []
    for pair in drug_pairs:
        if len(pair) != 2:
            raise ValueError("Each drug pair must contain exactly two drug IDs")
        try:
            rows.append([lookup[str(pair[0])], lookup[str(pair[1])]])
        except KeyError as error:
            raise ValueError("Drug ID absent from the saved graph cache: " + str(error)) from error
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 2)


def predict_pairs(model, saved, pair_indices, batch_size=None, return_embeddings=True,
                  drug_table_chunk=None):
    
    pairs = torch.as_tensor(pair_indices)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.is_floating_point() or pairs.dtype == torch.bool:
        raise ValueError("pair_indices must be an integer [N, 2] array")
    pairs = pairs.long().cpu()
    if pairs.numel() and (pairs.min() < 0 or pairs.max() >= len(saved["drug_ids"])):
        raise ValueError("Pair index outside the saved drug order")
    batch_size = saved["config"].get("eval_batch_size", 512) if batch_size is None else batch_size
    chunk = saved["config"].get("drug_table_chunk", 128) if drug_table_chunk is None else drug_table_chunk
    if batch_size < 1 or chunk < 1:
        raise ValueError("batch_size and drug_table_chunk must be positive")
    if not len(pairs):
        output = {key: torch.empty((0, saved["model_kwargs"]["event_num"]))
                  for key in ("masked_raw_logits", "probabilities")}
        if return_embeddings:
            output["embedding"] = torch.empty((0, 2 * saved["model_kwargs"]["hidden_dim"]))
        return output
    model.eval()
    logits, embeddings = [], []
    handle = None
    if return_embeddings:
        handle = model.classifier.register_forward_pre_hook(
            lambda _module, values: embeddings.append(values[0].detach().float().cpu().clone()))
    try:
        with torch.no_grad():
            model.build_drug_table(chunk_size=chunk)
            device = next(model.parameters()).device
            for start in range(0, len(pairs), batch_size):
                logits.append(model(pairs[start:start + batch_size].to(device)).cpu())
    finally:
        if handle is not None:
            handle.remove()
        model.clear_drug_table()
    masked = torch.cat(logits).masked_fill(~saved["supported_classes"][None, :], saved["unsupported_logit_value"])
    probabilities = torch.softmax(masked + saved["inference_bias"][None, :], dim=1)
    output = dict(masked_raw_logits=masked, probabilities=probabilities)
    if return_embeddings:
        output["embedding"] = torch.cat(embeddings)
    return output
