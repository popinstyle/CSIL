
import csv
import hashlib
import json
import os
import shutil
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem


SCHEMA_VERSION = 1
METHOD = {
    "score": "Q_ij = sqrt(attention_ab_ij * attention_ba_ji), after removing padding",
    "anchor_importance": "Sum Q over ALL valid partner features, including partner stereo; normalize across ALL valid anchor features, including anchor stereo",
    "top3": "Rank ordinary anchor motifs only; fractional allocation at numerical ties (rtol=1e-7, atol=1e-10), effective k=min(3,number of motifs)",
    "top1": "Supplementary Top-1 frequency uses the same tie allocation; with only three motifs, Top-3 frequency is necessarily one for every motif",
    "delta": "isomer_2 minus isomer_1, for the same C, orientation and graph-aligned motif",
    "alignment": "Full achiral molecular-graph isomorphism; uniquely mapped motifs compared individually, symmetry-equivalent motifs pooled over the complete induced equivalence group; invalid/truncated maps excluded",
    "metabolism_label_direction": "Maps 3/44 describe drugA changing the metabolism of drugB; reversing row order changes the interpretation",
    "metabolism_C_affects_anchor": "fixed_position=a and both Maps in {3,44}; C is drugA and the anchor is drugB",
    "metabolism_anchor_affects_C": "fixed_position=b and both Maps in {3,44}; the anchor is drugA and C is drugB",
    "aggregation": "Report orientation and source-label strata, plus explicitly labelled pooled descriptive summaries",
    "interpretation": "Descriptive cross-attention scores, not class-specific contributions or causal enzyme evidence; fixed independent conformers can also differ between enantiomers",
    "stereo": "Global learned token with no atom set; its direct residual route into the classifier is not measured here",
    "model_selection": "Test attention monitoring must not select checkpoints or change training",
}


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path, rows, empty_fields):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else list(empty_fields)
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict, tuple)) else v for k, v in row.items()})


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _motif_atom_map(variant_1, variant_2, max_matches=4096):
    
    mol_1 = Chem.MolFromSmiles(variant_1["smiles"])
    mol_2 = Chem.MolFromSmiles(variant_2["smiles"])
    if mol_1 is None or mol_2 is None:
        return {"status": "invalid_smiles", "motif_map": {}}
    for mol in (mol_1, mol_2):
        Chem.RemoveStereochemistry(mol)
    if (mol_1.GetNumAtoms() != mol_2.GetNumAtoms() or mol_1.GetNumBonds() != mol_2.GetNumBonds()
            or Chem.MolToSmiles(mol_1) != Chem.MolToSmiles(mol_2)):
        return {"status": "different_achiral_graph", "motif_map": {}}
    motifs_1 = variant_1["motifs"]
    motifs_2 = variant_2["motifs"]
    if len(motifs_1) != len(motifs_2):
        return {"status": "different_motif_counts", "motif_map": {}}
    sets_2 = {frozenset(m["atom_indices"]): int(m["motif"]) for m in motifs_2}
    if len(sets_2) != len(motifs_2):
        return {"status": "duplicate_motif_atom_sets", "motif_map": {}}
    matches = mol_2.GetSubstructMatches(mol_1, useChirality=False, uniquify=False, maxMatches=max_matches + 1)
    if len(matches) > max_matches:
        return {"status": "atom_mapping_limit_exceeded", "atom_map_count": len(matches), "motif_map": {}}
    if not matches:
        return {"status": "no_full_atom_mapping", "motif_map": {}}
    assignments = set()
    for match in matches:
        mapped = []
        for motif in motifs_1:
            target = sets_2.get(frozenset(match[a] for a in motif["atom_indices"]))
            if target is None:
                return {"status": "non_corresponding_motif_partition", "atom_map_count": len(matches), "motif_map": {}}
            mapped.append((int(motif["motif"]), target))
        if len({b for _, b in mapped}) != len(motifs_2):
            return {"status": "non_bijective_motif_mapping", "motif_map": {}}
        assignments.add(tuple(sorted(mapped)))
    edges = defaultdict(set)
    for assignment in assignments:
        for a, b in assignment:
            edges[(1, a)].add((2, b))
            edges[(2, b)].add((1, a))
    groups, seen = [], set()
    for node in sorted(edges):
        if node in seen:
            continue
        pending, component = [node], set()
        while pending:
            current = pending.pop()
            if current in component:
                continue
            component.add(current)
            pending.extend(edges[current] - component)
        seen.update(component)
        side_1 = sorted(i for side, i in component if side == 1)
        side_2 = sorted(i for side, i in component if side == 2)
        if len(side_1) != len(side_2):
            return {"status": "invalid_equivalent_motif_group", "motif_map": {}}
        groups.append(dict(motifs_1=side_1, motifs_2=side_2,
                           kind="unique_motif" if len(side_1) == 1 else "symmetry_equivalent_motif_group"))
    unique_map = {g["motifs_1"][0]: g["motifs_2"][0] for g in groups if len(g["motifs_1"]) == 1}
    return {"status": "aligned" if len(assignments) == 1 else "aligned_with_equivalent_motif_groups",
            "atom_map_count": len(matches), "distinct_motif_maps": len(assignments),
            "motif_map": unique_map, "motif_groups": sorted(groups, key=lambda g: g["motifs_1"])}


def validate_variant_slots(meta):
    
    variants = meta["variants"]
    if not variants:
        return {"status": "missing_variants", "valid": False}
    expected = {int(m["motif"]): int(m["motif"]) for m in variants[0]["motifs"]}
    if set(expected) != set(range(meta["num_motifs"])):
        return {"status": "non_contiguous_or_missing_motif_slots", "valid": False}
    for variant in variants[1:]:
        result = _motif_atom_map(variants[0], variant)
        if result["status"] != "aligned" or result["motif_map"] != expected:
            return {"status": "inconsistent_variant_motif_slots", "valid": False, "detail": result}
    return {"status": "valid_variant_motif_slots", "valid": True}


def align_motifs(meta_1, meta_2):
    
    for index, meta in enumerate((meta_1, meta_2), 1):
        validity = meta.get("slot_validation") or validate_variant_slots(meta)
        if not validity["valid"]:
            return {"status": "isomer_%d_invalid_variant_slots" % index, "detail": validity, "motif_map": {}}
    return _motif_atom_map(meta_1["variants"][0], meta_2["variants"][0])


def compact_full_attention(details, batch_index):
    
    import torch
    valid_a = torch.nonzero(details["mask_a"][batch_index], as_tuple=False).flatten()
    valid_b = torch.nonzero(details["mask_b"][batch_index], as_tuple=False).flatten()
    ab = details["attention_ab"][batch_index][valid_a][:, valid_b].detach().cpu().numpy().astype(np.float64)
    ba = details["attention_ba"][batch_index][valid_b][:, valid_a].detach().cpu().numpy().astype(np.float64)
    if ab.shape != ba.T.shape or min(ab.shape, default=0) < 1:
        raise ValueError("Directional attention dimensions disagree or have no valid features")
    if not np.isfinite(ab).all() or not np.isfinite(ba).all() or (ab < 0).any() or (ba < 0).any():
        raise ValueError("Attention must be finite and non-negative")
    q = np.sqrt(ab * ba.T)
    return ab, ba, q, valid_a.cpu().numpy(), valid_b.cpu().numpy()


def normalized_anchor_importance(q, anchor_position):
    if anchor_position not in ("drugA", "drugB"):
        raise ValueError("anchor_position must be drugA or drugB")
    mass = np.asarray(q, dtype=float).sum(axis=1 if anchor_position == "drugA" else 0)
    denominator = float(mass.sum())
    if denominator <= 0 or not np.isfinite(denominator):
        raise ValueError("Nonpositive/nonfinite total bidirectional attention mass")
    return mass, mass / denominator


def fractional_top_k(values, k=3):
    
    values = np.asarray(values, dtype=float)
    order = sorted(range(len(values)), key=lambda i: (-float(values[i]), i))
    weights, ranks = np.zeros(len(values)), np.zeros(len(values), dtype=int)
    cursor, remaining = 0, min(k, len(values))
    while cursor < len(order):
        stop = cursor + 1
        while stop < len(order) and np.isclose(values[order[stop]], values[order[cursor]], rtol=1e-7, atol=1e-10):
            stop += 1
        group = order[cursor:stop]
        weights[group] = min(remaining, len(group)) / len(group)
        ranks[group] = cursor + 1
        remaining = max(0, remaining - len(group))
        cursor = stop
    return weights, ranks


def aligned_group_differences(score_1, score_2, alignment):
    
    if alignment["status"] not in ("aligned", "aligned_with_equivalent_motif_groups"):
        return []
    score_1, score_2 = np.asarray(score_1), np.asarray(score_2)
    groups = alignment["motif_groups"]
    for side, score in ((1, score_1), (2, score_2)):
        flattened = [i for group in groups for i in group["motifs_" + str(side)]]
        if sorted(flattened) != list(range(len(score) - 1)):
            raise ValueError("Alignment groups must partition every ordinary motif and exclude stereo")
    results = []
    for group in groups:
        share_1 = float(score_1[group["motifs_1"]].sum())
        share_2 = float(score_2[group["motifs_2"]].sum())
        results.append(dict(group, attention_share_1=share_1, attention_share_2=share_2,
                            delta_2_minus_1=share_2 - share_1, absolute_delta=abs(share_2 - share_1)))
    return results


def _metabolism(row):
    
    return str(row["fixed_position"]).lower() == "a" and all(int(row["Maps_" + s]) in (3, 44) for s in ("1", "2"))


def _metabolism_anchor_affects_C(row):
    return str(row["fixed_position"]).lower() == "b" and all(int(row["Maps_" + s]) in (3, 44) for s in ("1", "2"))


def _metabolism_scope(row):
    if _metabolism(row):
        return "metabolism_C_affects_anchor"
    if _metabolism_anchor_affects_C(row):
        return "metabolism_anchor_affects_C"
    return "none"


def _scopes(row):
    scope = _metabolism_scope(row)
    return ["all"] + ([scope] if scope != "none" else [])


def _context(row, epoch):
    return dict(fold=1, epoch=int(epoch), unit_id=row["unit_id"], enantiomer_pair_id=row["enantiomer_pair_id"],
                anchor_position="drugB" if row["fixed_position"].lower() == "a" else "drugA",
                fixed_drug_id=row["fixed_drug_id"], fixed_drug_name=row.get("fixed_drug_name", ""),
                isomer_1_id=row["isomer_1_id"], isomer_1_name=row.get("isomer_1_name", ""),
                isomer_2_id=row["isomer_2_id"], isomer_2_name=row.get("isomer_2_name", ""),
                Map_1=int(row["Map_1"]), Map_2=int(row["Map_2"]), Maps_1=int(row["Maps_1"]), Maps_2=int(row["Maps_2"]),
                label_relation=row.get("label_relation", ""), mapping_method_1=row.get("mapping_method_1", ""),
                mapping_method_2=row.get("mapping_method_2", ""), metabolism_scope=_metabolism_scope(row),
                metabolism_C_affects_anchor=_metabolism(row), metabolism_anchor_affects_C=_metabolism_anchor_affects_C(row))


def _aggregate(rows, value_fields, identity_fields, label_fields):
    
    groups = defaultdict(list)
    for row in rows:
        for stratum in ("orientation_and_source_label", "pooled_all_orientations_and_labels"):
            identity = {field: row[field] for field in identity_fields}
            identity.update({field: row[field] if stratum == "orientation_and_source_label" else "ALL" for field in ["anchor_position"] + list(label_fields)})
            identity["stratum"] = stratum
            groups[tuple(identity.items())].append(row)
    result = []
    for key in sorted(groups, key=str):
        group = groups[key]
        out = dict(key)
        out["n_records"] = len(group)
        out["n_unique_C"] = len({r["fixed_drug_id"] for r in group})
        for field in value_fields:
            vals = np.asarray([r[field] for r in group], dtype=float)
            out["mean_" + field] = float(vals.mean())
            out["sd_" + field] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        result.append(out)
    return result


def _validate_inputs(pair_rows, comparisons, lookup):
    by_unit_side = {}
    ordered_pairs = set()
    units = {}
    for row in comparisons:
        if row["unit_id"] in units:
            raise ValueError("Duplicate comparison unit: " + row["unit_id"])
        if row["fixed_position"].lower() not in ("a", "b"):
            raise ValueError("Unknown fixed_position")
        units[row["unit_id"]] = row
    for pair in pair_rows:
        key = (pair["unit_id"], str(pair["isomer_side"]))
        if key in by_unit_side or key[0] not in units or key[1] not in ("1", "2"):
            raise ValueError("Duplicate or unmatched pair unit/side: " + str(key))
        comparison, side = units[key[0]], key[1]
        for field in ("drugA", "drugB", "Map", "Maps"):
            if str(pair[field]) != str(comparison[field + "_" + side]):
                raise ValueError("Pair/comparison mismatch: %s %s" % (key, field))
        anchor_position = "drugB" if comparison["fixed_position"].lower() == "a" else "drugA"
        partner_position = "drugA" if anchor_position == "drugB" else "drugB"
        if pair[anchor_position] != comparison["isomer_" + side + "_id"] or pair[partner_position] != comparison["fixed_drug_id"]:
            raise ValueError("Anchor/common-partner orientation mismatch")
        if pair.get("anchor_position", anchor_position) != anchor_position:
            raise ValueError("Pair anchor_position disagrees with comparison")
        ordered = (pair["drugA"], pair["drugB"])
        if ordered in ordered_pairs:
            raise ValueError("Duplicate directed DDI in test set: " + str(ordered))
        ordered_pairs.add(ordered)
        if any(drug not in lookup for drug in ordered):
            raise ValueError("Test drug absent from graph lookup: " + str(ordered))
        by_unit_side[key] = pair
    if set(by_unit_side) != {(unit, side) for unit in units for side in ("1", "2")}:
        raise ValueError("Every comparison requires exactly two matching DDI rows")
    if not pair_rows:
        raise ValueError("Empty chiral attention test set")
    return by_unit_side, units


def _publish_directory(staging, destination):
    
    previous = None
    if destination.exists():
        previous = destination.with_name(destination.name + ".previous_" + uuid.uuid4().hex)
        destination.rename(previous)
    try:
        staging.rename(destination)
    except BaseException:
        if previous is not None:
            previous.rename(destination)
        raise
    if previous is not None:
        shutil.rmtree(previous)


def evaluate_epoch(net, pair_rows, comparison_rows, drug_lookup, output_dir, epoch,
                   batch_size=256, chunk_size=128, supported_classes=None,
                   inference_bias=None, metadata_cache=None, alignment_cache=None,
                   save_matrices=True, model_fingerprint=None, training_audit=None):
    
    import torch
    from attention_utils import structure_metadata

    if batch_size < 1 or chunk_size < 1 or epoch < 1:
        raise ValueError("epoch, batch_size and chunk_size must be positive")
    pair_rows, comparison_rows = list(pair_rows), list(comparison_rows)
    _, units = _validate_inputs(pair_rows, comparison_rows, drug_lookup)
    output_dir = Path(output_dir)
    epoch_parent = output_dir / "epochs"
    epoch_parent.mkdir(parents=True, exist_ok=True)
    destination = epoch_parent / ("epoch_%04d" % epoch)
    staging = epoch_parent / (".epoch_%04d.tmp_%s" % (epoch, uuid.uuid4().hex))
    staging.mkdir()
    started = time.monotonic()
    if model_fingerprint is None:
        digest = hashlib.sha256()
        for key, tensor in sorted(net.state_dict().items()):
            digest.update(key.encode())
            value = tensor.detach().cpu().contiguous()
            digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        model_fingerprint = digest.hexdigest()
    metadata_cache = {} if metadata_cache is None else metadata_cache
    alignment_cache = {} if alignment_cache is None else alignment_cache
    metadata = {}
    for drug in sorted({r[k] for r in pair_rows for k in ("drugA", "drugB")}):
        if drug not in metadata_cache:
            meta = structure_metadata(net.graph_store.graphs[drug_lookup[drug]])
            meta["slot_validation"] = validate_variant_slots(meta)
            metadata_cache[drug] = meta
        metadata[drug] = metadata_cache[drug]
    structures = dict(schema_version=SCHEMA_VERSION, atom_index_convention="0-based in each exported variant SMILES; stereo has no atoms", drugs=metadata)
    structure_identity = _identity(structures)
    structure_path = output_dir / "feature_structures.json"
    if structure_path.exists():
        if _identity(json.loads(structure_path.read_text(encoding="utf-8"))) != structure_identity:
            raise ValueError("Graph structures changed in an existing attention output directory")
    else:
        tmp = structure_path.with_name(".feature_structures.%s.tmp" % uuid.uuid4().hex)
        _json(tmp, structures)
        os.replace(tmp, structure_path)

    pair_features, predictions, scores, matrix_index = [], [], {}, []
    was_training = net.training
    device = next(net.parameters()).device
    rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=rng_devices):
            net.eval()
            net.clear_drug_table()
            net.build_drug_table(chunk_size=chunk_size)
            for start in range(0, len(pair_rows), batch_size):
                batch = pair_rows[start:start + batch_size]
                x = torch.tensor([[drug_lookup[r["drugA"]], drug_lookup[r["drugB"]]] for r in batch], dtype=torch.long, device=device)
                raw, details = net(x, return_attention=True)
                calibrated = raw
                if supported_classes is not None:
                    supported = torch.as_tensor(supported_classes, dtype=torch.bool, device=device)
                    if supported.ndim != 1 or len(supported) != raw.shape[1] or not bool(supported.any()):
                        raise ValueError("Invalid supported_classes")
                    calibrated = calibrated.masked_fill(~supported[None, :], -1e4)
                if inference_bias is not None:
                    bias = torch.as_tensor(inference_bias, dtype=raw.dtype, device=device)
                    if bias.shape != (raw.shape[1],):
                        raise ValueError("Invalid inference_bias shape")
                    calibrated = calibrated + bias[None, :]
                probability = torch.softmax(calibrated, dim=1).detach().cpu().numpy()
                raw_numpy = raw.detach().cpu().numpy()
                matrices = {}
                matrix_file = "attention_batch_%04d.npz" % (start // batch_size + 1)
                for batch_index, pair in enumerate(batch):
                    comparison = units[pair["unit_id"]]
                    context = _context(comparison, epoch)
                    side = str(pair["isomer_side"])
                    anchor = comparison["isomer_" + side + "_id"]
                    anchor_meta = metadata[anchor]
                    ab, ba, q, valid_a, valid_b = compact_full_attention(details, batch_index)
                    if q.shape != (metadata[pair["drugA"]]["num_motifs"] + 1, metadata[pair["drugB"]]["num_motifs"] + 1):
                        raise ValueError("Attention/motif/stereo dimensions disagree for " + pair["unit_id"])
                    mass, importance = normalized_anchor_importance(q, context["anchor_position"])
                    top3, ranks = fractional_top_k(importance[:-1])
                    top1, _ = fractional_top_k(importance[:-1], 1)
                    scores[(pair["unit_id"], side)] = importance
                    prediction = int(np.argmax(probability[batch_index]))
                    predictions.append(dict(fold=1, epoch=epoch, unit_id=pair["unit_id"], isomer_side=side,
                        drugA=pair["drugA"], drugB=pair["drugB"], true_Map=int(pair["Map"]), true_Maps=int(pair["Maps"]),
                        predicted_Map=prediction + 1, confidence=float(probability[batch_index, prediction]),
                        true_class_supported=True if supported_classes is None else bool(supported[int(pair["Maps"])]),
                        anchor_position=context["anchor_position"], metabolism_scope=context["metabolism_scope"],
                        metabolism_C_affects_anchor=context["metabolism_C_affects_anchor"],
                        metabolism_anchor_affects_C=context["metabolism_anchor_affects_C"],
                        source_label_metabolism_direction=("anchor_affects_C" if context["anchor_position"] == "drugA" else "C_affects_anchor")
                            if int(pair["Maps"]) in (3, 44) else "not_a_metabolism_label"))
                    prefix = "r%06d" % (start + batch_index)
                    if save_matrices:
                        matrices.update({prefix + "_attention_ab": ab, prefix + "_attention_ba": ba,
                                         prefix + "_Q": q, prefix + "_valid_a": valid_a, prefix + "_valid_b": valid_b,
                                         prefix + "_raw_logits": raw_numpy[batch_index], prefix + "_probabilities": probability[batch_index]})
                        if "interaction" in details:
                            ia, ib = torch.as_tensor(valid_a, device=device), torch.as_tensor(valid_b, device=device)
                            matrices[prefix + "_interaction"] = details["interaction"][batch_index][ia][:, ib].detach().cpu().numpy()
                    matrix_index.append(dict(unit_id=pair["unit_id"], isomer_side=side, drugA=pair["drugA"], drugB=pair["drugB"],
                                             file=matrix_file if save_matrices else "", array_prefix=prefix,
                                             n_features_A=q.shape[0], n_features_B=q.shape[1]))
                    motifs = anchor_meta["variants"][0]["motifs"]
                    for index, value in enumerate(importance):
                        stereo = index == len(importance) - 1
                        motif = None if stereo or index >= len(motifs) else motifs[index]
                        pair_features.append(dict(context, isomer_side=side, anchor_id=anchor,
                            anchor_name=comparison.get("isomer_" + side + "_name", ""), source_Map=int(pair["Map"]),
                            feature_type="stereo" if stereo else "motif", feature_index=index,
                            motif_index="" if stereo else index,
                            anchor_atom_indices=[] if motif is None else motif["atom_indices"],
                            fragment_smiles="" if motif is None else motif["fragment_smiles"],
                            topology_smiles="" if motif is None else motif["topology_smiles"],
                            unnormalized_Q_mass=float(mass[index]), attention_share=float(value),
                            ordinary_motif_rank="" if stereo else int(ranks[index]),
                            top3_tie_weight="" if stereo else float(top3[index]),
                            top1_tie_weight="" if stereo else float(top1[index]),
                            effective_top_k=min(3, len(importance) - 1),
                            top3_has_rank_discrimination=len(importance) - 1 > 3,
                            motif_slot_interpretable=bool(anchor_meta["slot_validation"]["valid"])))
                if save_matrices:
                    np.savez_compressed(staging / matrix_file, **matrices)
    finally:
        net.clear_drug_table()
        net.train(was_training)

    alignment_audit, deltas, stereo_rows, summary_features = [], [], [], []
    for comparison in comparison_rows:
        context = _context(comparison, epoch)
        anchor_1, anchor_2 = comparison["isomer_1_id"], comparison["isomer_2_id"]
        align_key = (anchor_1, anchor_2, structure_identity)
        if align_key not in alignment_cache:
            alignment_cache[align_key] = align_motifs(metadata[anchor_1], metadata[anchor_2])
        alignment = alignment_cache[align_key]
        score_1, score_2 = scores[(comparison["unit_id"], "1")], scores[(comparison["unit_id"], "2")]
        audit = dict(context, alignment_status=alignment["status"], alignment=alignment)
        alignment_audit.append(audit)
        for scope in _scopes(comparison):
            stereo_rows.append(dict(context, scope=scope, attention_share_1=float(score_1[-1]), attention_share_2=float(score_2[-1]),
                delta_2_minus_1=float(score_2[-1] - score_1[-1]), absolute_delta=float(abs(score_2[-1] - score_1[-1])),
                atom_indices_1=[], atom_indices_2=[], motif_alignment_status=alignment["status"]))
            if alignment["status"] not in ("aligned", "aligned_with_equivalent_motif_groups"):
                continue
            motifs_1, motifs_2 = metadata[anchor_1]["variants"][0]["motifs"], metadata[anchor_2]["variants"][0]["motifs"]
            for group in aligned_group_differences(score_1, score_2, alignment):
                indices_1, indices_2 = group["motifs_1"], group["motifs_2"]
                motif_1 = indices_1[0] if len(indices_1) == 1 else "equivalent:" + "|".join(map(str, indices_1))
                motif_2 = indices_2[0] if len(indices_2) == 1 else "equivalent:" + "|".join(map(str, indices_2))
                share_1, share_2 = group["attention_share_1"], group["attention_share_2"]
                deltas.append(dict(context, scope=scope, motif_1=motif_1, motif_2=motif_2,
                    comparison_feature_kind=group["kind"], motif_indices_1=indices_1, motif_indices_2=indices_2,
                    motif_count=len(indices_1),
                    anchor_atom_indices_1=sorted(a for i in indices_1 for a in motifs_1[i]["atom_indices"]),
                    anchor_atom_indices_2=sorted(a for i in indices_2 for a in motifs_2[i]["atom_indices"]),
                    topology_smiles=".".join(sorted(motifs_1[i]["topology_smiles"] for i in indices_1)),
                    attention_share_1=share_1, attention_share_2=share_2,
                    delta_2_minus_1=share_2 - share_1, absolute_delta=abs(share_2 - share_1)))
    for feature in pair_features:
        if feature["feature_type"] != "motif" or not feature["motif_slot_interpretable"]:
            continue
        for scope in _scopes(units[feature["unit_id"]]):
            summary_features.append(dict(feature, scope=scope))

    motif_summary = _aggregate(summary_features, ["attention_share", "top3_tie_weight", "top1_tie_weight"],
        ["fold", "epoch", "scope", "enantiomer_pair_id", "anchor_id", "anchor_name", "motif_index", "topology_smiles", "effective_top_k", "top3_has_rank_discrimination"], ["source_Map"])
    for row in motif_summary:
        row["top3_frequency"] = row.pop("mean_top3_tie_weight")
        row.pop("sd_top3_tie_weight")
        row["top1_frequency"] = row.pop("mean_top1_tie_weight")
        row.pop("sd_top1_tie_weight")
    delta_summary = _aggregate(deltas, ["attention_share_1", "attention_share_2", "delta_2_minus_1", "absolute_delta"],
        ["fold", "epoch", "scope", "enantiomer_pair_id", "isomer_1_id", "isomer_2_id", "motif_1", "motif_2", "comparison_feature_kind", "motif_count", "topology_smiles"], ["Map_1", "Map_2"])
    stereo_summary = _aggregate(stereo_rows, ["attention_share_1", "attention_share_2", "delta_2_minus_1", "absolute_delta"],
        ["fold", "epoch", "scope", "enantiomer_pair_id", "isomer_1_id", "isomer_2_id"], ["Map_1", "Map_2"])
    artifacts = {
        "pair_feature_attention.csv": (pair_features, ["fold", "epoch", "unit_id", "feature_type", "attention_share"]),
        "result1_motif_summary.csv": (motif_summary, ["fold", "epoch", "scope", "anchor_id", "motif_index", "mean_attention_share", "top3_frequency"]),
        "result2_paired_motif_differences.csv": (deltas, ["fold", "epoch", "scope", "unit_id", "motif_1", "motif_2", "delta_2_minus_1"]),
        "result2_motif_difference_summary.csv": (delta_summary, ["fold", "epoch", "scope", "enantiomer_pair_id", "mean_delta_2_minus_1"]),
        "result3_stereo_comparison.csv": (stereo_rows, ["fold", "epoch", "scope", "unit_id", "attention_share_1", "attention_share_2", "delta_2_minus_1"]),
        "result3_stereo_attention_summary.csv": (stereo_summary, ["fold", "epoch", "scope", "enantiomer_pair_id", "mean_delta_2_minus_1"]),
        "motif_alignment_audit.csv": (alignment_audit, ["fold", "epoch", "unit_id", "alignment_status", "alignment"]),
        "test_predictions.csv": (predictions, ["fold", "epoch", "unit_id", "predicted_Map"]),
        "attention_matrix_index.csv": (matrix_index, ["unit_id", "isomer_side", "file", "array_prefix"]),
    }
    from smarts_evaluation import evaluate_smarts, REGISTRY
    smarts_tables, smarts_method = evaluate_smarts(metadata, comparison_rows, scores, epoch)
    _json(staging / 'smarts_registry_used.json', json.loads(REGISTRY.read_text(encoding='utf-8')))
    artifacts.update({name: (rows, ["epoch", "scope", "status"]) for name, rows in smarts_tables.items()})
    from substructure_evaluation import evaluate_substructures, REGISTRY as SUBSTRUCTURE_REGISTRY
    substructure_tables, substructure_method = evaluate_substructures(metadata, comparison_rows, scores, epoch)
    _json(staging / 'substructure_registry_used.json', json.loads(SUBSTRUCTURE_REGISTRY.read_text(encoding='utf-8')))
    artifacts.update({name: (rows, ["epoch", "method", "annotation_id"]) for name, rows in substructure_tables.items()})
    if training_audit is not None:
        if training_audit['epoch'] != epoch or training_audit['model_fingerprint_after'] != model_fingerprint:
            raise ValueError('Training audit does not match evaluated epoch weights')
        _json(staging / 'training_audit.json', training_audit)
    for filename, (rows, fields) in artifacts.items():
        _csv(staging / filename, rows, fields)
    prediction_summary_by_scope = {}
    for scope in ("all", "metabolism_C_affects_anchor", "metabolism_anchor_affects_C"):
        selected_predictions = [r for r in predictions if scope == "all" or r["metabolism_scope"] == scope]
        prediction_summary_by_scope[scope] = dict(n_test_pairs=len(selected_predictions),
            n_comparison_groups=len({r["unit_id"] for r in selected_predictions}),
            accuracy=float(np.mean([r["true_Map"] == r["predicted_Map"] for r in selected_predictions])) if selected_predictions else None,
            n_test_targets_unsupported=sum(not r["true_class_supported"] for r in selected_predictions))
    summary = dict(schema_version=SCHEMA_VERSION, fold=1, epoch=int(epoch),
        n_test_pairs=len(pair_rows), n_comparison_groups=len(comparison_rows),
        n_metabolism_C_affects_anchor_groups=sum(_metabolism(r) for r in comparison_rows),
        n_metabolism_anchor_affects_C_groups=sum(_metabolism_anchor_affects_C(r) for r in comparison_rows),
        n_metabolism_groups_both_directions=sum(_metabolism_scope(r) != "none" for r in comparison_rows),
        alignment_status_counts=dict(Counter(r["alignment_status"] for r in alignment_audit)),
        n_result1_rows=len(motif_summary), n_result2_paired_motif_rows=len(deltas), n_result3_paired_rows=len(stereo_rows),
        n_ordinary_features_excluded_invalid_variant_slots=sum(r["feature_type"] == "motif" and not r["motif_slot_interpretable"] for r in pair_features),
        test_accuracy=float(np.mean([r["true_Map"] == r["predicted_Map"] for r in predictions])),
        n_test_targets_unsupported=sum(not r["true_class_supported"] for r in predictions),
        prediction_summary_by_scope=prediction_summary_by_scope,
        elapsed_seconds=time.monotonic() - started,
        output_directory=str(destination.relative_to(output_dir)), structure_metadata="feature_structures.json",
        structure_identity_sha256=structure_identity,
        inputs_identity_sha256=_identity(dict(pair_rows=pair_rows, comparison_rows=comparison_rows)),
        model_fingerprint=model_fingerprint,
        method=METHOD, smarts_method=smarts_method, substructure_method=substructure_method,
        training_audit=training_audit, saved_full_matrices=bool(save_matrices),
        artifacts={filename: str((destination / filename).relative_to(output_dir)) for filename in artifacts})
    _json(staging / "summary.json", summary)
    _json(staging / "complete.json", dict(schema_version=SCHEMA_VERSION, epoch=int(epoch),
        inputs_identity_sha256=summary["inputs_identity_sha256"], structure_identity_sha256=structure_identity,
        model_fingerprint=model_fingerprint,
        artifacts_sha256={path.name: _sha256(path) for path in sorted(staging.iterdir()) if path.is_file()}))
    _publish_directory(staging, destination)
    return summary
