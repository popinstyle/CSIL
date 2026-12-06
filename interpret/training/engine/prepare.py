
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / "outputs/chiral_ddi_6952/task1_multiclass"
DEFAULT_PAIRS = ROOT.parent / "outputs/chiral_anchor_pairs_expanded_20260918"
DEFAULT_ANCHORS = ("DB08496", "DB14055", "DB09239", "DB14068")
PROTOCOL = "chiral_anchor_attention_holdout"
TEST_SCOPES = ("all", "metabolism", "metabolism_anchor_affects_C", "metabolism_C_affects_anchor")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError("Malformed CSV: " + str(path))
        return rows


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair_key(row):
    
    return tuple(sorted((row["drugA"], row["drugB"])))


def stratified_group_split(rows, val_fraction=.1, seed=0):
    
    require(0 < val_fraction < 1, "validation_fraction must be between 0 and 1")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[pair_key(row)].append(i)
    strata = defaultdict(list)
    for key, indices in groups.items():
        signature = tuple(sorted({int(rows[i]["Map"]) for i in indices}))
        strata[signature].append(key)
    validation_pairs = set()
    for signature, keys in sorted(strata.items()):
        if len(keys) < 2:
            continue
        n = min(len(keys) - 1, max(1, round(len(keys) * val_fraction)))
        ranked = sorted(keys, key=lambda key: hashlib.sha256(
            json.dumps([seed, signature, key], separators=(",", ":")).encode()
        ).hexdigest())
        validation_pairs.update(ranked[:n])
    result = [dict(row, partition="validation" if pair_key(row) in validation_pairs else "train")
              for row in rows]
    require(bool(validation_pairs), "Too few independent pair groups for validation")
    return result


def stereo_rows_with_states(drug_rows):
    
    aliases = {"pure": "pure", "single_isomer": "pure", "fully_assigned": "pure",
               "enantiopure": "pure", "racemate": "racemate", "racemic": "racemate",
               "racemic_mixture": "racemate", "partial": "partial",
               "partially_assigned": "partial", "unspecified": "unspecified",
               "unknown": "unspecified", "unassigned": "unspecified"}

    def first(row, fields, default=""):
        return next((str(row[key]).strip() for key in fields if row.get(key, "").strip()), default)

    metadata = []
    family_has_pure = set()
    for row in drug_rows:
        potential = int(first(row, ("potential_chiral_elements", "tetrahedral_centers"), "0"))
        specified = int(first(row, ("specified_chiral_elements", "assigned_tetrahedral_centers"), "0"))
        family = row.get("stereo_family_id", "")
        if potential > 0 and specified >= potential and family:
            family_has_pure.add(family)
        metadata.append((row, potential, specified, family))
    result = []
    for row, potential, specified, family in metadata:
        raw = first(row, ("stereo_form_type", "stereo_state", "stereo_status"))
        state = aliases.get(raw.lower().replace("-", "_"))
        origin = "source_annotation"
        if state is None:
            origin = "model_chiral_count_rule"
            if potential > 0 and specified >= potential:
                state = "pure"
            elif specified > 0:
                state = "partial"
            elif family and family in family_has_pure:
                state, origin = "racemate", "model_family_heuristic_not_verified_formulation"
            else:
                state = "unspecified"
        result.append(dict(row, stereo_state=state, stereo_state_origin=origin))
    return result


def fresh_partition(row, comparison=False):
    
    result = {}
    for key, value in row.items():
        if "partition" in key or key == "both_outside_training_validation":
            result["previous_" + key] = value
        else:
            result[key] = value
    if comparison:
        result.update(current_partition_1="test", current_partition_2="test")
    else:
        result["current_partition"] = "test"
    return result


def prepare(data_dir=DEFAULT_DATA, pairs_dir=DEFAULT_PAIRS, output=ROOT / "prepared",
            test_scope="metabolism_C_affects_anchor", val_fraction=.1, seed=0, anchor_ids=DEFAULT_ANCHORS,
            stereo_path=None):
    data_dir, pairs_dir, output = map(Path, (data_dir, pairs_dir, output))
    require(test_scope in TEST_SCOPES, "Unknown test_scope: " + str(test_scope))
    require(0 < val_fraction < 1, "validation_fraction must be between 0 and 1")
    if output.exists():
        raise FileExistsError("Refusing to overwrite prepared identity; choose a new directory: " + str(output))
    anchors = set(anchor_ids)
    require(len(anchors) >= 2, "At least two anchor IDs are required")
    if stereo_path is None:
        choices = (data_dir / "drug_stereochemistry_6952.csv",
                   data_dir / "chiral_dataset/drug_stereochemistry.csv")
        stereo_path = next((path for path in choices if path.exists()), choices[0])
    stereo_path = Path(stereo_path)
    paths = {"final": data_dir / "final.csv", "structures": stereo_path,
             "comparison_groups": pairs_dir / "comparison_groups_all.csv",
             "drug_pairs": pairs_dir / "drug_pairs_all.csv"}
    source_hashes = {str(path.resolve()): sha256(path) for path in paths.values()}
    drug_rows = read_csv(stereo_path)
    require(bool(drug_rows), "Empty structure table")
    by_id = {row["drug_id"]: row for row in drug_rows}
    require(len(by_id) == len(drug_rows), "Duplicate drug IDs in structure table")
    require(anchors <= set(by_id), "Missing anchor structures: " + str(sorted(anchors - set(by_id))))
    require(all(row.get("canonical_isomeric_smiles", "").strip() for row in drug_rows), "Blank canonical isomeric SMILES")
    anchor_smiles = {by_id[drug]["canonical_isomeric_smiles"].strip() for drug in anchors}
    excluded_ids = {drug for drug, row in by_id.items()
                    if row["canonical_isomeric_smiles"].strip() in anchor_smiles}

    comparisons = []
    for row in read_csv(paths["comparison_groups"]):
        if not {row["isomer_1_id"], row["isomer_2_id"]} <= anchors:
            continue
        if test_scope != "all":
            fixed_position = "b" if test_scope == "metabolism_anchor_affects_C" else "a"
            if not (row["fixed_position"] == fixed_position and row["Maps_1"] in ("3", "44") and
                    row["Maps_2"] in ("3", "44")):
                continue
        comparisons.append(row)
    require(bool(comparisons), "No paired comparisons selected")
    units = {row["unit_id"]: row for row in comparisons}
    require(len(units) == len(comparisons), "Duplicate comparison unit_id")
    pairs = [row for row in read_csv(paths["drug_pairs"]) if row["unit_id"] in units]
    paired = {(row["unit_id"], row["isomer_side"]): row for row in pairs}
    require(len(paired) == len(pairs) == 2 * len(units), "Each unit must have exactly two distinct isomer-side records")
    test_anchor_ids = {row["isomer_1_id"] for row in comparisons} | {row["isomer_2_id"] for row in comparisons}
    if test_scope == "all":
        require(test_anchor_ids == anchors, "At least one selected anchor has no comparison")
    for unit_id, comp in units.items():
        require(comp["isomer_1_id"] != comp["isomer_2_id"], "Comparison repeats one isomer")
        require(comp["fixed_position"] in ("a", "b"), "Invalid fixed_position")
        fixed_side = "A" if comp["fixed_position"] == "a" else "B"
        anchor_side = "B" if fixed_side == "A" else "A"
        for side in ("1", "2"):
            row = paired.get((unit_id, side))
            require(row is not None, "Missing isomer side: " + unit_id)
            for field in ("drugA", "drugB", "Map", "Maps"):
                require(row[field] == comp[field + "_" + side], "Pair/comparison mismatch: " + unit_id + " " + field)
            require(row["drug" + fixed_side] == comp["fixed_drug_id"], "Fixed C mismatch")
            require(row["drug" + anchor_side] == comp["isomer_" + side + "_id"], "Anchor orientation mismatch")
            for endpoint in ("A", "B"):
                smiles_field = "drug" + endpoint + "_smiles"
                if smiles_field in row:
                    require(row[smiles_field] == by_id[row["drug" + endpoint]]["canonical_isomeric_smiles"],
                            "Source pair structure identity changed")

    final_rows = read_csv(paths["final"])
    require(bool(final_rows), "Empty final.csv")
    test_by_index = {}
    for row in pairs:
        index = int(row["final_csv_data_row0"])
        require(index not in test_by_index, "A final.csv record occurs in multiple test units")
        require(0 <= index < len(final_rows), "Invalid final_csv_data_row0")
        for field in final_rows[index]:
            require(field in row and row[field] == final_rows[index][field],
                    "Test source changed at final row {} field {}".format(index, field))
        test_by_index[index] = row

    kept, removed = [], []
    label_descriptions = {}
    for index, row in enumerate(final_rows):
        require(row["drugA"] in by_id and row["drugB"] in by_id, "Missing structure metadata")
        label = int(row["Map"])
        require(label >= 1 and int(row["Maps"]) == label - 1, "Map/Maps must be consistent 1/0-based labels")
        description = row.get("interaction_type_description", "")
        require(label not in label_descriptions or label_descriptions[label] == description,
                "Inconsistent interaction description for Map " + str(label))
        label_descriptions[label] = description
        base = dict(final_csv_row=index, drugA=row["drugA"], drugB=row["drugB"], Map=label)
        excluded_a, excluded_b = row["drugA"] in excluded_ids, row["drugB"] in excluded_ids
        if excluded_a or excluded_b:
            excluded_endpoints = [row["drug" + side] for side, flag in (("A", excluded_a), ("B", excluded_b)) if flag]
            reasons = sorted({"anchor_id" if drug in anchors else "exact_isomeric_smiles_alias" for drug in excluded_endpoints})
            removed.append(dict(base, excluded_A=int(excluded_a), excluded_B=int(excluded_b),
                                exclusion_reason="|".join(reasons),
                                destination="test" if index in test_by_index else "excluded_only"))
        else:
            require(index not in test_by_index, "Test row was not excluded from supervised pool")
            kept.append(base)
    require(kept and removed, "Empty supervised or holdout pool")
    kept = stratified_group_split(kept, val_fraction, seed)
    train = [row for row in kept if row["partition"] == "train"]
    validation = [row for row in kept if row["partition"] == "validation"]
    test_rows = [fresh_partition(row) for row in pairs]
    test_comparisons = [fresh_partition(row, comparison=True) for row in comparisons]
    for row in test_rows:
        row["final_csv_row"] = row["final_csv_data_row0"]
        row["pair_id"] = row["ddi_pair_id"]
    supervised_ids = {row[side] for row in kept for side in ("drugA", "drugB")}
    test_ids = {row[side] for row in pairs for side in ("drugA", "drugB")}
    graph_ids = supervised_ids | test_ids
    graph_rows = [dict(row, origin="supervised_and_test" if row["drug_id"] in supervised_ids & test_ids else
                       "supervised" if row["drug_id"] in supervised_ids else "test_only")
                  for row in stereo_rows_with_states(drug_rows) if row["drug_id"] in graph_ids]
    train_keys, val_keys, test_keys = ({pair_key(row) for row in group} for group in (train, validation, test_rows))
    require(not (train_keys & val_keys or train_keys & test_keys or val_keys & test_keys), "Pair leakage across partitions")
    require(not supervised_ids & excluded_ids, "Anchor/alias ID leakage")
    require(not {by_id[drug]["canonical_isomeric_smiles"].strip() for drug in supervised_ids} & anchor_smiles,
            "Anchor exact structure leakage")
    require(len(kept) + len(removed) == len(final_rows), "Rows lost during holdout")
    require(sum(row["destination"] == "test" for row in removed) == len(pairs), "Test not contained in removed pool")
    supported_labels = sorted({int(row["Map"]) for row in train})
    all_labels = sorted(label_descriptions)
    require(all_labels == list(range(1, max(all_labels) + 1)), "Source Map labels are not contiguous")
    label_counts = {partition: Counter(int(row["Map"]) for row in rows)
                    for partition, rows in (("train", train), ("validation", validation), ("test", test_rows))}
    labels = [dict(Map=label, Maps=label - 1, description=label_descriptions[label],
                   training_supported=int(label in supported_labels),
                   train_rows=label_counts["train"][label], validation_rows=label_counts["validation"][label],
                   test_rows=label_counts["test"][label]) for label in all_labels]
    exclusions = [dict(drug_id=drug, name=by_id[drug].get("name", ""),
                       canonical_isomeric_smiles=by_id[drug]["canonical_isomeric_smiles"],
                       exclusion_reason="anchor_id" if drug in anchors else "exact_isomeric_smiles_alias",
                       matching_anchor_ids="|".join(sorted(anchor for anchor in anchors if
                           by_id[anchor]["canonical_isomeric_smiles"].strip() == by_id[drug]["canonical_isomeric_smiles"].strip())))
                  for drug in sorted(excluded_ids)]
    require(source_hashes == {str(path.resolve()): sha256(path) for path in paths.values()},
            "Source identity changed while preparing")
    output.mkdir(parents=True)
    outputs = {"supervised_rows.csv": kept, "removed_rows.csv": removed,
               "test_pairs.csv": test_rows, "test_comparisons.csv": test_comparisons,
               "graph_drugs.csv": graph_rows, "excluded_drugs.csv": exclusions, "label_map.csv": labels}
    for filename, rows in outputs.items():
        write_csv(output / filename, rows, list(rows[0]))
    counts_by_anchor_pair = Counter(row["enantiomer_pair_id"] for row in comparisons)
    metabolism_direction_counts = {}
    anchor_pair_ids = sorted({"__".join((row["isomer_1_id"], row["isomer_2_id"]))
                              for row in read_csv(paths["comparison_groups"])
                              if {row["isomer_1_id"], row["isomer_2_id"]} <= anchors})
    for direction, fixed_position in (("C_affects_anchor", "a"), ("anchor_affects_C", "b")):
        groups = [row for row in comparisons if row["fixed_position"] == fixed_position and
                  row["Maps_1"] in ("3", "44") and row["Maps_2"] in ("3", "44")]
        by_pair = Counter(row["enantiomer_pair_id"] for row in groups)
        by_anchor = Counter(row["isomer_" + side + "_id"] for row in groups for side in ("1", "2"))
        metabolism_direction_counts[direction] = dict(
            comparison_groups=len(groups), ddi_pairs=2 * len(groups),
            groups_by_anchor_pair={pair: by_pair[pair] for pair in anchor_pair_ids},
            ddi_pairs_by_anchor={anchor: by_anchor[anchor] for anchor in sorted(anchors)},
            fixed_position=fixed_position)
    metabolism_groups = metabolism_direction_counts["C_affects_anchor"]["comparison_groups"]
    summary = dict(protocol=PROTOCOL, schema_version=1, test_scope=test_scope,
        anchor_ids=sorted(anchors), test_anchor_ids=sorted(test_anchor_ids),
        holdout_scope="anchor_ids_and_exact_canonical_isomeric_smiles_aliases_all_endpoints",
        holdout_limit="Unassigned achiral-parent/family compounds are retained; this is not a novel-parent scaffold holdout.",
        identity_policy="Canonical isomeric SMILES as supplied; no standardization, salt stripping or new EXT IDs.",
        seed=seed, folds=1, validation_fraction=val_fraction,
        validation_policy="Deterministic label-set stratification of unordered drug-ID pair groups; singleton strata remain in train.",
        model_selection="Validation only; per-epoch test evaluation is monitoring and must not select checkpoints or hyperparameters.",
        event_num=max(all_labels), source_rows=len(final_rows), excluded_source_drug_ids=len(excluded_ids),
        removed_rows=len(removed), excluded_only_rows=len(removed) - len(pairs),
        remaining_supervised_rows=len(kept), train_rows=len(train), validation_rows=len(validation),
        test_rows=len(pairs), test_pairs=len(pairs), test_comparison_groups=len(comparisons),
        test_groups_by_anchor_pair=dict(sorted(counts_by_anchor_pair.items())), metabolism_comparison_groups=metabolism_groups,
        metabolism_comparison_groups_note="Legacy field counts C_affects_anchor only; see metabolism_direction_counts for both directions.",
        metabolism_direction_counts=metabolism_direction_counts,
        test_scope_aliases={"metabolism": "metabolism_C_affects_anchor"},
        supervised_drugs=len(supervised_ids), test_drugs=len(test_ids), model_graph_drugs=len(graph_rows),
        supported_Map_labels=supported_labels, unsupported_Map_labels=sorted(set(all_labels) - set(supported_labels)),
        test_unsupported_Map_labels=sorted(set(label_counts["test"]) - set(supported_labels)),
        stereo_state_counts=dict(Counter(row["stereo_state"] for row in graph_rows)),
        stereo_state_origin_counts=dict(Counter(row["stereo_state_origin"] for row in graph_rows)),
        stereo_state_note="States preserve the current graph loader rules evaluated on the full structure source; family-inferred racemate is a model heuristic, not verified formulation evidence.",
        overlap_validation={"train_validation_unordered_pairs": 0, "train_test_unordered_pairs": 0,
                            "validation_test_unordered_pairs": 0, "heldout_ids_in_supervised": 0,
                            "heldout_exact_isomeric_smiles_in_supervised": 0},
        test_order="Filtered original drug_pairs_all.csv and comparison_groups_all.csv order; A/B direction never changed.",
        test_label_note="Original dataset labels and mapping provenance are retained; same labels do not establish equal pharmacology.",
        source_sha256=source_hashes, prepared_sha256={name: sha256(output / name) for name in outputs})
    (output / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--output", type=Path, default=ROOT / "prepared")
    parser.add_argument("--stereo-csv", type=Path)
    parser.add_argument("--test-scope", choices=["metabolism_C_affects_anchor"], default="metabolism_C_affects_anchor")
    parser.add_argument("--anchor-ids", nargs="+", default=DEFAULT_ANCHORS)
    parser.add_argument("--val-fraction", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    manifest = prepare(args.data_dir, args.pairs_dir, args.output, args.test_scope,
                       args.val_fraction, args.seed, args.anchor_ids, args.stereo_csv)
    print(json.dumps({key: value for key, value in manifest.items() if not key.endswith("sha256")},
                     ensure_ascii=False, indent=2))
