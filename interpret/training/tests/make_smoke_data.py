
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"engine"))
from train import digest, read_csv, write_json

def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def make_subset(source, target):
    if target.exists():
        raise FileExistsError('Use a fresh smoke-test directory: ' + str(target))
    target.mkdir(parents=True)
    graphs = read_csv(source / 'graph_drugs.csv')
    by_id = {r['drug_id']: r for r in graphs}
    comparisons = read_csv(source / 'test_comparisons.csv')
    small_groups = []
    for pair_id in sorted({r['enantiomer_pair_id'] for r in comparisons}):
        candidates = [r for r in comparisons if r['enantiomer_pair_id'] == pair_id and r['fixed_position'] == 'a' and r['Maps_1'] == r['Maps_2'] == '44']
        small_groups.append(min(candidates, key=lambda r: len(by_id[r['fixed_drug_id']]['canonical_isomeric_smiles'])))
    forward = [r for r in comparisons if r['fixed_position'] == 'b' and r['Maps_1'] == r['Maps_2'] == '44']
    if forward:
        small_groups.append(min(forward, key=lambda r: len(by_id[r['fixed_drug_id']]['canonical_isomeric_smiles'])))
    group_ids = {r['unit_id'] for r in small_groups}
    pairs = [r for r in read_csv(source / 'test_pairs.csv') if r['unit_id'] in group_ids]
    supervised = read_csv(source / 'supervised_rows.csv')
    small_supervised = []
    for role, n in (('train', 8), ('validation', 4)):
        for label in (4, 45):
            candidates = [r for r in supervised if r['partition'] == role and int(r['Map']) == label]
            candidates.sort(key=lambda r: sum(len(by_id[r[k]]['canonical_isomeric_smiles']) for k in ('drugA', 'drugB')))
            small_supervised.extend(candidates[:n])
    ids = {r[k] for r in small_supervised + pairs for k in ('drugA', 'drugB')}
    label_map = read_csv(source / 'label_map.csv')
    for row in label_map:
        if 'training_supported' in row:
            row['training_supported'] = str(int(int(row['Map']) in (4, 45)))
    outputs = {'supervised_rows.csv': small_supervised, 'test_pairs.csv': pairs,
               'test_comparisons.csv': small_groups, 'graph_drugs.csv': [r for r in graphs if r['drug_id'] in ids],
               'excluded_drugs.csv': read_csv(source / 'excluded_drugs.csv'), 'label_map.csv': label_map}
    for name, rows in outputs.items():
        write_csv(target / name, rows)
    manifest = json.loads((source / 'manifest.json').read_text())
    manifest.update(smoke_test_only=True, source_prepared_manifest_sha256=digest(source / 'manifest.json'),
                    train_rows=16, validation_rows=8, test_rows=len(pairs), test_pairs=len(pairs),
                    test_comparison_groups=len(small_groups), model_graph_drugs=len(ids),
                    supported_Map_labels=[4, 45], unsupported_Map_labels=[i for i in range(1, manifest['event_num'] + 1) if i not in (4, 45)],
                    prepared_sha256={name: digest(target / name) for name in outputs})
    write_json(target / 'manifest.json', manifest)
    return manifest
