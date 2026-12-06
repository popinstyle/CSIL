
import argparse
from collections import Counter
from pathlib import Path

from prepare import read_csv, require

SCOPE = 'metabolism_C_affects_anchor'
EXPECTED_GROUPS = {'DB08496__DB14055': 152, 'DB09239__DB14068': 50}
EXPECTED_ROWS = {'DB08496': 152, 'DB14055': 152, 'DB09239': 50, 'DB14068': 50}
NAMES = {'DB08496': '(R)-warfarin', 'DB14055': '(S)-warfarin',
         'DB09239': 'Niguldipine', 'DB14068': 'Dexniguldipine'}


def eligible(row):
    return row['fixed_position'] == 'a' and all(str(row['Maps_' + s]) in ('3', '44') for s in ('1', '2'))


def select_subset(comparisons, pairs):
    selected = [r for r in comparisons if r['enantiomer_pair_id'] in EXPECTED_GROUPS and eligible(r)]
    ids = {r['unit_id'] for r in selected}
    return selected, [r for r in pairs if r['unit_id'] in ids]


def validate_subset(comparisons, pairs, exact_counts=True):
    require(bool(comparisons), 'Empty C_affects_anchor subset')
    units, common, source_indices, ordered_pairs = {}, set(), set(), set()
    by_pair, by_anchor, labels = Counter(), Counter(), Counter()
    for r in comparisons:
        unit = r['unit_id']
        require(unit not in units, 'Duplicate comparison unit: ' + unit)
        require(eligible(r), 'Both isomers must have C_affects_anchor metabolism labels: ' + unit)
        pair = r['enantiomer_pair_id']
        require(pair in EXPECTED_GROUPS, 'Unexpected anchor pair: ' + pair)
        require(pair == r['isomer_1_id'] + '__' + r['isomer_2_id'], 'Wrong isomer order/identity')
        key = (pair, r['fixed_drug_id'])
        require(key not in common, 'Common C repeated for an isomer pair')
        common.add(key)
        for side in ('1', '2'):
            require(r['drugA_' + side] == r['fixed_drug_id'], 'C must be drugA for both records')
            require(r['drugB_' + side] == r['isomer_' + side + '_id'], 'Anchor must be drugB')
            require(int(r['Map_' + side]) == int(r['Maps_' + side]) + 1, 'Map/Maps mismatch')
            by_anchor[r['isomer_' + side + '_id']] += 1
        units[unit] = r
        by_pair[pair] += 1
        labels[(pair, r['Maps_1'], r['Maps_2'])] += 1
    seen = set()
    for r in pairs:
        key = (r['unit_id'], str(r['isomer_side']))
        require(key not in seen and key[0] in units and key[1] in ('1', '2'), 'Missing/extra/duplicate paired side')
        comp = units[key[0]]
        for field in ('drugA', 'drugB', 'Map', 'Maps'):
            require(str(r[field]) == str(comp[field + '_' + key[1]]), 'Pair/comparison mismatch: ' + field)
        require(r.get('anchor_position', 'drugB') == 'drugB', 'Wrong anchor position')
        require(r.get('current_partition', 'test') == 'test', 'Selected DDI row is not test')
        directed = (r['drugA'], r['drugB'])
        require(directed not in ordered_pairs, 'Duplicate directed DDI')
        ordered_pairs.add(directed)
        index = r.get('final_csv_row', r.get('final_csv_data_row0'))
        require(index is not None and index not in source_indices, 'Missing/duplicate original row index')
        source_indices.add(index)
        seen.add(key)
    require(seen == {(u, s) for u in units for s in ('1', '2')}, 'Every group requires exactly two DDI rows')
    if exact_counts:
        require(dict(by_pair) == EXPECTED_GROUPS, 'Expected exactly 152 warfarin and 50 niguldipine groups: ' + str(by_pair))
        require(dict(by_anchor) == EXPECTED_ROWS, 'Expected per-anchor DDI counts 152/152/50/50')
    return dict(scope=SCOPE, comparison_groups=len(comparisons), ddi_rows=len(pairs),
                groups_by_anchor_pair=dict(by_pair), ddi_rows_by_anchor=dict(by_anchor),
                counts_by_label_pair=[dict(enantiomer_pair_id=p, Maps_1=a, Maps_2=b, n_groups=n)
                                      for (p, a, b), n in sorted(labels.items())],
                common_C_pairing='same C, original direction, both labels eligible',
                exact_requested_counts_checked=exact_counts)


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=Path(__file__).with_name('prepared'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    from train import verify_prepared
    manifest = verify_prepared(args.prepared)
    audit = validate_subset(read_csv(args.prepared / 'test_comparisons.csv'),
                            read_csv(args.prepared / 'test_pairs.csv'),
                            exact_counts=not manifest.get('smoke_test_only', False))
    result = json.dumps(audit, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as handle:
            handle.write(result)
    print(result)


if __name__ == '__main__':
    main()
