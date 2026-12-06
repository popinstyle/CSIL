
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem

REGISTRY = Path(__file__).with_name('smarts_registry.json')
PRIMARY_FILES = ('smarts_hit_rates.csv', 'smarts_paired_comparison.csv',
                 'chiral_feature_comparison.csv')


def load_registry(path=REGISTRY):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    for drug, anchor in value['anchors'].items():
        query = Chem.MolFromSmarts(anchor['isomeric_smarts'])
        if query is None or anchor['cip'] not in ('R', 'S'):
            raise ValueError('Invalid chiral anchor SMARTS/CIP: ' + drug)
    ids = [r['id'] for r in value['annotations']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate annotation IDs')
    for row in value['annotations']:
        query = Chem.MolFromSmarts(row['smarts'])
        if query is None:
            raise ValueError('Invalid SMARTS: ' + row['id'])
        maps = [a.GetAtomMapNum() for a in query.GetAtoms() if a.GetAtomMapNum()]
        if len(maps) != len(set(maps)) or not set(row['target_maps']) <= set(maps):
            raise ValueError('Invalid target atom maps: ' + row['id'])
    return value


def _motif_sets(variant, occurrences):
    motifs = variant['motifs']
    all_atoms = [a for m in motifs for a in m['atom_indices']]
    n_atoms = Chem.MolFromSmiles(variant['smiles']).GetNumAtoms()
    if sorted(all_atoms) != list(range(n_atoms)):
        raise ValueError('Model motifs must partition full-molecule atoms')
    if [m['motif'] for m in motifs] != list(range(len(motifs))):
        raise ValueError('Noncontiguous motif slots')
    owner = {a: m['motif'] for m in motifs for a in m['atom_indices']}
    return sorted({tuple(sorted({owner[a] for a in atoms})) for atoms in occurrences})


def match_annotation(meta, annotation):
    
    query = Chem.MolFromSmarts(annotation['smarts'])
    if query is None:
        raise ValueError('Invalid SMARTS: ' + annotation['id'])
    positions = [a.GetIdx() for a in query.GetAtoms()
                 if a.GetAtomMapNum() in annotation['target_maps']]
    if len(positions) != len(annotation['target_maps']):
        raise ValueError('Missing/duplicate target atom maps')
    audit = []
    for index, variant in enumerate(meta['variants']):
        mol = Chem.MolFromSmiles(variant['smiles'])
        matches = mol.GetSubstructMatches(query, useChirality=False, uniquify=False, maxMatches=4097)
        if len(matches) >= 4097:
            return dict(status='match_enumeration_limit', variants=audit, required_motif_sets=[])
        atoms = sorted({tuple(sorted(match[p] for p in positions)) for match in matches})
        required = _motif_sets(variant, atoms)
        audit.append(dict(variant=index, smiles=variant['smiles'], atom_occurrences=atoms,
                          required_motif_sets=required))
    if not audit or any(not r['atom_occurrences'] for r in audit):
        status = 'no_match_in_at_least_one_variant'
    elif not meta.get('slot_validation', {}).get('valid', True):
        status = 'invalid_model_motif_slots'
    elif any(r['required_motif_sets'] != audit[0]['required_motif_sets'] for r in audit[1:]):
        status = 'variant_motif_mapping_disagrees'
    else:
        status = 'matched'
    return dict(status=status, variants=audit,
                required_motif_sets=audit[0]['required_motif_sets'] if status == 'matched' else [])


def match_chirality(meta, anchor):
    
    query = Chem.MolFromSmarts(anchor['isomeric_smarts'])
    opposite = Chem.MolFromSmarts(anchor['isomeric_smarts'])
    for atom in opposite.GetAtoms():
        atom.InvertChirality()
    audit = []
    for i, variant in enumerate(meta['variants']):
        mol = Chem.MolFromSmiles(variant['smiles'])
        centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
        atoms = [idx for idx, cip in centers if cip == anchor['cip']]
        exact = (mol.GetNumAtoms() == query.GetNumAtoms() and mol.GetNumBonds() == query.GetNumBonds()
                 and mol.HasSubstructMatch(query, useChirality=True))
        wrong = mol.HasSubstructMatch(opposite, useChirality=True)
        valid = exact and not wrong and len(centers) == len(atoms) == 1
        audit.append(dict(variant=i, smiles=variant['smiles'], centers=centers,
                          chiral_smarts_match=exact, opposite_chiral_smarts_match=wrong,
                          achiral_smarts_match=mol.HasSubstructMatch(query, useChirality=False),
                          valid=valid, required_motif_sets=_motif_sets(variant, [atoms]) if valid else []))
    status = 'matched' if audit and all(r['valid'] for r in audit) else 'chirality_mismatch_or_unspecified'
    if status == 'matched' and (not meta.get('slot_validation', {}).get('valid', True) or
            any(r['required_motif_sets'] != audit[0]['required_motif_sets'] for r in audit[1:])):
        status = 'invalid_model_motif_slots'
    return dict(status=status, expected_cip=anchor['cip'], variants=audit,
                required_motif_sets=audit[0]['required_motif_sets'] if status == 'matched' else [])


def topk_selections(values, k):
    
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or k < 1:
        raise ValueError('Invalid attention scores or k')
    order = sorted(range(len(values)), key=lambda i: -values[i])
    chosen, cursor, k = set(), 0, min(k, len(values))
    while cursor < len(order):
        stop = cursor + 1
        while stop < len(order) and np.isclose(values[order[stop]], values[order[cursor]], rtol=1e-7, atol=1e-10):
            stop += 1
        tied = order[cursor:stop]
        remaining = k - len(chosen)
        if remaining <= len(tied):
            return [chosen | set(combo) for combo in itertools.combinations(tied, remaining)]
        chosen.update(tied)
        cursor = stop
    raise AssertionError('Unreachable ranking state')


def coverage_metrics(values, required_motif_sets, k):
    
    if not required_motif_sets:
        return None, None
    required = [set(r) for r in required_motif_sets]
    if any(not r or min(r) < 0 or max(r) >= len(values) for r in required):
        raise ValueError('Annotation indexes a missing motif')
    hit = lambda selected: any(r <= selected for r in required)
    selections = topk_selections(values, k)
    baseline = itertools.combinations(range(len(values)), min(k, len(values)))
    return (float(np.mean([hit(s) for s in selections])),
            float(np.mean([hit(set(s)) for s in baseline])))


def build_audit(metadata, registry):
    matches, chiral, rows = {}, {}, []
    for drug in sorted(set(metadata) & set(registry['anchors'])):
        for annotation in registry['annotations']:
            if drug not in annotation['drug_evidence']:
                continue
            result = match_annotation(metadata[drug], annotation)
            matches[(drug, annotation['id'])] = result
            rows.append(dict(anchor_id=drug, annotation_id=annotation['id'], kind=annotation['category'],
                             smarts=annotation['smarts'], target_maps=annotation['target_maps'],
                             evidence=annotation['drug_evidence'][drug], sources=annotation['sources'],
                             note=annotation['note'], **result))
        chiral[drug] = match_chirality(metadata[drug], registry['anchors'][drug])
        rows.append(dict(anchor_id=drug, annotation_id='chiral_center', kind='structural_chirality',
                         smarts=registry['anchors'][drug]['isomeric_smarts'], target_maps=[],
                         evidence={'level': 'dataset_structure'}, sources=[],
                         note='Chiral-center motif is separate from the global atomless stereo token.', **chiral[drug]))
    return matches, chiral, rows


def summarize(rows, identities, fields):
    
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in identities)].append(row)
    results = []
    for identity, members in groups.items():
        result = dict(zip(identities, identity))
        result.update(n_rows=len(members), n_unique_C=len({r['fixed_drug_id'] for r in members}))
        for field in fields:
            vals = [float(r[field]) for r in members if r.get(field) is not None]
            result['n_eligible_' + field] = len(vals)
            result['n_missing_' + field] = len(members) - len(vals)
            result['mean_' + field] = float(np.mean(vals)) if vals else None
        results.append(result)
    return results


def evaluate_smarts(metadata, comparisons, scores, epoch, registry_path=REGISTRY):
    from epoch_attention import _context, _scopes
    registry = load_registry(registry_path)
    matches, chiral, audit = build_audit(metadata, registry)
    hits, paired, chiral_rows = [], [], []
    for comparison in comparisons:
        context = _context(comparison, epoch)
        drugs = [comparison['isomer_' + side + '_id'] for side in ('1', '2')]
        vectors = [np.asarray(scores[(comparison['unit_id'], side)], dtype=float) for side in ('1', '2')]
        for drug, vector in zip(drugs, vectors):
            if len(vector) != metadata[drug]['num_motifs'] + 1 or not np.isfinite(vector).all() or np.any(vector < 0) or not np.isclose(vector.sum(), 1):
                raise ValueError('Invalid full motif+stereo attention vector for ' + drug)
        for scope in _scopes(comparison):
            base = dict(context, scope=scope)
            for annotation in registry['annotations']:
                if not any(drug in annotation['drug_evidence'] for drug in drugs):
                    continue
                both = dict(base, annotation_id=annotation['id'], category=annotation['category'],
                            pair_enzyme_ground_truth=False)
                for side, drug, vector in zip(('1', '2'), drugs, vectors):
                    evidence = annotation['drug_evidence'].get(drug)
                    match = matches.get((drug, annotation['id']), {'status': 'not_annotated', 'required_motif_sets': []})
                    row = dict(base, isomer_side=side, anchor_id=drug, annotation_id=annotation['id'],
                               annotation_name=annotation['name'], category=annotation['category'],
                               evidence_level=evidence['level'] if evidence else 'not_annotated',
                               enzyme=evidence['enzyme'] if evidence else '',
                               site_ground_truth=evidence['site_ground_truth'] if evidence else False,
                               pair_enzyme_ground_truth=False, match_status=match['status'],
                               required_motif_sets=match['required_motif_sets'], n_ordinary_motifs=len(vector)-1,
                               source_Map=int(comparison['Map_' + side]))
                    for k in (1, 2):
                        hit, chance = coverage_metrics(vector[:-1], match['required_motif_sets'], k)
                        row.update({'hit_at_' + str(k): hit, 'random_hit_at_' + str(k): chance,
                                    'enrichment_at_' + str(k): hit/chance if chance else None,
                                    'effective_k_' + str(k): min(k, len(vector)-1),
                                    'rank_discrimination_at_' + str(k): k < len(vector)-1})
                        both['hit_at_%d_%s' % (k, side)] = hit
                    both['evidence_level_' + side] = row['evidence_level']
                    both['site_ground_truth_' + side] = row['site_ground_truth']
                    both['match_status_' + side] = row['match_status']
                    hits.append(row)
                for k in (1, 2):
                    a, b = both['hit_at_%d_1' % k], both['hit_at_%d_2' % k]
                    both['both_hit_at_' + str(k)] = a*b if a is not None and b is not None else None
                    both['delta_hit_at_%d_2_minus_1' % k] = b-a if a is not None and b is not None else None
                both['both_have_site_ground_truth'] = all(both['site_ground_truth_' + s] for s in ('1', '2'))
                paired.append(both)
            cr = dict(base)
            for side, drug, vector in zip(('1', '2'), drugs, vectors):
                cm = chiral.get(drug, {'status': 'not_registered', 'required_motif_sets': [], 'expected_cip': ''})
                cr['expected_cip_' + side] = cm['expected_cip']
                cr['chiral_match_status_' + side] = cm['status']
                cr['chiral_center_motif_sets_' + side] = cm['required_motif_sets']
                center_slots = set(itertools.chain.from_iterable(cm['required_motif_sets']))
                cr['center_motif_attention_share_' + side] = float(sum(vector[i] for i in center_slots)) if center_slots else None
                cr['stereo_attention_share_' + side] = float(vector[-1])
                for k in (1, 2):
                    hit, chance = coverage_metrics(vector[:-1], cm['required_motif_sets'], k)
                    selected, baseline = coverage_metrics(vector, [[len(vector)-1]], k)
                    cr['center_hit_at_%d_%s' % (k, side)] = hit
                    cr['center_random_at_%d_%s' % (k, side)] = chance
                    cr['stereo_selection_at_%d_%s' % (k, side)] = selected
                    cr['stereo_random_at_%d_%s' % (k, side)] = baseline
            for field in ('center_motif_attention_share', 'stereo_attention_share', 'center_hit_at_1',
                          'center_hit_at_2', 'stereo_selection_at_1', 'stereo_selection_at_2'):
                a, b = cr[field + '_1'], cr[field + '_2']
                cr[field + '_delta_2_minus_1'] = b-a if a is not None and b is not None else None
            chiral_rows.append(cr)
    identities = ['fold', 'epoch', 'scope', 'enantiomer_pair_id', 'anchor_id', 'anchor_position',
                  'source_Map', 'annotation_id', 'category', 'evidence_level', 'enzyme', 'site_ground_truth',
                  'pair_enzyme_ground_truth', 'n_ordinary_motifs']
    hit_summary = summarize(hits, identities, ['hit_at_1', 'hit_at_2', 'random_hit_at_1', 'random_hit_at_2',
                                             'enrichment_at_1', 'enrichment_at_2'])
    chiral_fields = [k for k in (chiral_rows[0] if chiral_rows else [])
                     if k.startswith(('center_hit_', 'center_random_', 'stereo_selection_', 'stereo_random_',
                                      'stereo_attention_share_', 'center_motif_attention_share_'))]
    chiral_summary = summarize(chiral_rows, ['fold', 'epoch', 'scope', 'enantiomer_pair_id', 'anchor_position',
        'isomer_1_id', 'isomer_2_id', 'Map_1', 'Map_2', 'expected_cip_1', 'expected_cip_2'], chiral_fields)
    tables = {'smarts_match_audit.csv': audit, 'smarts_pair_hits.csv': hits, 'smarts_hit_rates.csv': hit_summary,
              'smarts_paired_comparison.csv': paired, 'chiral_feature_comparison.csv': chiral_rows,
              'chiral_feature_summary.csv': chiral_summary}
    method = dict(registry_sha256=hashlib.sha256(Path(registry_path).read_bytes()).hexdigest(),
                  evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  hit_definition='Top-k ordinary motif union fully covers at least one SMARTS target occurrence.',
                  tie_rule='Uniform boundary-tie selection; paired both-hit is expectation under independent tie breaking.',
                  random_baseline='Exact uniform k-of-N motif selection; retains each annotation required motif sets.',
                  stereo='Selection rate among all motifs + stereo; no biological stereo-token ground truth.',
                  enzyme='Drug-level site concordance only. C/enzyme evidence is absent; pair enzyme ground truth is false.',
                  evidence='Report each annotation/evidence level separately; missing is NA, never a miss.',
                  n_registered_anchors=len(chiral), n_annotation_matches=sum(r['status']=='matched' for r in audit),
                  n_annotation_audit_rows=len(audit))
    return tables, method
