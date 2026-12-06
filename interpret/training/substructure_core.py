
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / 'substructure_registry.json'
EXPECTED = {'DB08496': 152, 'DB14055': 152, 'DB09239': 50, 'DB14068': 50}
METRICS = ('component_hit', 'full_substructure_hit', 'single_motif_full_hit')
PROTOCOL = {
    'component_hit': 'Any selected motif contains a complete, explicitly allowed multi-atom component at the annotated location.',
    'full_substructure_hit': 'The union of Top-k motif atoms covers one entire annotated substructure occurrence. Components of different occurrences cannot be mixed.',
    'single_motif_full_hit': 'At least one selected motif alone contains one entire annotated substructure occurrence.',
    'full_substructure_hit_is_coverage': 'Coverage of a region, not a claim that a disconnected fragment is an enzyme substrate.',
    'ranking': 'Unchanged model scores across all ordinary anchor motifs; no filtering/reranking by annotations; no global/stereo token.',
    'ties': 'Expected hit over all equally likely selections at boundary ties (rtol=1e-7, atol=1e-10); fractional counts possible.',
    'effect_epsilon': 1e-7,
    'no_effect': 'Only effect scores > epsilon are selectable. Empty selection is a miss retained in the denominator.',
    'random': 'Exact uniform selections from all ordinary motif slots, with the same effective k per DDI; not a permutation p-value.',
    'aggregation': 'Per drug, per annotation, per method. No pooled ANY-target rate; independent categories must not be merged.',
    'scope': 'Both enantiomers have original C->anchor metabolism labels. These do not specify the responsible enzyme for each DDI.',
    'followup': 'Exploratory revision after prior results; not an independent prospective validation. No hit-rate-based model selection.'
}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict, tuple)) else v for k, v in row.items()})

def cohort(comparisons, exact=True):
    records, seen_c = {}, set()
    valid_pairs = {('DB08496','DB14055'), ('DB09239','DB14068')}
    for c in comparisons:
        require((c['isomer_1_id'], c['isomer_2_id']) in valid_pairs, 'Unexpected anchor pair')
        require(c['fixed_position'] == 'a', 'Original C must be drug A')
        group = (c['isomer_1_id'], c['isomer_2_id'], c['fixed_drug_id'])
        require(group not in seen_c, 'Duplicate common-C group'); seen_c.add(group)
        for side in ('1', '2'):
            key = (c['unit_id'], side)
            require(key not in records, 'Duplicate unit')
            require(str(c['Map_'+side]) in ('4', '45') and int(c['Map_'+side]) == int(c['Maps_'+side])+1, 'Both labels must be C->anchor metabolism')
            drug = c['isomer_'+side+'_id']
            require(c['drugA_'+side] == c['fixed_drug_id'] and c['drugB_'+side] == drug, 'Wrong source direction')
            records[key] = dict(unit_id=key[0], isomer_side=side, drug_id=drug,
                fixed_drug_id=c['fixed_drug_id'], source_Map=int(c['Map_'+side]))
    if exact:
        require(dict(Counter(r['drug_id'] for r in records.values())) == EXPECTED, 'Require 152/152/50/50 DDI rows')
    return records

def normalized_metadata(raw, architecture):
    
    out = {}
    for drug in EXPECTED:
        r = raw['drugs'][drug]
        if architecture == 'your_method':
            require(r['slot_validation']['valid'], 'Invalid own motif slots: '+drug)
            variants = [dict(smiles=v['smiles'], motifs=[m['atom_indices'] for m in v['motifs']]) for v in r['variants']]
        else:
            require(r.get('unknown_motifs', 0) == 0, 'Unknown anchor motif')
            variants = [dict(smiles=r['model_smiles'], motifs=[m['atom_indices'] for m in r['motifs']])]
        require(all(len(v['motifs']) == r['num_motifs'] for v in variants), 'Motif slot count mismatch')
        out[drug] = dict(num_motifs=r['num_motifs'], variants=variants)
    return out

def _connected(mol, atoms):
    atoms = set(atoms)
    if len(atoms) < 2: return False
    seen = {next(iter(atoms))}
    while True:
        new = seen | {a.GetIdx() for i in seen for a in mol.GetAtomWithIdx(i).GetNeighbors() if a.GetIdx() in atoms}
        if new == seen: return seen == atoms
        seen = new

def map_annotation(anchor, ann, variant):
    ref, mol = Chem.MolFromSmiles(anchor['reference_smiles']), Chem.MolFromSmiles(variant['smiles'])
    require(ref is not None and mol is not None, 'Invalid SMILES')
    require(Chem.MolToSmiles(ref, isomericSmiles=True) == Chem.MolToSmiles(mol, isomericSmiles=True), 'Drug structure/stereochemistry mismatch')
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    require(len(centers) == 1 and centers[0][1] == anchor['cip'], 'Wrong or unspecified chirality')
    targets, components = ann['reference_occurrences'], ann['component_occurrences']
    for atoms in targets + components:
        require(len(atoms) == len(set(atoms)) and all(0 <= i < ref.GetNumAtoms() for i in atoms), 'Invalid reference atom index')
        require(_connected(ref, atoms), 'Targets/components must be connected multi-atom substructures')
    require(all(any(set(c) <= set(t) for t in targets) for c in components), 'Component outside its target')
    matches = mol.GetSubstructMatches(ref, useChirality=True, uniquify=False, maxMatches=4096)
    require(0 < len(matches) < 4096, 'Missing or truncated full molecular graph mapping')
    possibilities = set()
    for match in matches:
        t = tuple(sorted({tuple(sorted(match[i] for i in atomset)) for atomset in targets}))
        c = tuple(sorted({tuple(sorted(match[i] for i in atomset)) for atomset in components}))
        possibilities.add((t, c))
    require(len(possibilities) == 1, 'Ambiguous positional annotation under graph symmetry')
    targets, components = next(iter(possibilities))
    motifs = tuple(tuple(sorted(m)) for m in variant['motifs'])
    require(all(len(m) > 0 and len(m) == len(set(m)) for m in motifs), 'Invalid motif atom list')
    require(set().union(*map(set, motifs)) == set(range(mol.GetNumAtoms())), 'Motifs do not cover the molecular graph')
    positive = [i for i, m in enumerate(motifs) if any(set(c) <= set(m) for c in components)]
    full = [i for i, m in enumerate(motifs) if any(set(t) <= set(m) for t in targets)]
    return dict(motifs=motifs, targets=targets, components=components,
                component_motifs=positive, single_full_motifs=full,
                target_smarts=[Chem.MolFragmentToSmarts(mol, list(t), isomericSmarts=False) for t in targets])

def build_mappings(metadata, registry):
    result, audit = {}, []
    for drug, meta in metadata.items():
        for ann in registry['annotations']:
            if drug not in ann['drug_evidence']: continue
            mappings = [map_annotation(registry['anchors'][drug], ann, v) for v in meta['variants']]
            result[(drug, ann['id'])] = mappings
            for j, m in enumerate(mappings):
                audit.append(dict(drug_id=drug, drug=registry['anchors'][drug]['name'], annotation_id=ann['id'],
                    target=ann['name_zh'], category=ann['category'], **ann['drug_evidence'][drug], variant=j,
                    smiles=meta['variants'][j]['smiles'], num_motifs=meta['num_motifs'],
                    target_atoms=m['targets'], target_smarts=m['target_smarts'], allowed_component_atoms=m['components'],
                    component_motif_indices=m['component_motifs'], single_full_motif_indices=m['single_full_motifs'],
                    mapping_rule='complete contextual component contained in actual motif; not token-type equality'))
    return result, audit

def topk_sets(scores, k, epsilon=None):
    values = np.asarray(scores, dtype=float)
    require(values.ndim == 1 and len(values) > 0 and np.isfinite(values).all() and (values >= 0).all(), 'Invalid motif scores')
    require(k >= 1, 'Top-k must be positive')
    eligible = np.flatnonzero(values > epsilon) if epsilon is not None else np.arange(len(values))
    n = min(k, len(eligible))
    if n == 0: return [frozenset()], 0
    cutoff = np.sort(values[eligible])[::-1][n-1]
    tied = eligible[np.isclose(values[eligible], cutoff, rtol=1e-7, atol=1e-10)]
    above = eligible[(values[eligible] > cutoff) & ~np.isclose(values[eligible], cutoff, rtol=1e-7, atol=1e-10)]
    choices = [frozenset(map(int, itertools.chain(above, subset))) for subset in itertools.combinations(tied, n-len(above))]
    require(bool(choices) and all(len(s) == n for s in choices), 'Invalid boundary tie selection')
    return choices, n

def metrics(selection, mapping):
    chosen = [set(mapping['motifs'][i]) for i in selection]
    union = set().union(*chosen)
    targets = list(map(set, mapping['targets']))
    return dict(component_hit=float(bool(set(selection) & set(mapping['component_motifs']))),
        full_substructure_hit=float(any(t <= union for t in targets)),
        single_motif_full_hit=float(any(t <= m for t in targets for m in chosen)))

def expected(choices, mappings):
    rows = [dict(zip(METRICS, (min(metrics(s, m)[metric] for m in mappings) for metric in METRICS))) for s in choices]
    return {metric: math.fsum(r[metric] for r in rows)/len(rows) for metric in METRICS}

def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['method'], r['epoch'], r['drug_id'], r['annotation_id'], r['top_k'])].append(r)
    out = []
    for (method, epoch, drug, ann, k), group in groups.items():
        first = group[0]
        for metric in METRICS:
            hits = math.fsum(r[metric] for r in group)
            random = math.fsum(r['random_'+metric] for r in group)/len(group)
            out.append(dict(method=method, epoch=epoch, drug_id=drug, drug=first['drug'], annotation_id=ann,
                target=first['target'], category=first['category'], evidence_level=first['evidence_level'], enzyme=first['enzyme'],
                top_k=k, metric=metric, n_ddi=len(group), number_of_hits=hits, hit_ratio=hits/len(group),
                hit_ratio_percent=100*hits/len(group), random_hit_ratio=random, excess_over_random=hits/len(group)-random,
                num_motifs=first['num_motifs'], n_empty_selections=sum(r['effective_k'] == 0 for r in group),
                n_boundary_ties=sum(r['tie_choices'] > 1 for r in group)))
    return out

def evaluate(metadata, comparisons, scores, method, epoch, registry=None, exact=True, epsilon=None):
    registry = registry or json.loads(REGISTRY.read_text())
    records = cohort(comparisons, exact=exact)
    require(set(scores) == set(records), 'Missing/extra DDI score records')
    mappings, audit = build_mappings(metadata, registry)
    annotations = {a['id']: a for a in registry['annotations']}
    random_cache, rows = {}, []
    for key, rec in records.items():
        drug = rec['drug_id']; n = metadata[drug]['num_motifs']
        require(len(scores[key]) == n, 'Wrong score count/global token included')
        for k in (1, 2):
            choices, effective_k = topk_sets(scores[key], k, epsilon)
            for (d, annotation_id), mm in mappings.items():
                if d != drug: continue
                ann = annotations[annotation_id]
                rand_key = (drug, annotation_id, effective_k)
                if rand_key not in random_cache:
                    random_cache[rand_key] = expected(list(itertools.combinations(range(n), effective_k)), mm)
                val = expected(choices, mm)
                rows.append(dict(**rec, drug=registry['anchors'][drug]['name'], method=method, epoch=epoch,
                    annotation_id=annotation_id, target=ann['name_zh'], category=ann['category'],
                    evidence_level=ann['drug_evidence'][drug]['level'], enzyme=ann['drug_evidence'][drug]['enzyme'],
                    top_k=k, effective_k=effective_k, num_motifs=n, tie_choices=len(choices),
                    possible_topk_indices=sorted(set().union(*choices)),
                    **val, **{'random_'+m:v for m,v in random_cache[rand_key].items()}))
    return {'substructure_pair_hits.csv': rows, 'substructure_hit_rates.csv': summarize(rows),
            'substructure_mapping_audit.csv': audit}

def write_evaluation(output, tables, provenance):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items(): write_csv(output/name, rows)
    write_json(output/'substructure_registry_used.json', json.loads(REGISTRY.read_text()))
    write_json(output/'protocol.json', PROTOCOL)
    write_json(output/'COMPLETE.json', dict(status='complete', **provenance,
        registry_sha256=sha256(REGISTRY), evaluator_sha256=sha256(Path(__file__)),
        output_sha256={p.name:sha256(p) for p in output.iterdir() if p.is_file()}))
