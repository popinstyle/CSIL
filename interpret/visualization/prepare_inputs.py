
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ANCHORS = {'R': 'DB08496', 'S': 'DB14055'}
TARGETS = {
    'ketone': {'display': '[C;X3](=O)-[CH2]',
               'context': '[#6]-[C;X3:1](=[O:2])-[CH2:3]-[CH;X4]'},
    'fused_benzene': {'display': 'c1ccccc1',
                     'context': 'c1c(O)[c:1]2[c:2][c:3][c:4][c:5][c:6]2oc1=O'},
}


def target_atoms(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Invalid indexed SMILES')
    result = {}
    for name, spec in TARGETS.items():
        query = Chem.MolFromSmarts(spec['context'])
        mapped = [a.GetIdx() for a in query.GetAtoms() if a.GetAtomMapNum()]
        matches = {tuple(sorted(match[i] for i in mapped))
                   for match in mol.GetSubstructMatches(query, uniquify=True)}
        if len(matches) != 1:
            raise ValueError('Expected one context-qualified target: ' + name)
        result[name] = list(next(iter(matches)))
    return result


def top1_weights(values):
    
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Invalid motif scores')
    tied = np.isclose(values, values.max(), rtol=1e-7, atol=1e-10)
    return tied.astype(float) / tied.sum()


def coverage(values, motifs, targets):
    weights = top1_weights(values)
    covered = {name: np.array([set(atoms) <= set(m['atom_indices']) for m in motifs])
               for name, atoms in targets.items()}
    scores = {name: float(weights @ indicator) for name, indicator in covered.items()}
    scores['total'] = float(weights @ np.logical_or.reduce(list(covered.values())))
    return scores, weights


def _read(path):
    return pd.read_csv(path, float_precision='round_trip')


def prepare(epoch_dir, metddi_dir, prepared_dir, output):
    epoch_dir, metddi_dir, prepared_dir, output = map(Path, (epoch_dir, metddi_dir, prepared_dir, output))
    output.mkdir(parents=True, exist_ok=True)
    attention = _read(epoch_dir / 'motif_attention_changes.csv')
    attention = attention[attention.family == 'warfarin'].copy()
    if attention.empty or attention.duplicated(['unit_id', 'motif']).any():
        raise ValueError('Missing or duplicate warfarin attention rows')
    epochs = attention.epoch.unique()
    if len(epochs) != 1:
        raise ValueError('Use one epoch only')
    epoch = int(epochs[0])
    cohort = _read(prepared_dir / 'test_pairs.csv')
    cohort = cohort[cohort.drugB.isin(ANCHORS.values())].copy()
    units = set(cohort.unit_id)
    if len(units) != 152 or len(cohort) != 304:
        raise ValueError('This figure requires the formal 152 paired-C / 304-DDI warfarin cohort')
    if cohort.duplicated(['unit_id', 'drugB']).any():
        raise ValueError('Duplicate held-out DDI pair')
    for unit, group in cohort.groupby('unit_id'):
        if set(group.drugB) != set(ANCHORS.values()) or group.drugA.nunique() != 1 or group.Map.nunique() != 1:
            raise ValueError('Unmatched fixed-C group: ' + unit)
    if set(attention.unit_id) != units or len(attention) != 456:
        raise ValueError('CSIL results do not match the held-out cohort')
    if set(attention.R_id) != {ANCHORS['R']} or set(attention.S_id) != {ANCHORS['S']}:
        raise ValueError('Unexpected R/S identity')
    fixed_by_unit = cohort.groupby('unit_id').drugA.first().to_dict()
    for row in attention.itertuples():
        if row.fixed_drug_id != fixed_by_unit[row.unit_id]:
            raise ValueError('Fixed partner mismatch')
    structures = json.loads((epoch_dir / 'structure_metadata.json').read_text())
    meta = json.loads((metddi_dir / 'drug_motif_metadata.json').read_text())
    reference = _read(metddi_dir / 'motif_effects.csv')
    reference = reference[reference.drug_id.isin(ANCHORS.values())].copy()
    if reference.duplicated(['unit_id', 'drug_id', 'motif_index']).any():
        raise ValueError('Duplicate MeTDDI motif scores')
    layout = {'targets': TARGETS, 'methods': {}}
    pairs, frequencies, diagnostics = [], [], []
    for method in ['MeTDDI', 'CSIL']:
        layout['methods'][method] = {}
        for side, drug_id in ANCHORS.items():
            if method == 'CSIL':
                variants = structures['drugs'][drug_id]['variants']
                if len(variants) != 1:
                    raise ValueError('Expected one explicit warfarin stereoisomer')
                variant = variants[0]
                smiles = variant['smiles']
                motifs = sorted(variant['motifs'], key=lambda m: m['motif'])
                motif_ids = [int(m['motif']) for m in motifs]
                if motif_ids != [0, 1, 2]:
                    raise ValueError('M0/M1/M2 partition changed; update panel b labels first')
                values = attention.pivot(index='unit_id', columns='motif', values='native_attention_' + side)
                values = values.loc[:, motif_ids]
                for row in attention.itertuples():
                    if set(json.loads(row.motif_atom_indices)) != set(motifs[int(row.motif)]['atom_indices']):
                        raise ValueError('CSIL motif atom membership disagrees with metadata')
            else:
                variant = meta['drugs'][drug_id]
                smiles = variant['model_smiles']
                motifs = sorted(variant['motifs'], key=lambda m: m['index'])
                motif_ids = [int(m['index']) for m in motifs]
                subset = reference[reference.drug_id == drug_id]
                values = subset.pivot(index='unit_id', columns='motif_index', values='original_attention')
                if set(values.columns) != set(motif_ids):
                    raise ValueError('MeTDDI motif scores incomplete')
                values = values.loc[:, motif_ids]
                for row in subset.itertuples():
                    if row.fixed_drug_id != fixed_by_unit.get(row.unit_id):
                        raise ValueError('MeTDDI fixed partner mismatch')
                    if set(json.loads(row.atom_indices)) != set(motifs[int(row.motif_index)]['atom_indices']):
                        raise ValueError('MeTDDI atom membership disagrees with metadata')
            if set(values.index) != units or values.isna().any().any():
                raise ValueError('Incomplete paired motif scores')
            mol = Chem.MolFromSmiles(smiles)
            centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
            if len(centers) != 1 or centers[0][1] != side:
                raise ValueError('Incorrect warfarin stereochemistry')
            targets = target_atoms(smiles)
            if method == 'CSIL':
                expected_motifs = {'ketone': 0, 'fused_benzene': 2}
                for name, index in expected_motifs.items():
                    if not set(targets[name]) <= set(motifs[index]['atom_indices']):
                        raise ValueError('CSIL partition labels no longer identify the expected regions')
                if centers[0][0] not in motifs[0]['atom_indices']:
                    raise ValueError('M0 no longer contains the chiral center')
            selected_counts = np.zeros(len(motifs))
            for unit, row in values.sort_index().iterrows():
                scores, weights = coverage(row.to_numpy(), motifs, targets)
                selected_counts += weights
                chosen = [motif_ids[i] for i in np.flatnonzero(weights)]
                pairs.append(dict(method=method, drug=side + '-warfarin', drug_id=drug_id,
                                  unit_id=unit, fixed_drug_id=fixed_by_unit[unit], top_k=1,
                                  ketone=scores['ketone'], fused_benzene=scores['fused_benzene'],
                                  total=scores['total'], selected_motifs=json.dumps(chosen),
                                  selection_weights=json.dumps(weights[weights > 0].tolist())))
            for i, m in enumerate(motifs):
                frequencies.append(dict(method=method, drug=side + '-warfarin', motif=motif_ids[i],
                                        token=m.get('token', m.get('fragment_smiles', '')),
                                        top1_count=float(selected_counts[i]), n_pairs=len(units)))
                for name, atoms in targets.items():
                    motif_atoms = set(m['atom_indices'])
                    overlap = len(motif_atoms & set(atoms))
                    diagnostics.append(dict(method=method, drug=side + '-warfarin', motif=motif_ids[i],
                                            target=name, covers_target=set(atoms) <= motif_atoms,
                                            target_atoms=len(atoms), motif_atoms=len(motif_atoms),
                                            target_recall=overlap / len(atoms), motif_purity=overlap / len(motif_atoms)))
            best = int(selected_counts.argmax())
            displayed = []
            for i, m in enumerate(motifs):
                covering = [name for name, atoms in targets.items() if set(atoms) <= set(m['atom_indices'])]
                if selected_counts[i] > 0 and (i == best or covering):
                    displayed.append({'motif': motif_ids[i], 'atom_indices': m['atom_indices'],
                                      'targets': covering, 'top1_count': float(selected_counts[i])})
            layout['methods'][method][side] = dict(smiles=smiles, targets=targets, center_atom=int(centers[0][0]),
                                                   motifs=motifs, displayed_motifs=displayed)
    pair_table = pd.DataFrame(pairs)
    summary = pair_table.groupby(['method', 'drug'], sort=False)[['ketone', 'fused_benzene', 'total']].sum().reset_index()
    summary['n_pairs'] = len(units)
    summary['top_k'] = 1
    for target in ['ketone', 'fused_benzene', 'total']:
        summary[target + '_percent'] = summary[target] / summary.n_pairs * 100
    transition = _read(epoch_dir / 'paired_topk_transitions.csv')
    transition = transition[(transition.family == 'warfarin') & (transition.top_k == 1)].copy()
    if transition.duplicated(['unit_id', 'motif']).any() or len(transition) != 456 or set(transition.unit_id) != units:
        raise ValueError('Missing or duplicate controlled paired selection states')
    cols = ['both', 'R_only', 'S_only', 'neither']
    if set(transition.epoch) != {epoch} or not np.allclose(transition[cols].sum(axis=1), 1):
        raise ValueError('Invalid transition probabilities or epoch')
    if not ((transition[cols].to_numpy() >= 0) & (transition[cols].to_numpy() <= 1)).all():
        raise ValueError('Invalid state probability range')
    states = transition.groupby('motif')[cols].mean().mul(100).reset_index()
    states['motif'] = states.motif.map({0: 'M0*', 1: 'M1', 2: 'M2'})
    states = states.rename(columns={c: c + '_percent' for c in cols})
    states['condition'], states['top_k'], states['n_common_C'] = 'Controlled R/S', 1, len(units)
    control_cols = ['controlled_attention_R', 'controlled_attention_S']
    for _, group in attention.groupby('unit_id'):
        if not np.allclose(group[control_cols].sum(axis=0), 1):
            raise ValueError('Controlled ordinary motif attention must sum to one')
    attention.to_csv(output / 'attention.csv', index=False, float_format='%.17g')
    states.to_csv(output / 'selection_states.csv', index=False, float_format='%.17g')
    pair_table.to_csv(output / 'pair_level_coverage.csv', index=False)
    summary.to_csv(output / 'target_coverage_summary.csv', index=False)
    pd.DataFrame(frequencies).to_csv(output / 'top1_frequency.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(output / 'motif_specificity.csv', index=False)
    transition.to_csv(output / 'paired_selection_states.csv', index=False, float_format='%.17g')
    attention.groupby('motif')[control_cols].mean().mul(100).to_csv(output / 'motif_attention_summary.csv')
    (output / 'structures.json').write_text(json.dumps(structures, indent=2) + '\n')
    (output / 'target_layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    used = [epoch_dir / name for name in ['motif_attention_changes.csv', 'paired_topk_transitions.csv', 'structure_metadata.json']]
    used += [metddi_dir / name for name in ['motif_effects.csv', 'drug_motif_metadata.json']]
    used += [prepared_dir / 'test_pairs.csv']
    audit = dict(status='passed', epoch=epoch, n_common_C=len(units), n_DDI=304,
                 indices_obtained_by='context-qualified mapped SMARTS on each indexed model SMILES',
                 panel_a='native Top-1 entire-region coverage; motif supersets allowed; total counts each DDI once',
                 panel_b='controlled ordinary motif attention, averaged within C over two reference ensembles',
                 panel_c='controlled selection states computed within each reference, then averaged within C',
                 ties='uniform expected selection among isclose(rtol=1e-7, atol=1e-10) Top-1 ties',
                 source_sha256={str(i) + '_' + p.name: hashlib.sha256(p.read_bytes()).hexdigest() for i, p in enumerate(used)})
    (output / 'INPUT_QA.json').write_text(json.dumps(audit, indent=2) + '\n')
    return audit
