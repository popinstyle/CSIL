
import copy
import re

import numpy as np
import torch
from rdkit import Chem


def center_info(graph):
    mol = Chem.MolFromSmiles(graph['explain_smiles'])
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    if len(centers) != 1 or centers[0][1] not in ('R', 'S'):
        raise ValueError('Intervention requires exactly one specified tetrahedral center')
    center, cip = centers[0]
    if graph['chiral_x'].shape[1] != 20 or graph['motif_x'].shape[1] != 9:
        raise ValueError('Unrecognized encoder schema: require full 11 determinant channels')
    if graph['atom_x'].shape[0] != mol.GetNumAtoms():
        raise ValueError('Atom order/graph mismatch')
    if graph['chiral_mask'].nonzero().flatten().tolist() != [center]:
        raise ValueError('Graph chiral mask does not match the molecule')
    if not torch.all(graph['atom_x'][:, -1] == 1):
        raise ValueError('Anchor has no valid 3D conformer; mirror experiment is not valid')
    expected = 1 if cip == 'R' else 2
    if graph['chiral_x'][center, :4].argmax().item() != expected:
        raise ValueError('CIP feature and molecular structure disagree')
    return center, cip, int(graph['atom_to_motif'][center])


def reflected_graph(graph, chiral_edges=False):
    center, cip, motif = center_info(graph)
    out = copy.deepcopy(graph)
    cip_start = out['atom_x'].shape[1] - 11
    out['atom_x'][:, [cip_start + 1, cip_start + 2]] = graph['atom_x'][:, [cip_start + 2, cip_start + 1]]
    out['atom_x'][:, -3] *= -1
    out['chiral_x'][:, [1, 2]] = graph['chiral_x'][:, [2, 1]]
    out['chiral_x'][:, 6] *= -1
    out['chiral_x'][:, 9] *= -1  
    out['motif_x'][:, [4, 5, 6, 7]] = graph['motif_x'][:, [5, 4, 7, 6]]
    if chiral_edges:
        out['atom_edge_attr'][:, -2] *= -1  
    if len(re.findall(r'@@?', graph['explain_smiles'])) != 1:
        raise ValueError('Expected one explicit tetrahedral stereo token')
    out['explain_smiles'] = re.sub(r'@@?', lambda m: '@' if m[0] == '@@' else '@@', graph['explain_smiles'])
    new_center, new_cip, new_motif = center_info(out)
    if (new_center, new_motif) != (center, motif) or new_cip == cip:
        raise ValueError('Reflection failed to reverse the same atom')
    return out


def neutral_graph(graph, mirror):
    
    out = copy.deepcopy(graph)
    for key in ('atom_x', 'chiral_x', 'motif_x', 'atom_edge_attr'):
        out[key] = (graph[key] + mirror[key]) * 0.5
    out['intervention'] = 'R_S_feature_midpoint_not_physical_molecule'
    return out


def build_anchor_variants(store, anchor_ids, model_module):
    settings = store.metadata['explain_graph_settings']
    if settings.get('determinant_channels', 'full') != 'full':
        raise ValueError('Only the full determinant schema is supported')
    edge_flag = bool(settings.get('chiral_edge_features', False))
    expected_edge_dim = settings['rbf_bins'] + len(model_module._bond_descriptor(None)) + 1 + 2 * edge_flag
    if store.edge_feature_dim != expected_edge_dim:
        raise ValueError('Edge feature layout does not match graph settings')
    ids, graphs, audit = [], [], []
    for drug in anchor_ids:
        original = store.graphs[store.drug_ids.index(drug)]
        pairs = [(g, reflected_graph(g, edge_flag)) for g in original]
        base_center = center_info(original[0])
        if any(center_info(g) != base_center for g in original):
            raise ValueError('Anchor conformers have inconsistent atom/center slots')
        for condition in ('native', 'mirror', 'neutral'):
            selected = [copy.deepcopy(g) if condition == 'native' else m if condition == 'mirror'
                        else neutral_graph(g, m) for g, m in pairs]
            ids.append(drug + ':' + condition)
            graphs.append(selected)
        changed = {}
        for field in ('atom_x', 'chiral_x', 'motif_x', 'atom_edge_attr'):
            changed[field] = sorted(set(i for g, m in pairs for i in
                torch.nonzero(torch.any(g[field] != m[field], dim=0)).flatten().tolist()))
        audit.append(dict(drug_id=drug, center_atom=base_center[0], native_cip=base_center[1],
            center_motif=base_center[2], conformers=len(original),
            changed_feature_columns=changed, distance_and_connectivity_unchanged=True,
            parity_even_determinants_preserved=True, reflection='same ensemble; exact feature-space image of a coordinate reflection'))
    return model_module.MolecularGraphStore(ids, graphs, store.metadata), audit


def encode_indices(net, indices, chunk_size=64):
    device = next(net.parameters()).device
    result = {}
    with torch.no_grad():
        for start in range(0, len(indices), chunk_size):
            chosen = indices[start:start + chunk_size]
            motifs, mask, stereo = net._encode_unique_drugs(torch.tensor(chosen, device=device))
            for j, index in enumerate(chosen):
                result[index] = (motifs[j, mask[j]].detach().clone(), stereo[j].detach().clone())
    return result


def checked_anchor_encodings(net, anchor_ids, model_module):
    
    original_store = net.graph_store
    device = next(net.parameters()).device
    variant_store, audit = build_anchor_variants(original_store, anchor_ids, model_module)
    cache_device = getattr(original_store, '_cache_device', None)
    if cache_device is None:
        cache_device = device if device.type == 'cuda' else torch.device('cpu')
    original_store.prepare_device_cache(cache_device)
    variant_store.prepare_device_cache(cache_device)
    for drug, record in zip(anchor_ids, audit):
        old_index = original_store.drug_ids.index(drug)
        new_index = variant_store.drug_ids.index(drug + ':native')
        before = original_store.batch(torch.tensor([old_index], device=device), device=device)
        after = variant_store.batch(torch.tensor([new_index], device=device), device=device)
        if before.keys() != after.keys():
            raise ValueError('Native encoder input fields differ for ' + drug)
        for field in before:
            a, b = before[field], after[field]
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
                raise ValueError('Native encoder INPUT differs: drug=%s field=%s shapes=%s/%s' %
                                 (drug, field, tuple(a.shape), tuple(b.shape)))
            if a.is_floating_point() and not torch.isfinite(a).all():
                raise ValueError('Nonfinite native encoder input: %s/%s' % (drug, field))
        record['native_input_identity'] = 'exact equality of every packed encoder tensor'
        record['native_input_fields_checked'] = sorted(before)
        record['encoding_batch_drugs'] = 1
        record['native_encoding_reused_for_original_context'] = True
    try:
        net.graph_store = variant_store
        values = encode_indices(net, list(range(len(variant_store))), chunk_size=1)
        result = {name: values[i] for i, name in enumerate(variant_store.drug_ids)}
        for name, encoding in result.items():
            if not all(torch.isfinite(value).all() for value in encoding):
                raise ValueError('Nonfinite anchor encoding: ' + name)
        return result, audit
    finally:
        net.graph_store = original_store


def encoding_table(encodings):
    names = list(encodings)
    max_slots = max(len(encodings[n][0]) for n in names)
    example = encodings[names[0]][0]
    table = example.new_zeros((len(names), max_slots, example.shape[-1]))
    mask = torch.zeros((len(names), max_slots), dtype=torch.bool, device=example.device)
    stereo = example.new_zeros((len(names), example.shape[-1]))
    for i, name in enumerate(names):
        value, st = encodings[name][:2]
        table[i, :len(value)] = value
        mask[i, :len(value)] = True
        stereo[i] = st
        if len(encodings[name]) == 3:
            drop = encodings[name][2]
            if not 0 <= drop < len(value) - 1:
                raise ValueError('Only an ordinary motif can be masked')
            table[i, drop] = 0
            mask[i, drop] = False
    return (table, mask, stereo), {name: i for i, name in enumerate(names)}


def forward_requests(net, encodings, requests, supported, bias, batch_size=256, attention=True):
    
    table, lookup = encoding_table(encodings)
    previous = net._drug_table
    net._drug_table = table
    device = table[0].device
    supported = torch.as_tensor(supported, dtype=torch.bool, device=device)
    bias = torch.as_tensor(bias, dtype=table[0].dtype, device=device)
    out = []
    try:
        with torch.no_grad():
            for start in range(0, len(requests), batch_size):
                batch = requests[start:start + batch_size]
                x = torch.tensor([[lookup[r['C_key']], lookup[r['anchor_key']]] for r in batch], device=device)
                if attention:
                    raw, details = net(x, return_attention=True)
                else:
                    raw = net(x)
                calibrated = (raw + bias).masked_fill(~supported[None, :], -1e9)
                prob = calibrated.softmax(-1)
                for j, request in enumerate(batch):
                    target = int(request['target_class'])
                    if not supported[target]:
                        raise ValueError('Target DDI class is unsupported by training')
                    row = dict(target_logit=float(calibrated[j, target]), target_probability=float(prob[j, target]),
                               predicted_class=int(prob[j].argmax()), probabilities=prob[j].cpu().numpy())
                    if attention:
                        ia, ib = details['mask_a'][j], details['mask_b'][j]
                        ab = details['attention_ab'][j][ia][:, ib]
                        ba = details['attention_ba'][j][ib][:, ia]
                        q = torch.sqrt((ab * ba.T).clamp_min(0))
                        share = (q.sum(0) / q.sum()).cpu().numpy().astype(float)
                        row['attention_share'] = share
                        row['ordinary_share'] = share[:-1] / share[:-1].sum()
                        row['stereo_share'] = float(share[-1])
                    out.append(row)
    finally:
        net._drug_table = previous
    return out


def js_divergence(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    midpoint = (p + q) / 2
    def kl(a):
        ok = a > 0
        return float(np.sum(a[ok] * np.log(a[ok] / midpoint[ok])))
    return (kl(p) + kl(q)) / 2
