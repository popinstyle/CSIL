
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
from attention_utils import load_model_module, structure_metadata
from epoch_attention import validate_variant_slots
from substructure_core import (REGISTRY, build_mappings, cohort, evaluate, normalized_metadata,
                               write_csv, write_json)
from interventions import (checked_anchor_encodings, center_info, encode_indices, forward_requests,
                           js_divergence)
from statistics_utils import bootstrap_mean, expected_transitions, spearman_rank, topk_inclusion

ANCHORS = ('DB08496', 'DB14055', 'DB09239', 'DB14068')
PRIMARY_FILES = ('motif_attention_changes.csv', 'center_sensitivity.csv', 'motif_center_coupling.csv')
PROTOCOL = dict(
    version=2,
    native_identity='Exact packed input tensor equality; one-drug batches for every anchor condition; native encoding computed once and reused.',
    question='How does reversing one stereocenter change motif attention and the fixed DDI class score?',
    target='Common dataset class, held fixed for R/S, all masks and all conditions; 0-based class in tables.',
    score='sqrt(attention_AB * attention_BA.T), marginalize C, normalize over anchor motifs plus stereo; ordinary_share renormalizes ordinary motifs only.',
    reflection='Exact parity transformation of all encoder inputs, with identical distances/connectivity and mirrored tetrahedral configuration.',
    two_references='Evaluate from EACH original anchor conformer ensemble. Average within common-C group; two references are not independent replicates.',
    neutral='Arithmetic midpoint of native/mirror float features, keeping center flag, pure-drug state and parity-even geometry. Not a racemate or physically valid molecule.',
    neutral_identity='The same midpoint for an exact mirror pair is identical by construction; this is a QA identity, not a positive biological finding.',
    motif_mask='Remove one ordinary encoded motif from coattention and pooling, retaining the stereo token and its direct classifier branch. Representation intervention, not chemical deletion.',
    coupling='(logit_R - logit_S) - (logit_R_without_m - logit_S_without_m); signed difference of differences, averaged over two reference ensembles.',
    center='A structural center label plus its R/S intervention sensitivity. No fabricated atom attention, no center Hit@1 among the sole center.',
    statistics='Bootstrap common-C groups within each anchor family, after averaging both reference ensembles. No pooling epochs as replicates; no causal enzyme conclusions.',
    motif_ground_truth='Fixed multi-atom substructure registry; no generic-any-target success metric. Complete coverage only; SAR candidate labels retained.',
    selection='Validation selects epoch; no test-hit, sensitivity or coupling based model selection.',
    interpretation='Exploratory model behavior; prediction changes are not evidence that the true DDI labels differ.')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_findings(path, statistics, epoch, smoke=False):
    lines = ['# 本轮 motif 与手性中心分析', '', 'Epoch %d。主模型应由验证集选择，不能根据这里的效应或命中率选轮次。' % epoch, '']
    if smoke:
        lines += ['**QA 小样本，仅验证代码，不能作为正式实验结论。**', '']
    for family, label in (('warfarin', 'R/S 华法林'), ('niguldipine', 'Niguldipine / Dexniguldipine')):
        center = next(r for r in statistics if r['family'] == family and r['region'] == 'center' and r['metric'] == 'controlled_logit_R_minus_S')
        absolute = next(r for r in statistics if r['family'] == family and r['region'] == 'center' and r['metric'] == 'mean_absolute_center_logit_effect')
        couplings = [r for r in statistics if r['family'] == family and r['metric'] == 'mean_absolute_coupling']
        largest = max(couplings, key=lambda r: r['mean'])
        ci = '未计算（仅一个 C）' if center['ci95_low'] is None else '[%.6g, %.6g]' % (center['ci95_low'], center['ci95_high'])
        lines += ['- **%s**：%d 个共同 C。控制构象后的平均 R−S 目标类别 logit 差为 %.6g，按 C 重采样的 95%% 区间为 %s；平均绝对中心敏感性为 %.6g。' %
                  (label, center['n'], center['mean'], ci, absolute['mean']),
                  '  遮蔽实验中，平均绝对 motif–中心交互最大的是 %s（%.6g）。这说明该模型表示的干预最能改变 R/S 分数差，不等于该 motif 是生物学因果位点。' % (largest['region'], largest['mean']), '']
    lines += ['正的 R−S 差表示 R 的同一目标类别分数更高，负值表示 S 更高。两者真实标签相同并不要求分数必须相等或必须不同。', '',
        '两套参考构象先在每个 C 内合并；不把它们或不同 epoch 当作独立样本。中点输入是表示层控制，不是消旋体。对称化后的镜像输入相同属于构造性质，不能当作模型学会手性的证据。', '',
        '注意力颜色只覆盖模型 motif；手性中心圆圈是结构标记。这里提供中心构型干预敏感性，不伪造原子级注意力或酶机制结论。']
    Path(path).write_text('\n'.join(lines) + '\n')


def evaluate_epoch(net, pair_rows, comparison_rows, drug_lookup, output_dir, epoch,
                   batch_size=256, chunk_size=128, supported_classes=None,
                   inference_bias=None, metadata_cache=None, save_matrices=True,
                   model_fingerprint=None, training_audit=None, **unused):
    output_dir = Path(output_dir)
    destination = output_dir / 'epochs' / ('epoch_%04d' % epoch)
    if destination.exists():
        marker = json.loads((destination / 'complete.json').read_text())
        if marker['model_fingerprint'] != model_fingerprint:
            raise ValueError('Existing epoch belongs to different weights')
        for name, expected in marker['artifacts_sha256'].items():
            if digest(destination / name) != expected:
                raise ValueError('Existing epoch artifact changed: ' + name)
        return json.loads((destination / 'summary.json').read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / ('.epoch_%04d.pending' % epoch)
    if staging.exists():
        shutil.rmtree(staging)  
    staging.mkdir()
    (staging / 'figures').mkdir()
    registry = json.loads(REGISTRY.read_text())
    records = cohort(comparison_rows, exact=False)
    if len(records) != len(pair_rows):
        raise ValueError('Test pair count and matched comparisons disagree')
    for c in comparison_rows:
        if c['Map_1'] != c['Map_2']:
            raise ValueError('This paired target protocol requires a common dataset class')
    original_store = net.graph_store
    original_table = net._drug_table
    was_training = net.training
    net.eval()
    metadata, encoded, audit = {}, {}, []
    try:
        needed = sorted({r['drugA'] for r in pair_rows} - set(ANCHORS))
        native = encode_indices(net, [drug_lookup[d] for d in needed], chunk_size)
        encoded.update({'C:' + d: native[drug_lookup[d]] for d in needed})
        for drug in ANCHORS:
            meta = structure_metadata(original_store.graphs[drug_lookup[drug]])
            meta['slot_validation'] = validate_variant_slots(meta)
            if len(meta['variants']) != 1 or not meta['slot_validation']['valid']:
                raise ValueError('Anchor requires unambiguous single-isomer motif mapping')
            metadata[drug] = meta
        variant_encoded, audit = checked_anchor_encodings(net, ANCHORS, load_model_module())
        encoded.update(variant_encoded)
        for drug in ANCHORS:
            encoded['C:' + drug] = encoded[drug + ':native']
        centers = {a['drug_id']: a for a in audit}
        requests, request_keys = [], []
        for c in comparison_rows:
            for side in ('1', '2'):
                anchor = c['isomer_' + side + '_id']
                for condition in ('native', 'mirror', 'neutral'):
                    requests.append(dict(C_key='C:' + c['fixed_drug_id'], anchor_key=anchor + ':' + condition,
                                         target_class=int(c['Map_' + side]) - 1))
                    request_keys.append((c['unit_id'], anchor, condition))
        values = forward_requests(net, encoded, requests, supported_classes, inference_bias, batch_size)
        predictions = dict(zip(request_keys, values))
        prediction_rows = []
        probabilities = []
        for i, (key, value) in enumerate(zip(request_keys, values)):
            unit, source, condition = key
            ci = centers[source]
            cip = ci['native_cip'] if condition == 'native' else ('S' if ci['native_cip'] == 'R' else 'R') if condition == 'mirror' else 'feature_midpoint'
            prediction_rows.append(dict(epoch=epoch, unit_id=unit, reference_anchor=source,
                condition=condition, evaluated_configuration=cip, target_class=requests[i]['target_class'],
                probabilities_npz_row=i, **{k: value[k] for k in ('target_logit', 'target_probability', 'predicted_class', 'stereo_share')},
                ordinary_attention=value['ordinary_share'].tolist(), all_feature_attention=value['attention_share'].tolist()))
            probabilities.append(value['probabilities'])
        write_csv(staging / 'condition_predictions.csv', prediction_rows)
        np.savez_compressed(staging / 'condition_probabilities.npz', probabilities=np.asarray(probabilities))

        for anchor in ANCHORS:
            for condition in ('native', 'mirror'):
                key = anchor + ':' + condition
                for motif in range(metadata[anchor]['num_motifs']):
                    encoded[key + ':drop:%d' % motif] = (*encoded[key], motif)
        mask_requests, mask_keys = [], []
        for c in comparison_rows:
            for side in ('1', '2'):
                anchor = c['isomer_' + side + '_id']
                for condition in ('native', 'mirror'):
                    for motif in range(metadata[anchor]['num_motifs']):
                        mask_requests.append(dict(C_key='C:' + c['fixed_drug_id'], anchor_key=anchor + ':' + condition + ':drop:%d' % motif,
                                                  target_class=int(c['Map_' + side]) - 1))
                        mask_keys.append((c['unit_id'], anchor, condition, motif))
        mask_values = forward_requests(net, encoded, mask_requests, supported_classes, inference_bias, batch_size, attention=False)
        masked = dict(zip(mask_keys, mask_values))
        mask_rows = []
        for key, value in zip(mask_keys, mask_values):
            unit, source, condition, motif = key
            base = predictions[(unit, source, condition)]
            mask_rows.append(dict(epoch=epoch, unit_id=unit, reference_anchor=source, condition=condition, motif=motif,
                baseline_logit=base['target_logit'], masked_logit=value['target_logit'],
                signed_logit_drop=base['target_logit'] - value['target_logit'],
                absolute_logit_change=abs(base['target_logit'] - value['target_logit']),
                target_probability_change=base['target_probability'] - value['target_probability']))
        write_csv(staging / 'motif_mask_effects.csv', mask_rows)

        mappings, mapping_audit = build_mappings(normalized_metadata({'drugs': metadata}, 'your_method'), registry)
        attention_rows, center_rows, coupling_rows, transitions, figures = [], [], [], [], []
        native_scores = {}
        statistics = defaultdict(list)
        for c in comparison_rows:
            unit, fixed = c['unit_id'], c['fixed_drug_id']
            anchors = [c['isomer_1_id'], c['isomer_2_id']]
            r_id = next(d for d in anchors if centers[d]['native_cip'] == 'R')
            s_id = next(d for d in anchors if centers[d]['native_cip'] == 'S')
            family = 'warfarin' if r_id == 'DB08496' else 'niguldipine'
            nr, ns = predictions[(unit, r_id, 'native')], predictions[(unit, s_id, 'native')]
            refs = []
            for source in (r_id, s_id):
                r_cond, s_cond = ('native', 'mirror') if source == r_id else ('mirror', 'native')
                refs.append((source, r_cond, s_cond, predictions[(unit, source, r_cond)], predictions[(unit, source, s_cond)]))
            n = metadata[r_id]['num_motifs']
            v_r, v_s = metadata[r_id]['variants'][0], metadata[s_id]['variants'][0]
            if [m['atom_indices'] for m in v_r['motifs']] != [m['atom_indices'] for m in v_s['motifs']]:
                raise ValueError('R/S motif slots are not atom-aligned')
            cm = centers[r_id]['center_motif']
            if centers[s_id]['center_motif'] != cm:
                raise ValueError('R/S centers do not map to the same motif')
            common = dict(epoch=epoch, unit_id=unit, family=family, fixed_drug_id=fixed,
                R_id=r_id, S_id=s_id, target_class=int(c['Map_1']) - 1,
                center_atom=centers[r_id]['center_atom'], center_motif=cm)
            for side in ('1', '2'):
                source = c['isomer_' + side + '_id']
                native_scores[(unit, side)] = predictions[(unit, source, 'native')]['ordinary_share']
            logit_delta = np.asarray([r['target_logit'] - s['target_logit'] for _, _, _, r, s in refs])
            p_delta = np.asarray([r['target_probability'] - s['target_probability'] for _, _, _, r, s in refs])
            js = [js_divergence(r['probabilities'], s['probabilities']) for _, _, _, r, s in refs]
            c_row = dict(common, native_uncontrolled_logit_R_minus_S=nr['target_logit'] - ns['target_logit'],
                controlled_logit_R_minus_S=float(logit_delta.mean()), mean_absolute_center_logit_effect=float(np.abs(logit_delta).mean()),
                reference_R_logit_delta=float(logit_delta[0]), reference_S_logit_delta=float(logit_delta[1]),
                controlled_probability_R_minus_S=float(p_delta.mean()), mean_prediction_JS=float(np.mean(js)),
                reference_sign_concordant=bool(np.sign(logit_delta[0]) == np.sign(logit_delta[1])) if np.all(np.abs(logit_delta) > 1e-6) else None,
                reference_prediction_flip_fraction=float(np.mean([r['predicted_class'] != s['predicted_class'] for _, _, _, r, s in refs])),
                neutral_logit_mean=float(np.mean([predictions[(unit, a, 'neutral')]['target_logit'] for a in (r_id, s_id)])),
                R_to_neutral_logit=float(np.mean([r['target_logit'] - predictions[(unit, a, 'neutral')]['target_logit'] for a, _, _, r, s in refs])),
                S_to_neutral_logit=float(np.mean([s['target_logit'] - predictions[(unit, a, 'neutral')]['target_logit'] for a, _, _, r, s in refs])),
                controlled_stereo_share_R_minus_S=float(np.mean([r['stereo_share'] - s['stereo_share'] for _, _, _, r, s in refs])))
            center_rows.append(c_row)
            for key in ('controlled_logit_R_minus_S', 'mean_absolute_center_logit_effect', 'controlled_probability_R_minus_S', 'mean_prediction_JS', 'controlled_stereo_share_R_minus_S'):
                statistics[(family, 'center', key)].append(c_row[key])
            mean_r = np.mean([r['ordinary_share'] for _, _, _, r, s in refs], axis=0)
            mean_s = np.mean([s['ordinary_share'] for _, _, _, r, s in refs], axis=0)
            interaction_values = []
            for motif in range(n):
                relevant = [ann for (drug, ann), mm in mappings.items() if drug == r_id and motif in mm[0]['single_full_motifs']]
                a_row = dict(common, motif=motif, is_center_motif=motif == cm, annotation_ids=relevant,
                    motif_atom_indices=v_r['motifs'][motif]['atom_indices'],
                    native_attention_R=float(nr['ordinary_share'][motif]), native_attention_S=float(ns['ordinary_share'][motif]),
                    controlled_attention_R=float(mean_r[motif]), controlled_attention_S=float(mean_s[motif]),
                    controlled_attention_R_minus_S=float(mean_r[motif] - mean_s[motif]),
                    reference_R_attention_delta=float(refs[0][3]['ordinary_share'][motif] - refs[0][4]['ordinary_share'][motif]),
                    reference_S_attention_delta=float(refs[1][3]['ordinary_share'][motif] - refs[1][4]['ordinary_share'][motif]))
                for k in (1, 2):
                    a_row['R_top%d_inclusion' % k] = float(np.mean([topk_inclusion(r['ordinary_share'], k)[motif] for _, _, _, r, s in refs]))
                    a_row['S_top%d_inclusion' % k] = float(np.mean([topk_inclusion(s['ordinary_share'], k)[motif] for _, _, _, r, s in refs]))
                    probs = [expected_transitions(r['ordinary_share'], s['ordinary_share'], k) for _, _, _, r, s in refs]
                    transitions.append(dict(common, motif=motif, top_k=k,
                        **{state: float(np.mean([p[state][motif] for p in probs])) for state in ('both', 'R_only', 'S_only', 'neither')},
                        random_inclusion=k / n))
                attention_rows.append(a_row)
                effects_r, effects_s, masked_delta = [], [], []
                for source, rc, sc, r, s in refs:
                    mr, ms = masked[(unit, source, rc, motif)], masked[(unit, source, sc, motif)]
                    effects_r.append(r['target_logit'] - mr['target_logit'])
                    effects_s.append(s['target_logit'] - ms['target_logit'])
                    masked_delta.append(mr['target_logit'] - ms['target_logit'])
                interaction = logit_delta - np.asarray(masked_delta)
                q_row = dict(common, motif=motif, is_center_motif=motif == cm, annotation_ids=relevant,
                    controlled_logit_R_minus_S=float(logit_delta.mean()), masked_logit_R_minus_S=float(np.mean(masked_delta)),
                    signed_center_motif_coupling=float(interaction.mean()), mean_absolute_coupling=float(np.abs(interaction).mean()),
                    reference_R_coupling=float(interaction[0]), reference_S_coupling=float(interaction[1]),
                    signed_motif_effect_R=float(np.mean(effects_r)), signed_motif_effect_S=float(np.mean(effects_s)),
                    mean_absolute_motif_effect=float(np.mean(np.abs(effects_r + effects_s))))
                coupling_rows.append(q_row)
                interaction_values.append(q_row['signed_center_motif_coupling'])
                for key, row in (('controlled_attention_R_minus_S', a_row), ('signed_center_motif_coupling', q_row), ('mean_absolute_coupling', q_row), ('mean_absolute_motif_effect', q_row)):
                    statistics[(family, 'M%d' % motif, key)].append(row[key])
            current = coupling_rows[-n:]
            mean_attention = (mean_r + mean_s) / 2
            effect = np.asarray([r['mean_absolute_motif_effect'] for r in current])
            c_row['attention_vs_mask_effect_spearman'] = spearman_rank(mean_attention, effect)
            c_row['top_attention_absolute_mask_effect'] = float(np.dot(topk_inclusion(mean_attention, 1), effect))
            c_row['uniform_motif_absolute_mask_effect'] = float(effect.mean())
            c_row['top_attention_excess_over_uniform_mask_effect'] = c_row['top_attention_absolute_mask_effect'] - float(effect.mean())
            sizes = np.asarray([m['size'] for m in v_r['motifs']])
            matched = np.asarray([effect[sizes == size].mean() for size in sizes])
            alternatives = np.asarray([int((sizes == size).sum()) > 1 for size in sizes])
            w = topk_inclusion(mean_attention, 1)
            c_row['top_attention_size_matched_excess'] = float(np.dot(w, effect - matched)) if bool(np.all(alternatives[w > 0])) else None
            c_row['size_matched_control_available'] = bool(np.all(alternatives[w > 0]))
            statistics[(family, 'center', 'top_attention_excess_over_uniform_mask_effect')].append(c_row['top_attention_excess_over_uniform_mask_effect'])
            figures.append(dict(common, fixed_drug_name=c.get('fixed_drug_name', fixed),
                smoke_test_only=bool(unused.get('smoke_test_only', False)),
                R_name=registry['anchors'][r_id]['name'], S_name=registry['anchors'][s_id]['name'],
                R_variant=v_r, S_variant=v_s, attention_R=mean_r.tolist(), attention_S=mean_s.tolist(),
                coupling=interaction_values, center_result=c_row,
                figure_note='Controlled averages across two reference ensembles; uniform motif colors are not atom attribution.'))

        for name, rows in zip(PRIMARY_FILES, (attention_rows, center_rows, coupling_rows)):
            write_csv(staging / name, rows)
        write_csv(staging / 'paired_topk_transitions.csv', transitions)
        stats = [dict(epoch=epoch, family=key[0], region=key[1], metric=key[2],
                      **bootstrap_mean(vals, repr((epoch, key)))) for key, vals in sorted(statistics.items())]
        write_csv(staging / 'cohort_statistics.csv', stats)
        write_findings(staging / 'FINDINGS_zh.md', stats, epoch, smoke=bool(unused.get('smoke_test_only', False)))
        tables = evaluate(normalized_metadata({'drugs': metadata}, 'your_method'), comparison_rows,
                          native_scores, 'fresh_native_attention_secondary', epoch, exact=False)
        for name, rows in tables.items():
            write_csv(staging / name, rows)
        write_json(staging / 'structure_metadata.json', {'drugs': metadata})
        write_json(staging / 'intervention_audit.json', audit)
        write_json(staging / 'protocol.json', PROTOCOL)
        write_json(staging / 'substructure_registry_used.json', registry)
        write_json(staging / 'training_audit.json', training_audit or {'mode': 'checkpoint_reanalysis_no_training'})
        from figures import render_all
        render_all(figures, stats, staging / 'figures', epoch)
        summary = dict(epoch=epoch, test_ddi_rows=len(pair_rows), common_C_groups=len(comparison_rows),
            controlled_prediction_forwards=len(requests), motif_mask_forwards=len(mask_requests),
            model_fingerprint=model_fingerprint, primary_result_tables=list(PRIMARY_FILES),
            all_scores_recomputed_from_live_model=True, old_result_files_read=False,
            paired_figures=len(figures), interpretation=PROTOCOL['interpretation'])
        write_json(staging / 'summary.json', summary)
        files = sorted(p for p in staging.rglob('*') if p.is_file())
        write_json(staging / 'complete.json', dict(epoch=epoch, model_fingerprint=model_fingerprint,
                   artifacts_sha256={str(p.relative_to(staging)): digest(p) for p in files}))
        staging.rename(destination)
        print('epoch=%d intervention results: %d common-C groups, %d fresh forwards, %d pair figures' %
              (epoch, len(figures), len(requests) + len(mask_requests), len(figures)), flush=True)
        return summary
    finally:
        net.graph_store = original_store
        net._drug_table = original_table
        net.train(was_training)
