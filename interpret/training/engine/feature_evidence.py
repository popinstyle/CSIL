
import json
import numpy as np

from attention_utils import side_evidence

RANKING_DOMAIN = "all valid motif/stereo feature pairs; no prefilter by evidence"
SCOPE = "A only"
MODEL_REFERENCE_SCOPE = "MeTDDI Top-1 reference (A only)"
ALIGNED_STRUCTURE_SCOPE = "A only (MeTDDI-aligned functional groups)"


def feature_scores(ab, ba):
    if ab.shape != ba.T.shape:
        raise ValueError("Directional attention shapes disagree")
    return np.sqrt(np.maximum(ab * ba.T, 0))


def rank_feature_pairs(ab, ba):
    score = feature_scores(ab, ba)
    na, nb = score.shape[0]-1, score.shape[1]-1
    result = []
    for rank, (i, j) in enumerate(sorted(np.ndindex(score.shape), key=lambda ij: (-float(score[ij]), ij)), 1):
        ta, tb = "motif" if i < na else "stereo", "motif" if j < nb else "stereo"
        result.append(dict(rank=rank, feature_index_A=i, feature_index_B=j,
            feature_type_A=ta, feature_type_B=tb, pair_type=ta+"-"+tb,
            feature_A="A_motif_%d"%i if ta=="motif" else "A_stereo",
            feature_B="B_motif_%d"%j if tb=="motif" else "B_stereo",
            motif_A=i if ta=="motif" else None, motif_B=j if tb=="motif" else None,
            attention_A_to_B=float(ab[i,j]), attention_B_to_A=float(ba[j,i]),
            bidirectional_score=float(score[i,j])))
    return result


def describe_feature_pair(row, meta_a, meta_b):
    out = dict(row)
    for side, meta in (("A",meta_a),("B",meta_b)):
        motif = row["motif_"+side]
        real = motif is not None and motif < len(meta["variants"][0]["motifs"])
        m = meta["variants"][0]["motifs"][motif] if real else None
        out["representative_fragment_"+side] = m["fragment_smiles"] if m else ""
        out["representative_atom_indices_"+side] = json.dumps(m["atom_indices"] if m else [])
        out["mapping_unambiguous_"+side] = meta["mapping_unambiguous"]
    return out


def feature_size(meta, index):
    if index == meta["num_motifs"]:
        return ("stereo", None)
    return ("motif", tuple(v["motifs"][index]["size"] if index < len(v["motifs"]) else 0 for v in meta["variants"]))


def anchor_feature_evidence(meta_a, meta_b, annotations, ranked, ks, trials, seed, prepared_anchor=None):
    if prepared_anchor is None:
        prepared_anchor = side_evidence(meta_a, [r for r in annotations if r["side"]=="A"])
    coverage, eligible, audit_a = prepared_anchor
    audit_b = [dict(r, status="non_anchor_context_not_scored") for r in annotations if r["side"]!="A"]
    report = dict(status="single_side_annotated" if eligible else "pending_structure_evidence",
                  anchor_side="A", ranking_domain=RANKING_DOMAIN, eligible_annotations_A=eligible,
                  annotations=audit_a+audit_b, top_k=[], top_feature_pairs=[],
                  coverage_rule="Full SMARTS occurrence inside one anchor-A motif; best occurrence per variant, minimum across variants.",
                  stereo_rule="A-stereo remains ranked but cannot certify an atomic key group; it is a non-hit for eligible records.",
                  random_rule="Within the same drug pair, match feature type on both sides and motif size on each side; stereo has no atom count.")
    if not meta_a["mapping_unambiguous"]:
        report["status"]="ambiguous_anchor_mapping_not_scored"
        eligible=0
    if eligible:
        levels = {r["evidence_level"] for r in audit_a if "coverage_by_motif" in r}
        if len(levels) != 1:
            raise ValueError("Do not pool independent structure evidence and model references for one record")
        model_reference = levels == {"model_reference"}
        aligned_flags = {bool(r.get("alignment_token")) for r in audit_a if "coverage_by_motif" in r}
        if len(aligned_flags) != 1:
            raise ValueError("Do not pool original and aligned functional-group definitions for one record")
        aligned = aligned_flags == {True}
        report["metric_scope"] = MODEL_REFERENCE_SCOPE if model_reference else ALIGNED_STRUCTURE_SCOPE if aligned else SCOPE
        report["evidence_basis"] = ("prior_model_attention_reference" if model_reference else
                                    "workbook_category_with_metddi_aligned_core" if aligned else "supplied_structure_annotation")
        if aligned:
            report["coverage_rule"] = "Match the MeTDDI core only inside the original workbook category context; require all CORE atoms inside one BRICS motif."
        if model_reference:
            report["status"] = "model_reference_annotated"
    for row in ranked[:max(ks,default=0)]:
        item = dict(row)
        motif = item["motif_A"]
        item["anchor_group_coverage"] = float(coverage[motif]) if eligible and motif is not None else (0. if eligible else None)
        item["anchor_hit"] = bool(motif is not None and coverage[motif]>=1-1e-8) if eligible else None
        item["hit_reason"] = ("anchor_evidence_unavailable" if not eligible else
                              "anchor_stereo_no_atomic_group" if motif is None else
                              "anchor_group_fully_contained" if item["anchor_hit"] else "anchor_group_not_fully_contained")
        matches = [a for a in audit_a if item["anchor_hit"] and len(a.get("coverage_by_motif",[]))>motif
                   and a["coverage_by_motif"][motif]>=1-1e-8]
        item["matched_annotation_ids"] = [a.get("annotation_id", "") for a in matches]
        item["matched_smarts"] = list(dict.fromkeys(a["smarts"] for a in matches))
        report["top_feature_pairs"].append(item)
    if not eligible:
        return report
    hit_a = np.append(coverage>=1-1e-8, False)
    sizes_a = [feature_size(meta_a,i) for i in range(meta_a["num_motifs"]+1)]
    sizes_b = [feature_size(meta_b,j) for j in range(meta_b["num_motifs"]+1)]
    pools = {}
    for i, sa in enumerate(sizes_a):
        for j, sb in enumerate(sizes_b):
            pools.setdefault((sa,sb),[]).append((i,j))
    rng = np.random.default_rng(seed)
    for k in sorted(set(ks)):
        selected = [(r["feature_index_A"],r["feature_index_B"]) for r in ranked[:k]]
        observed = bool(any(hit_a[i] for i,_ in selected))
        groups = {}
        for i,j in selected:
            key = (sizes_a[i],sizes_b[j])
            groups[key] = groups.get(key,0)+1
        null = []
        for _ in range(trials):
            sampled = []
            for key,count in groups.items():
                pool = pools[key]
                sampled.extend(pool[t] for t in rng.choice(len(pool),count,replace=False))
            null.append(float(any(hit_a[i] for i,_ in sampled)))
        report["top_k"].append(dict(requested_k=k,effective_k=len(selected),hit=observed,
            hit_ranks=[r["rank"] for r in report["top_feature_pairs"][:k] if r["anchor_hit"]],
            size_matched_random_hit_rate=float(np.mean(null)),random_trials=trials,
            random_pool_sizes=[dict(type_A=key[0][0],sizes_A_by_variant=key[0][1],
                                   type_B=key[1][0],sizes_B_by_variant=key[1][1],
                                   candidates=len(pools[key]),selected=count) for key,count in groups.items()],
            has_random_alternatives=any(len(pools[key])>count for key,count in groups.items())))
    return report
