
import csv


import hashlib


import importlib.util


import json


import os


from pathlib import Path


from xml.sax.saxutils import escape


import numpy as np


import torch


from rdkit import Chem


from rdkit.Chem.Draw import rdMolDraw2D


ROOT = Path(__file__).resolve().parent


EVIDENCE_FIELDS = ["drugA", "drugB", "Map", "side", "annotation_id", "smarts",
                   "evidence_level", "source", "note"]


MODEL_KEYS = {"event_num": "event_num", "hidden_dim": "embedding_num",
              "atom_layers": "atom_layers", "motif_layers": "motif_layers",
              "heads": "attention_heads", "coattention_dim": "coattention_dim",
              "dropout": "dropout"}


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_model_module():
    spec = importlib.util.spec_from_file_location("explain_stereo", ROOT / "modeltask1 2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def structure_metadata(graphs):
    
    variants, seen = [], set()
    for graph in graphs:
        smiles = graph.get("explain_smiles")
        if smiles is None:
            raise ValueError("Cache lacks explain_smiles; use the new explanation graph cache")
        mol = Chem.MolFromSmiles(smiles)
        membership = graph["atom_to_motif"].cpu().tolist()
        if mol is None or mol.GetNumAtoms() != len(membership):
            raise ValueError("SMILES/graph atom mapping mismatch")
        key = (smiles, tuple(membership))
        if key in seen:
            continue
        seen.add(key)
        motifs = []
        for index in range(graph["num_motifs"]):
            atoms = [a for a, m in enumerate(membership) if m == index]
            motifs.append({"motif": index, "atom_indices": atoms, "size": len(atoms),
                           "fragment_smiles": Chem.MolFragmentToSmiles(mol, atoms, isomericSmiles=True),
                           "topology_smiles": Chem.MolFragmentToSmiles(mol, atoms, isomericSmiles=False)})
        variants.append({"smiles": smiles, "stereo_isomer_index": graph["stereo_isomer_index"],
                         "motifs": motifs})
    signatures = [tuple(m["topology_smiles"] for m in v["motifs"]) for v in variants]
    return {"variants": variants, "mapping_unambiguous": all(s == signatures[0] for s in signatures),
            "num_motifs": max(len(v["motifs"]) for v in variants),
            "atom_index_convention": "0-based within each exported variant SMILES"}


def compact_attention(details, batch_index=0):
    ia = torch.nonzero(details["mask_a"][batch_index], as_tuple=False).flatten()
    ib = torch.nonzero(details["mask_b"][batch_index], as_tuple=False).flatten()
    ab = details["attention_ab"][batch_index][ia][:, ib].detach().cpu().numpy()
    ba = details["attention_ba"][batch_index][ib][:, ia].detach().cpu().numpy()
    interaction = details["interaction"][batch_index][ia][:, ib].detach().cpu().numpy()
    score = np.sqrt(np.maximum(ab[:-1, :-1] * ba[:-1, :-1].T, 0))
    return ab, ba, interaction, score


def rank_pairs(ab, ba, score):
    order = sorted(np.ndindex(score.shape), key=lambda ij: (-float(score[ij]), ij))
    return [{"rank": rank + 1, "motif_A": int(i), "motif_B": int(j),
             "attention_A_to_B": float(ab[i, j]), "attention_B_to_A": float(ba[j, i]),
             "bidirectional_score": float(score[i, j])}
            for rank, (i, j) in enumerate(order)]


def draw_molecule(variant, atoms, path, legend):
    mol = Chem.MolFromSmiles(variant["smiles"])
    selected = set(atoms)
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if b.GetBeginAtomIdx() in selected and b.GetEndAtomIdx() in selected]
    for suffix, drawer_type in (("svg", rdMolDraw2D.MolDraw2DSVG), ("png", rdMolDraw2D.MolDraw2DCairo)):
        drawer = drawer_type(640, 400)
        drawer.drawOptions().addAtomIndices = True
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, legend=legend,
                                         highlightAtoms=list(atoms), highlightBonds=bonds)
        drawer.FinishDrawing()
        target = Path(str(path) + "." + suffix)
        content = drawer.GetDrawingText()
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")


def draw_heatmap(matrix, rows, cols, path, title):
    cell, left, top = 62, 115, 110
    height, width = top + cell * len(rows) + 70, max(650, left + cell * len(cols) + 35)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' %
             (width, height, width, height), '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" font-size="13">',
             '<text x="14" y="26" font-size="16">%s</text>' % escape(title),
             '<text x="14" y="49">Fixed color scale: 0 (white) to 1 (blue)</text>']
    for j, col in enumerate(cols):
        parts.append('<text x="%d" y="%d" text-anchor="middle">%s</text>' %
                     (left + j * cell + cell // 2, top - 15, escape(col)))
    for i, row in enumerate(rows):
        parts.append('<text x="%d" y="%d" text-anchor="end">%s</text>' %
                     (left - 10, top + i * cell + 35, escape(row)))
        for j in range(len(cols)):
            value = float(matrix[i, j])
            rgb = tuple(int(255 + (c - 255) * min(max(value, 0), 1)) for c in (25, 85, 160))
            parts.append('<rect x="%d" y="%d" width="62" height="62" fill="rgb%s" stroke="#ddd"/>' %
                         (left + j * cell, top + i * cell, str(rgb)))
            parts.append('<text x="%d" y="%d" text-anchor="middle" fill="%s">%.3f</text>' %
                         (left + j * cell + 31, top + i * cell + 35,
                          "white" if value > .6 else "#17212c", value))
    parts.append('</g></svg>')
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def side_evidence(metadata, rows):
    
    n = metadata["num_motifs"]
    combined = np.zeros(n)
    audits, eligible = [], 0
    for row in rows:
        audit = dict(row)
        if row["evidence_level"] not in ("structure", "model_reference"):
            audit["status"] = "context_only_not_scored"
            audits.append(audit)
            continue
        if not metadata["mapping_unambiguous"]:
            audit["status"] = "ambiguous_variant_motif_mapping_not_scored"
            audits.append(audit)
            continue
        pattern = Chem.MolFromSmarts(row["smarts"])
        context_pattern = Chem.MolFromSmarts(row["context_smarts"]) if row.get("context_smarts") else None
        variant_coverage, matches_audit, raw_audit, context_audit = [], [], [], []
        for variant in metadata["variants"]:
            mol = Chem.MolFromSmiles(variant["smiles"])
            matches = mol.GetSubstructMatches(pattern, useChirality=True)
            if context_pattern is not None:
                raw_audit.append([list(m) for m in matches])
                contexts = mol.GetSubstructMatches(context_pattern, useChirality=True)
                context_audit.append([list(m) for m in contexts])
                matches = tuple(m for m in matches if any(set(m) <= set(c) for c in contexts))
            matches_audit.append([list(m) for m in matches])
            coverage = [max((len(set(m["atom_indices"]) & set(match)) / len(match)
                             for match in matches), default=0.) for m in variant["motifs"]]
            variant_coverage.append(coverage)
        audit["matches_by_variant"] = matches_audit
        if context_pattern is not None:
            audit["unfiltered_core_matches_by_variant"] = raw_audit
            audit["category_context_matches_by_variant"] = context_audit
        if not all(matches_audit):
            audit["status"] = "no_match_in_one_or_more_variants_not_scored"
        else:
            eligible += 1
            coverage = np.min(np.asarray(variant_coverage), axis=0)
            combined = np.maximum(combined, coverage)
            audit["coverage_by_motif"] = coverage.tolist()
            audit["status"] = ("eligible_model_reference_not_independent_evidence"
                               if row["evidence_level"] == "model_reference" else
                               "eligible_source_supplied_not_automatically_verified")
        audits.append(audit)
    return combined, eligible, audits


def evidence_analysis(meta_a, meta_b, annotations, ranked, ks, trials, seed, prepared_sides=None):
    if prepared_sides is None:
        ca, na, audit_a = side_evidence(meta_a, [r for r in annotations if r["side"] == "A"])
        cb, nb, audit_b = side_evidence(meta_b, [r for r in annotations if r["side"] == "B"])
    else:
        ca, na, audit_a, cb, nb, audit_b = prepared_sides
    result = {"status": "both_sides_annotated" if na and nb else "single_side_annotated" if na or nb else "pending_structure_evidence",
              "eligible_annotations_A": na, "eligible_annotations_B": nb,
              "source_verification": "Registry annotations; citations are retained; runtime does not independently verify literature.",
              "coverage_rule": "Full SMARTS occurrence inside one motif; best match per variant, minimum across variants.",
              "annotations": audit_a + audit_b, "top_k": []}
    for pair in ranked:
        pair["key_group_coverage_A"] = float(ca[pair["motif_A"]]) if na else ""
        pair["key_group_coverage_B"] = float(cb[pair["motif_B"]]) if nb else ""
    if not meta_a["mapping_unambiguous"] or not meta_b["mapping_unambiguous"]:
        result["status"] = "ambiguous_variant_mapping_not_scored"
        return result
    if not na and not nb:
        return result
    hit_a, hit_b = ca >= 1 - 1e-8, cb >= 1 - 1e-8
    hit_matrix = hit_a[:, None] & hit_b[None, :] if na and nb else (
        np.broadcast_to(hit_a[:, None], (len(ca), len(cb))) if na else
        np.broadcast_to(hit_b[None, :], (len(ca), len(cb))))
    result["metric_scope"] = "both sides in the SAME motif pair" if na and nb else "A only" if na else "B only"
    sizes_a = [m["size"] for m in meta_a["variants"][0]["motifs"]]
    sizes_b = [m["size"] for m in meta_b["variants"][0]["motifs"]]
    pools = {}
    for i in range(len(sizes_a)):
        for j in range(len(sizes_b)):
            pools.setdefault((sizes_a[i], sizes_b[j]), []).append((i, j))
    rng = np.random.default_rng(seed)
    for k in sorted(set(ks)):
        selected = [(r["motif_A"], r["motif_B"]) for r in ranked[:k]]
        observed = bool(any(hit_matrix[ij] for ij in selected))
        groups = {}
        for i, j in selected:
            key = (sizes_a[i], sizes_b[j])
            groups[key] = groups.get(key, 0) + 1
        null = []
        for _ in range(trials):
            sampled = []
            for key, count in groups.items():
                pool = pools[key]
                sampled.extend(pool[t] for t in rng.choice(len(pool), count, replace=False))
            null.append(float(any(hit_matrix[ij] for ij in sampled)))
        result["top_k"].append({"requested_k": k, "effective_k": len(selected),
                                "hit": observed, "size_matched_random_hit_rate": float(np.mean(null)),
                                "random_trials": trials,
                                "random_pool_sizes": [dict(size_A=key[0], size_B=key[1], candidates=len(pools[key]), selected=count)
                                                      for key, count in groups.items()],
                                "has_random_alternatives": any(len(pools[key]) > count for key, count in groups.items())})
    return result
