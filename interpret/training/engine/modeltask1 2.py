

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, BRICS
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers,
    StereoEnumerationOptions,
)
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import softmax as segment_softmax
from torch_geometric.utils import to_dense_batch


CACHE_VERSION = "csil-v4-chidek-determinant-role-attention-explain-v1"

STEREO_STATES = ["pure", "racemate", "partial", "unspecified"]
STEREO_STATE_TO_ID = {
    state: index for index, state in enumerate(STEREO_STATES)
}

DETERMINANT_CHANNEL_NAMES = [
    "normalized_determinant",
    "abs_normalized_determinant",
    "tanh_log1p_abs_raw_determinant",
    "gram_00",
    "gram_01",
    "gram_02",
    "gram_11",
    "gram_12",
    "gram_22",
    "rank_ratio",
    "cip_sign_times_determinant_sign",
]
DETERMINANT_GRAM_INDICES = [3, 4, 5, 6, 7, 8]
DETERMINANT_CHIRAL_INDICES = [0, 10]
DETERMINANT_CHANNEL_MODES = {
    "full": list(range(len(DETERMINANT_CHANNEL_NAMES))),
    "pruned": [0, 1, 2, 3, 4, 5, 7, 9, 10],
    "no_gram": [0, 1, 2, 9, 10],
    "chiral_only": DETERMINANT_CHIRAL_INDICES,
    "sign_only": [0],
    "none": [],
}
DEFAULT_DETERMINANT_CHANNELS = "full"


def _determinant_channel_indices(mode: str) -> List[int]:
    

    try:
        return list(DETERMINANT_CHANNEL_MODES[mode])
    except KeyError:
        raise ValueError(
            "determinant_channels must be one of {}, got {!r}".format(
                sorted(DETERMINANT_CHANNEL_MODES), mode
            )
        ) from None

ATOM_SYMBOLS = [
    "C",
    "N",
    "O",
    "S",
    "P",
    "F",
    "Cl",
    "Br",
    "I",
    "B",
    "Si",
    "Se",
    "Na",
    "K",
    "Ca",
    "Mg",
    "Fe",
    "Zn",
    "Cu",
    "Mn",
    "other",
]

HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.S,
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    Chem.rdchem.HybridizationType.UNSPECIFIED,
]


def _one_hot(value, choices: Sequence) -> List[float]:
    output = [0.0] * len(choices)
    try:
        index = choices.index(value)
    except ValueError:
        index = len(choices) - 1
    output[index] = 1.0
    return output


def _stable_seed(drug_id: str, base_seed: int) -> int:
    digest = hashlib.sha256((drug_id + str(base_seed)).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % (2**31 - 1)


def _source_digest(drug_ids: Sequence[str], records_by_id: Dict[str, dict]) -> str:
    hasher = hashlib.sha256()
    for drug_id in drug_ids:
        record = records_by_id[drug_id]
        hasher.update(drug_id.encode("utf-8"))
        hasher.update(b"\0")
        for key in (
            "canonical_isomeric_smiles",
            "canonical_achiral_smiles",
            "stereo_family_id",
            "stereo_state",
            "potential_chiral_elements",
            "specified_chiral_elements",
        ):
            hasher.update(str(record.get(key, "")).encode("utf-8"))
            hasher.update(b"\0")
        hasher.update(b"\n")
    return hasher.hexdigest()


def _as_int(value, default=0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _normalize_stereo_state(value: str) -> str | None:
    normalized = str(value or "").strip().lower().replace("-", "_")
    aliases = {
        "pure": "pure",
        "single_isomer": "pure",
        "fully_assigned": "pure",
        "enantiopure": "pure",
        "racemate": "racemate",
        "racemic": "racemate",
        "racemic_mixture": "racemate",
        "partial": "partial",
        "partially_assigned": "partial",
        "unspecified": "unspecified",
        "unknown": "unspecified",
        "unassigned": "unspecified",
    }
    return aliases.get(normalized)


def _first_present(row: dict, names: Sequence[str], default: str = "") -> str:
    

    for name in names:
        value = row.get(name)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return default


POTENTIAL_CENTRE_COLUMNS = ("potential_chiral_elements", "tetrahedral_centers")
SPECIFIED_CENTRE_COLUMNS = (
    "specified_chiral_elements",
    "assigned_tetrahedral_centers",
)
STEREO_STATE_COLUMNS = ("stereo_form_type", "stereo_state", "stereo_status")


def _load_stereo_records(stereo_csv: Path) -> Dict[str, dict]:
    raw_records: Dict[str, dict] = {}
    with Path(stereo_csv).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"drug_id", "canonical_isomeric_smiles"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "{} must contain columns {}".format(stereo_csv, sorted(required))
            )
        for row in reader:
            drug_id = row["drug_id"].strip()
            smiles = row["canonical_isomeric_smiles"].strip()
            if not drug_id or not smiles:
                continue
            if drug_id in raw_records:
                raise ValueError("Duplicate drug_id in {}: {}".format(stereo_csv, drug_id))
            raw_records[drug_id] = {
                "canonical_isomeric_smiles": smiles,
                "canonical_achiral_smiles": str(
                    row.get("canonical_achiral_smiles", "") or ""
                ).strip(),
                "stereo_family_id": str(
                    row.get("stereo_family_id", "") or ""
                ).strip(),
                "potential_chiral_elements": _as_int(
                    _first_present(row, POTENTIAL_CENTRE_COLUMNS, "0")
                ),
                "specified_chiral_elements": _as_int(
                    _first_present(row, SPECIFIED_CENTRE_COLUMNS, "0")
                ),
                "explicit_stereo_state": _normalize_stereo_state(
                    _first_present(row, STEREO_STATE_COLUMNS)
                ),
            }

    family_has_pure: Dict[str, bool] = {}
    for record in raw_records.values():
        family_id = record["stereo_family_id"]
        potential = record["potential_chiral_elements"]
        specified = record["specified_chiral_elements"]
        is_pure = potential > 0 and specified >= potential
        family_has_pure[family_id] = family_has_pure.get(family_id, False) or is_pure

    records_by_id: Dict[str, dict] = {}
    explicit_states = 0
    inferred_state_counts = {state: 0 for state in STEREO_STATES}
    for drug_id, record in raw_records.items():
        state = record.pop("explicit_stereo_state")
        potential = record["potential_chiral_elements"]
        specified = record["specified_chiral_elements"]
        family_id = record["stereo_family_id"]
        if state is None:
            if potential > 0 and specified >= potential:
                state = "pure"
            elif specified > 0:
                state = "partial"
            elif family_id and family_has_pure.get(family_id, False):
                state = "racemate"
            else:
                state = "unspecified"
            inferred_state_counts[state] += 1
        else:
            explicit_states += 1
        record["stereo_state"] = state
        record["stereo_state_id"] = STEREO_STATE_TO_ID[state]
        records_by_id[drug_id] = record

    total_states = explicit_states + sum(inferred_state_counts.values())
    if explicit_states < total_states:
        print(
            "stereo_state: {}/{} inferred (no column among {}); "
            "inferred counts {}".format(
                total_states - explicit_states,
                total_states,
                ", ".join(STEREO_STATE_COLUMNS),
                {
                    state: count
                    for state, count in inferred_state_counts.items()
                    if count
                },
            )
        )
        if inferred_state_counts["racemate"]:
            print(
                "stereo_state: {} drugs are labelled racemate purely by the "
                "shared-achiral-family rule; the racemate equal-weight branch "
                "rests on that inference".format(
                    inferred_state_counts["racemate"]
                )
            )
    return records_by_id


def _enumerate_input_stereoisomers(
    record: dict,
    max_stereo_isomers: int,
) -> List[str]:
    

    smiles = record["canonical_isomeric_smiles"]
    if record["stereo_state"] == "pure":
        return [smiles]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("RDKit could not parse {}".format(smiles))
    options = StereoEnumerationOptions(
        onlyUnassigned=True,
        unique=True,
        maxIsomers=int(max_stereo_isomers),
        tryEmbedding=False,
    )
    try:
        enumerated = list(EnumerateStereoisomers(mol, options=options))
    except Exception:
        enumerated = []
    variant_smiles = sorted(
        {
            Chem.MolToSmiles(variant, isomericSmiles=True, canonical=True)
            for variant in enumerated
            if variant is not None
        }
    )
    return variant_smiles[: int(max_stereo_isomers)] or [smiles]


def _embed_conformers(
    mol: Chem.Mol,
    drug_id: str,
    seed: int,
    max_3d_atoms: int,
    num_conformers: int,
    prune_rms_thresh: float,
) -> Tuple[Chem.Mol, List[Tuple[int, np.ndarray, bool]], str]:
    

    mol_h = Chem.AddHs(Chem.Mol(mol))
    if mol.GetNumAtoms() > max_3d_atoms:
        AllChem.Compute2DCoords(mol_h)
        source = "large-2d-fallback"
        conformer_ids = [mol_h.GetConformer().GetId()]
        geometry_valid = False
    else:
        params = AllChem.ETKDGv3()
        params.randomSeed = _stable_seed(drug_id, seed)
        params.maxIterations = 100
        params.numThreads = 0
        params.pruneRmsThresh = float(prune_rms_thresh)
        try:
            conformer_ids = list(
                AllChem.EmbedMultipleConfs(
                    mol_h,
                    numConfs=int(num_conformers),
                    params=params,
                )
            )
        except Exception:
            conformer_ids = []

        source = "etkdg-multiple"
        if not conformer_ids:
            mol_h.RemoveAllConformers()
            retry = AllChem.ETKDGv3()
            retry.randomSeed = _stable_seed(drug_id, seed + 104729)
            retry.useRandomCoords = True
            retry.maxIterations = 200
            retry.numThreads = 0
            retry.pruneRmsThresh = float(prune_rms_thresh)
            try:
                conformer_ids = list(
                    AllChem.EmbedMultipleConfs(
                        mol_h,
                        numConfs=int(num_conformers),
                        params=retry,
                    )
                )
            except Exception:
                conformer_ids = []
            source = "etkdg-random-multiple"

        geometry_valid = bool(conformer_ids)
        if not geometry_valid:
            AllChem.Compute2DCoords(mol_h)
            conformer_ids = [mol_h.GetConformer().GetId()]
            source = "2d-fallback"

    conformers: List[Tuple[int, np.ndarray, bool]] = []
    for conformer_id in conformer_ids:
        conformer = mol_h.GetConformer(int(conformer_id))
        coordinates = np.asarray(
            [
                list(conformer.GetAtomPosition(atom_index))
                for atom_index in range(mol.GetNumAtoms())
            ],
            dtype=np.float32,
        )
        coordinates -= coordinates.mean(axis=0, keepdims=True)
        conformers.append((int(conformer_id), coordinates, geometry_valid))
    return mol_h, conformers, source


def _find_chiral_centers_safely(mol: Chem.Mol) -> List[Tuple[int, str]]:
    

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    try:
        return list(
            Chem.FindMolChiralCenters(
                mol,
                includeUnassigned=True,
                useLegacyImplementation=False,
            )
        )
    except (RuntimeError, ValueError):
        try:
            return list(
                Chem.FindMolChiralCenters(
                    mol,
                    includeUnassigned=True,
                    useLegacyImplementation=True,
                )
            )
        except (RuntimeError, ValueError):
            centers: List[Tuple[int, str]] = []
            unspecified = Chem.rdchem.ChiralType.CHI_UNSPECIFIED
            for atom in mol.GetAtoms():
                if atom.GetChiralTag() == unspecified:
                    continue
                label = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else "?"
                centers.append((atom.GetIdx(), label if label in {"R", "S"} else "?"))
            return centers


def _cip_codes(
    mol: Chem.Mol,
    centers: Sequence[Tuple[int, str]] | None = None,
) -> np.ndarray:
    cip_code = np.zeros(mol.GetNumAtoms(), dtype=np.int64)
    if centers is None:
        centers = _find_chiral_centers_safely(mol)
    for atom_index, label in centers:
        cip_code[atom_index] = {"R": 1, "S": 2}.get(label, 3)
    return cip_code


def _chirality_features(
    mol: Chem.Mol,
    mol_h: Chem.Mol,
    geometry_valid: bool,
    conformer_id: int,
    centers: Sequence[Tuple[int, str]] | None = None,
    determinant_channels: str = DEFAULT_DETERMINANT_CHANNELS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    

    atom_count = mol.GetNumAtoms()
    if centers is None:
        centers = _find_chiral_centers_safely(mol)
    cip_code = _cip_codes(mol, centers=centers)
    signed_volume = np.zeros(atom_count, dtype=np.float32)
    channel_indices = _determinant_channel_indices(determinant_channels)
    determinant_invariants = np.zeros(
        (atom_count, len(channel_indices)), dtype=np.float32
    )
    atom_role = np.zeros(atom_count, dtype=np.int64)
    for atom_index, _label in centers:
        if 0 <= atom_index < atom_count:
            atom_role[atom_index] = 1

    Chem.AssignStereochemistry(mol_h, cleanIt=True, force=True)
    conformer = mol_h.GetConformer(int(conformer_id))

    for atom_index, label in centers:
        center_h = mol_h.GetAtomWithIdx(atom_index)
        neighbors = list(center_h.GetNeighbors())
        for neighbor in neighbors:
            neighbor_index = neighbor.GetIdx()
            if neighbor_index < atom_count and atom_role[neighbor_index] == 0:
                atom_role[neighbor_index] = 2
        if not geometry_valid or label not in {"R", "S"}:
            continue
        if len(neighbors) != 4:
            continue

        def cip_rank(atom: Chem.Atom) -> Tuple[int, int, int]:
            if atom.HasProp("_CIPRank"):
                rank = int(atom.GetProp("_CIPRank"))
            else:
                rank = atom.GetAtomicNum() * 1000 + atom.GetIdx()
            return rank, atom.GetAtomicNum(), atom.GetIdx()

        neighbors.sort(key=cip_rank, reverse=True)
        points = np.asarray(
            [list(conformer.GetAtomPosition(atom.GetIdx())) for atom in neighbors],
            dtype=np.float64,
        )
        center_point = np.asarray(
            list(conformer.GetAtomPosition(atom_index)), dtype=np.float64
        )
        chiral_matrix = np.column_stack(
            [
                points[0] - center_point,
                points[1] - center_point,
                points[3] - points[2],
            ]
        )
        raw_determinant = float(np.linalg.det(chiral_matrix))
        column_norms = np.linalg.norm(chiral_matrix, axis=0)
        normalized_matrix = chiral_matrix / np.maximum(column_norms, 1e-8)
        normalized_determinant = float(np.linalg.det(normalized_matrix))
        gram = normalized_matrix.T @ normalized_matrix
        gram_upper = [
            gram[0, 0],
            gram[0, 1],
            gram[0, 2],
            gram[1, 1],
            gram[1, 2],
            gram[2, 2],
        ]
        singular_values = np.linalg.svd(
            normalized_matrix, compute_uv=False
        )
        rank_ratio = float(
            singular_values[-1] / max(float(singular_values[0]), 1e-8)
        )
        cip_sign = 1.0 if label == "R" else -1.0
        determinant_sign = (
            float(np.sign(normalized_determinant))
            if abs(normalized_determinant) > 1e-8
            else 0.0
        )
        all_determinant_channels = np.asarray(
            [
                normalized_determinant,
                abs(normalized_determinant),
                np.tanh(np.log1p(abs(raw_determinant))),
                *gram_upper,
                rank_ratio,
                cip_sign * determinant_sign,
            ],
            dtype=np.float32,
        )
        determinant_invariants[atom_index] = all_determinant_channels[
            channel_indices
        ]

        magnitude = min(abs(normalized_determinant), 1.0)
        signed_volume[atom_index] = magnitude if label == "R" else -magnitude

    return cip_code, signed_volume, determinant_invariants, atom_role


def _atom_features(
    mol: Chem.Mol,
    cip_code: np.ndarray,
    signed_volume: np.ndarray,
    geometry_valid: bool,
) -> torch.Tensor:
    features: List[List[float]] = []
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in ATOM_SYMBOLS[:-1]:
            symbol = "other"
        hybridization = atom.GetHybridization()
        if hybridization not in HYBRIDIZATIONS:
            hybridization = Chem.rdchem.HybridizationType.UNSPECIFIED
        index = atom.GetIdx()
        atom_feature = (
            _one_hot(symbol, ATOM_SYMBOLS)
            + _one_hot(min(atom.GetDegree(), 6), list(range(7)))
            + [float(np.clip(atom.GetFormalCharge(), -3, 3)) / 3.0]
            + _one_hot(hybridization, HYBRIDIZATIONS)
            + _one_hot(int(cip_code[index]), [0, 1, 2, 3])
            + [
                float(atom.GetIsAromatic()),
                float(atom.IsInRing()),
                min(float(atom.GetTotalNumHs()) / 4.0, 1.0),
                min(float(atom.GetMass()) / 200.0, 1.5),
                float(signed_volume[index]),
                abs(float(signed_volume[index])),
                float(geometry_valid),
            ]
        )
        features.append(atom_feature)
    return torch.tensor(features, dtype=torch.float32)


def _chiral_center_features(
    cip_code: np.ndarray,
    signed_volume: np.ndarray,
    determinant_invariants: np.ndarray,
    geometry_valid: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    

    features: List[List[float]] = []
    specified_mask = np.isin(cip_code, [1, 2])
    for index, (code, volume) in enumerate(zip(cip_code, signed_volume)):
        features.append(
            _one_hot(int(code), [0, 1, 2, 3])
            + [
                float(code != 0),
                float(code in {1, 2}),
                float(volume),
                abs(float(volume)),
                float(geometry_valid),
            ]
            + determinant_invariants[index].astype(float).tolist()
        )
    return (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(specified_mask, dtype=torch.bool),
    )


def _bond_descriptor(bond: Chem.Bond | None) -> List[float]:
    bond_types = [
        None,
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
        "other",
    ]
    stereo_types = [
        Chem.rdchem.BondStereo.STEREONONE,
        Chem.rdchem.BondStereo.STEREOE,
        Chem.rdchem.BondStereo.STEREOZ,
        "other",
    ]
    if bond is None:
        bond_type = None
        stereo = Chem.rdchem.BondStereo.STEREONONE
        conjugated = 0.0
        in_ring = 0.0
    else:
        bond_type = bond.GetBondType()
        if bond_type not in bond_types[1:-1]:
            bond_type = "other"
        stereo = bond.GetStereo()
        if stereo not in stereo_types[:-1]:
            stereo = "other"
        conjugated = float(bond.GetIsConjugated())
        in_ring = float(bond.IsInRing())
    return (
        _one_hot(bond_type, bond_types)
        + [conjugated, in_ring]
        + _one_hot(stereo, stereo_types)
    )


def _chiral_local_frames(mol_h, coordinates, centers, atom_count):
    
    frames = {}
    for atom_index, label in centers:
        if not (0 <= atom_index < atom_count) or label not in {"R", "S"}:
            continue
        center_atom = mol_h.GetAtomWithIdx(atom_index)
        neighbors = [
            n for n in center_atom.GetNeighbors() if n.GetIdx() < atom_count
        ]
        if len(neighbors) < 2:
            continue

        def cip_rank(atom):
            if atom.HasProp("_CIPRank"):
                return int(atom.GetProp("_CIPRank")), atom.GetAtomicNum(), atom.GetIdx()
            return atom.GetAtomicNum() * 1000 + atom.GetIdx(), atom.GetAtomicNum(), atom.GetIdx()

        neighbors.sort(key=cip_rank, reverse=True)
        origin = coordinates[atom_index]
        u = coordinates[neighbors[0].GetIdx()] - origin
        v = coordinates[neighbors[1].GetIdx()] - origin
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < 1e-6 or nv < 1e-6:
            continue
        frames[atom_index] = (u / nu, v / nv)
    return frames


def _make_atom_edges(
    mol: Chem.Mol,
    coordinates: np.ndarray,
    geometry_valid: bool,
    local_cutoff: float,
    max_spatial_neighbors: int,
    rbf_bins: int,
    chiral_frames: Dict[int, Tuple[np.ndarray, np.ndarray]] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    atom_count = mol.GetNumAtoms()
    delta = coordinates[:, None, :] - coordinates[None, :, :]
    distances = np.sqrt(np.maximum(np.sum(delta * delta, axis=-1), 0.0))
    bond_lookup: Dict[Tuple[int, int], Chem.Bond] = {}
    bonded_neighbors: Dict[int, set] = {index: set() for index in range(atom_count)}
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_lookup[(begin, end)] = bond
        bond_lookup[(end, begin)] = bond
        bonded_neighbors[begin].add(end)
        bonded_neighbors[end].add(begin)

    edges = set()
    for source in range(atom_count):
        targets = set(bonded_neighbors[source])
        if geometry_valid and atom_count > 1:
            candidates = np.flatnonzero(
                (distances[source] <= local_cutoff)
                & (np.arange(atom_count) != source)
            )
            ordered = candidates[np.argsort(distances[source, candidates])]
            targets.update(ordered[:max_spatial_neighbors].tolist())
        for target in targets:
            edges.add((source, int(target)))

    edge_list = sorted(edges)
    if not edge_list:
        edge_list = [(index, index) for index in range(atom_count)]
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

    centers = np.linspace(0.0, max(local_cutoff, 1.0), rbf_bins, dtype=np.float32)
    gamma = float(rbf_bins) / max(local_cutoff, 1.0)
    edge_features: List[List[float]] = []
    for source, target in edge_list:
        distance = float(distances[source, target])
        rbf = np.exp(-gamma * (distance - centers) ** 2).tolist()
        row = (
            rbf
            + _bond_descriptor(bond_lookup.get((source, target)))
            + [float(geometry_valid)]
        )
        if chiral_frames is not None:
            frame = chiral_frames.get(int(target))
            if frame is not None and geometry_valid and source != target:
                w = coordinates[source] - coordinates[target]
                norm_w = np.linalg.norm(w)
                if norm_w > 1e-6:
                    signed = float(
                        np.dot(np.cross(frame[0], frame[1]), w / norm_w)
                    )
                    row += [signed, 1.0]
                else:
                    row += [0.0, 0.0]
            else:
                row += [0.0, 0.0]
        edge_features.append(row)
    return edge_index, torch.tensor(edge_features, dtype=torch.float32)


def _make_motifs(
    mol: Chem.Mol,
    cip_code: np.ndarray,
    signed_volume: np.ndarray,
    geometry_valid: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    

    cut_bonds: List[Tuple[int, int]] = []
    for (begin, end), _labels in BRICS.FindBRICSBonds(mol):
        cut_bonds.append((int(begin), int(end)))

    editable = Chem.RWMol(mol)
    for begin, end in cut_bonds:
        if editable.GetBondBetweenAtoms(begin, end) is not None:
            editable.RemoveBond(begin, end)
    fragmented = editable.GetMol()
    fragments = list(Chem.GetMolFrags(fragmented, asMols=False, sanitizeFrags=False))
    if not fragments:
        fragments = [tuple(range(mol.GetNumAtoms()))]

    atom_to_motif = np.zeros(mol.GetNumAtoms(), dtype=np.int64)
    for motif_index, atom_indices in enumerate(fragments):
        atom_to_motif[list(atom_indices)] = motif_index

    motif_edges = set()
    for begin, end in cut_bonds:
        motif_begin = int(atom_to_motif[begin])
        motif_end = int(atom_to_motif[end])
        if motif_begin != motif_end:
            motif_edges.add((motif_begin, motif_end))
            motif_edges.add((motif_end, motif_begin))
    for motif_index in range(len(fragments)):
        motif_edges.add((motif_index, motif_index))

    motif_edge_index = torch.tensor(
        sorted(motif_edges), dtype=torch.long
    ).t().contiguous()

    motif_features: List[List[float]] = []
    for atom_indices in fragments:
        atoms = [mol.GetAtomWithIdx(index) for index in atom_indices]
        size = max(len(atoms), 1)
        r_count = sum(cip_code[index] == 1 for index in atom_indices)
        s_count = sum(cip_code[index] == 2 for index in atom_indices)
        positive_volume = sum(signed_volume[index] > 0 for index in atom_indices)
        negative_volume = sum(signed_volume[index] < 0 for index in atom_indices)
        motif_features.append(
            [
                min(size / 32.0, 2.0),
                sum(atom.GetAtomicNum() not in {1, 6} for atom in atoms) / size,
                sum(atom.GetIsAromatic() for atom in atoms) / size,
                sum(atom.IsInRing() for atom in atoms) / size,
                r_count / size,
                s_count / size,
                positive_volume / size,
                negative_volume / size,
                float(geometry_valid),
            ]
        )

    return (
        torch.tensor(atom_to_motif, dtype=torch.long),
        motif_edge_index,
        torch.tensor(motif_features, dtype=torch.float32),
    )


def _build_variant_conformer_graphs(
    drug_id: str,
    smiles: str,
    stereo_isomer_index: int,
    seed: int,
    local_cutoff: float,
    max_spatial_neighbors: int,
    rbf_bins: int,
    max_3d_atoms: int,
    num_conformers: int,
    conformer_prune_rms: float,
    chiral_edge_features: bool = False,
    determinant_channels: str = DEFAULT_DETERMINANT_CHANNELS,
) -> Tuple[List[dict], str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("RDKit could not parse {} ({})".format(drug_id, smiles))
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    mol_h, conformers, geometry_source = _embed_conformers(
        mol=mol,
        drug_id="{}|stereo-{}".format(drug_id, stereo_isomer_index),
        seed=seed,
        max_3d_atoms=max_3d_atoms,
        num_conformers=num_conformers,
        prune_rms_thresh=conformer_prune_rms,
    )

    centers = _find_chiral_centers_safely(mol)
    graphs: List[dict] = []
    for conformer_id, coordinates, geometry_valid in conformers:
        (
            cip_code,
            signed_volume,
            determinant_invariants,
            atom_role,
        ) = _chirality_features(
            mol,
            mol_h,
            geometry_valid,
            conformer_id=conformer_id,
            centers=centers,
            determinant_channels=determinant_channels,
        )
        atom_x = _atom_features(mol, cip_code, signed_volume, geometry_valid)
        chiral_x, chiral_mask = _chiral_center_features(
            cip_code,
            signed_volume,
            determinant_invariants,
            geometry_valid,
        )
        chiral_frames = (
            _chiral_local_frames(mol_h, coordinates, centers, mol.GetNumAtoms())
            if chiral_edge_features
            else None
        )
        atom_edge_index, atom_edge_attr = _make_atom_edges(
            mol=mol,
            coordinates=coordinates,
            geometry_valid=geometry_valid,
            local_cutoff=local_cutoff,
            max_spatial_neighbors=max_spatial_neighbors,
            rbf_bins=rbf_bins,
            chiral_frames=chiral_frames,
        )
        atom_to_motif, motif_edge_index, motif_x = _make_motifs(
            mol, cip_code, signed_volume, geometry_valid
        )
        graphs.append(
            {
                "atom_x": atom_x,
                "atom_role": torch.tensor(atom_role, dtype=torch.long),
                "chiral_x": chiral_x,
                "chiral_mask": chiral_mask,
                "atom_edge_index": atom_edge_index,
                "atom_edge_attr": atom_edge_attr,
                "atom_to_motif": atom_to_motif,
                "motif_edge_index": motif_edge_index,
                "motif_x": motif_x,
                "explain_smiles": smiles,
                "num_atoms": int(atom_x.size(0)),
                "num_motifs": int(motif_x.size(0)),
                "stereo_isomer_index": int(stereo_isomer_index),
            }
        )
    if not graphs:
        raise RuntimeError("No conformer graph was generated for {}".format(drug_id))
    return graphs, geometry_source


def _build_molecular_ensemble_graphs(
    drug_id: str,
    record: dict,
    seed: int,
    local_cutoff: float,
    max_spatial_neighbors: int,
    rbf_bins: int,
    max_3d_atoms: int,
    num_conformers: int,
    conformer_prune_rms: float,
    max_stereo_isomers: int,
    chiral_edge_features: bool = False,
    determinant_channels: str = DEFAULT_DETERMINANT_CHANNELS,
) -> Tuple[List[dict], str, int]:
    variant_smiles = _enumerate_input_stereoisomers(
        record, max_stereo_isomers=max_stereo_isomers
    )
    conformers_per_variant = max(
        1, int(math.ceil(float(num_conformers) / len(variant_smiles)))
    )
    graphs: List[dict] = []
    geometry_sources = []
    for variant_index, smiles in enumerate(variant_smiles):
        variant_graphs, geometry_source = _build_variant_conformer_graphs(
            drug_id=drug_id,
            smiles=smiles,
            stereo_isomer_index=variant_index,
            seed=seed,
            local_cutoff=local_cutoff,
            max_spatial_neighbors=max_spatial_neighbors,
            rbf_bins=rbf_bins,
            max_3d_atoms=max_3d_atoms,
            num_conformers=conformers_per_variant,
            conformer_prune_rms=conformer_prune_rms,
            chiral_edge_features=chiral_edge_features,
            determinant_channels=determinant_channels,
        )
        graphs.extend(variant_graphs)
        geometry_sources.append(geometry_source)
    state = record["stereo_state"]
    for graph in graphs:
        graph["stereo_state_id"] = int(record["stereo_state_id"])
    source = "{}:{}".format(state, "|".join(sorted(set(geometry_sources))))
    return graphs, source, len(variant_smiles)


def _ragged_index(
    starts: torch.Tensor,
    counts: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    
    device = counts.device
    total = int(counts.sum().item())
    segment = torch.repeat_interleave(
        torch.arange(counts.numel(), device=device), counts
    )
    new_offsets = torch.cumsum(counts, 0) - counts
    within = torch.arange(total, device=device) - new_offsets[segment]
    return starts[segment] + within, segment, new_offsets


class MolecularGraphStore:
    

    def __init__(
        self,
        drug_ids: Sequence[str],
        graphs: Sequence[Sequence[dict]],
        metadata: dict,
    ):
        self.drug_ids = list(drug_ids)
        self.graphs = [list(conformer_graphs) for conformer_graphs in graphs]
        self.metadata = dict(metadata)
        if len(self.drug_ids) != len(self.graphs):
            raise ValueError("drug_ids and graphs have different lengths")
        if not self.graphs:
            raise ValueError("Molecular graph store is empty")
        if any(not conformer_graphs for conformer_graphs in self.graphs):
            raise ValueError("Every drug must contain at least one conformer graph")
        first_graph = self.graphs[0][0]
        self.atom_feature_dim = int(first_graph["atom_x"].size(-1))
        self.edge_feature_dim = int(first_graph["atom_edge_attr"].size(-1))
        self.motif_feature_dim = int(first_graph["motif_x"].size(-1))
        self.chiral_feature_dim = int(first_graph["chiral_x"].size(-1))
        self.conformer_counts = [len(item) for item in self.graphs]
        self.stereo_state_ids = [
            int(item[0]["stereo_state_id"]) for item in self.graphs
        ]

    def __len__(self) -> int:
        return len(self.graphs)

    def prepare_device_cache(self, device: torch.device) -> None:
        
        if getattr(self, "_cache_device", None) == device:
            return

        atom_x, atom_role, chiral_x, chiral_mask = [], [], [], []
        atom_edge_local, atom_edge_attr, atom_to_motif_local = [], [], []
        motif_x, motif_edge_local = [], []
        atom_counts, motif_counts, edge_counts, motif_edge_counts = [], [], [], []
        isomer_local, drug_conformer_counts = [], []

        for conformer_graphs in self.graphs:
            drug_conformer_counts.append(len(conformer_graphs))
            for graph in conformer_graphs:
                atom_x.append(graph["atom_x"])
                atom_role.append(graph["atom_role"])
                chiral_x.append(graph["chiral_x"])
                chiral_mask.append(graph["chiral_mask"])
                atom_edge_local.append(graph["atom_edge_index"])
                atom_edge_attr.append(graph["atom_edge_attr"])
                atom_to_motif_local.append(graph["atom_to_motif"])
                motif_x.append(graph["motif_x"])
                motif_edge_local.append(graph["motif_edge_index"])
                atom_counts.append(int(graph["num_atoms"]))
                motif_counts.append(int(graph["num_motifs"]))
                edge_counts.append(int(graph["atom_edge_index"].size(1)))
                motif_edge_counts.append(int(graph["motif_edge_index"].size(1)))
                isomer_local.append(int(graph["stereo_isomer_index"]))

        def _counts(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        def _starts(counts):
            return torch.cumsum(counts, 0) - counts

        self._c_atom_count = _counts(atom_counts)
        self._c_motif_count = _counts(motif_counts)
        self._c_edge_count = _counts(edge_counts)
        self._c_motif_edge_count = _counts(motif_edge_counts)
        self._c_atom_start = _starts(self._c_atom_count)
        self._c_motif_start = _starts(self._c_motif_count)
        self._c_edge_start = _starts(self._c_edge_count)
        self._c_motif_edge_start = _starts(self._c_motif_edge_count)
        self._c_isomer_local = _counts(isomer_local)
        self._d_conformer_count = _counts(drug_conformer_counts)
        self._d_conformer_start = _starts(self._d_conformer_count)
        self._d_stereo_state = _counts(self.stereo_state_ids)
        self._max_isomer_local = int(self._c_isomer_local.max().item()) + 1

        self._g_atom_x = torch.cat(atom_x, 0).to(device)
        self._g_atom_role = torch.cat(atom_role, 0).to(device)
        self._g_chiral_x = torch.cat(chiral_x, 0).to(device)
        self._g_chiral_mask = torch.cat(chiral_mask, 0).to(device)
        self._g_atom_edge_local = torch.cat(atom_edge_local, 1).to(device)
        self._g_atom_edge_attr = torch.cat(atom_edge_attr, 0).to(device)
        self._g_atom_to_motif_local = torch.cat(atom_to_motif_local, 0).to(device)
        self._g_motif_x = torch.cat(motif_x, 0).to(device)
        self._g_motif_edge_local = torch.cat(motif_edge_local, 1).to(device)
        self._cache_device = device

    def cache_bytes(self) -> int:
        
        if getattr(self, "_cache_device", None) is None:
            return 0
        names = (
            "_g_atom_x", "_g_atom_role", "_g_chiral_x", "_g_chiral_mask",
            "_g_atom_edge_local", "_g_atom_edge_attr",
            "_g_atom_to_motif_local", "_g_motif_x", "_g_motif_edge_local",
        )
        return sum(
            getattr(self, name).element_size() * getattr(self, name).nelement()
            for name in names
        )

    def batch(self, indices, device: torch.device) -> dict:
        if getattr(self, "_cache_device", None) is None:
            return self._batch_python(indices, device)
        if not torch.is_tensor(indices):
            indices = torch.as_tensor(list(indices), dtype=torch.long)
        selected = indices.to(self._cache_device, dtype=torch.long)

        conformer_index, conformer_to_drug, _ = _ragged_index(
            self._d_conformer_start[selected],
            self._d_conformer_count[selected],
        )

        atom_counts = self._c_atom_count[conformer_index]
        motif_counts = self._c_motif_count[conformer_index]
        atom_gather, atom_batch, new_atom_offset = _ragged_index(
            self._c_atom_start[conformer_index], atom_counts
        )
        motif_gather, motif_batch, new_motif_offset = _ragged_index(
            self._c_motif_start[conformer_index], motif_counts
        )
        edge_gather, edge_segment, _ = _ragged_index(
            self._c_edge_start[conformer_index],
            self._c_edge_count[conformer_index],
        )
        motif_edge_gather, motif_edge_segment, _ = _ragged_index(
            self._c_motif_edge_start[conformer_index],
            self._c_motif_edge_count[conformer_index],
        )

        composite = (
            conformer_to_drug * self._max_isomer_local
            + self._c_isomer_local[conformer_index]
        )
        unique_composite, conformer_to_isomer = torch.unique(
            composite, sorted=True, return_inverse=True
        )
        isomer_to_drug = unique_composite // self._max_isomer_local

        batch = {
            "atom_x": self._g_atom_x[atom_gather],
            "atom_role": self._g_atom_role[atom_gather],
            "chiral_x": self._g_chiral_x[atom_gather],
            "chiral_mask": self._g_chiral_mask[atom_gather],
            "atom_edge_index": (
                self._g_atom_edge_local[:, edge_gather]
                + new_atom_offset[edge_segment].unsqueeze(0)
            ),
            "atom_edge_attr": self._g_atom_edge_attr[edge_gather],
            "atom_to_motif": (
                self._g_atom_to_motif_local[atom_gather]
                + new_motif_offset[atom_batch]
            ),
            "atom_batch": atom_batch,
            "motif_x": self._g_motif_x[motif_gather],
            "motif_edge_index": (
                self._g_motif_edge_local[:, motif_edge_gather]
                + new_motif_offset[motif_edge_segment].unsqueeze(0)
            ),
            "motif_batch": motif_batch,
            "conformer_to_drug": conformer_to_drug,
            "conformer_to_isomer": conformer_to_isomer,
            "isomer_to_drug": isomer_to_drug,
            "drug_stereo_state": self._d_stereo_state[selected],
        }
        if device == self._cache_device:
            return batch
        return {name: tensor.to(device) for name, tensor in batch.items()}

    def _batch_python(self, indices: Iterable[int], device: torch.device) -> dict:
        atom_x = []
        atom_role = []
        chiral_x = []
        chiral_mask = []
        atom_edges = []
        atom_edge_attr = []
        atom_to_motif = []
        atom_batch = []
        motif_x = []
        motif_edges = []
        motif_batch = []
        conformer_to_drug = []
        conformer_to_isomer = []
        isomer_to_drug = []
        isomer_lookup = {}
        selected_stereo_state_ids = []
        atom_offset = 0
        motif_offset = 0

        for drug_batch_index, index in enumerate(indices):
            selected_stereo_state_ids.append(self.stereo_state_ids[int(index)])
            for graph in self.graphs[int(index)]:
                conformer_index = len(conformer_to_drug)
                conformer_to_drug.append(drug_batch_index)
                isomer_key = (
                    drug_batch_index,
                    int(graph["stereo_isomer_index"]),
                )
                if isomer_key not in isomer_lookup:
                    isomer_lookup[isomer_key] = len(isomer_to_drug)
                    isomer_to_drug.append(drug_batch_index)
                conformer_to_isomer.append(isomer_lookup[isomer_key])
                atom_x.append(graph["atom_x"])
                atom_role.append(graph["atom_role"])
                chiral_x.append(graph["chiral_x"])
                chiral_mask.append(graph["chiral_mask"])
                atom_edges.append(graph["atom_edge_index"] + atom_offset)
                atom_edge_attr.append(graph["atom_edge_attr"])
                atom_to_motif.append(graph["atom_to_motif"] + motif_offset)
                atom_batch.append(
                    torch.full(
                        (graph["num_atoms"],), conformer_index, dtype=torch.long
                    )
                )
                motif_x.append(graph["motif_x"])
                motif_edges.append(graph["motif_edge_index"] + motif_offset)
                motif_batch.append(
                    torch.full(
                        (graph["num_motifs"],), conformer_index, dtype=torch.long
                    )
                )
                atom_offset += graph["num_atoms"]
                motif_offset += graph["num_motifs"]

        batch = {
            "atom_x": torch.cat(atom_x, dim=0),
            "atom_role": torch.cat(atom_role, dim=0),
            "chiral_x": torch.cat(chiral_x, dim=0),
            "chiral_mask": torch.cat(chiral_mask, dim=0),
            "atom_edge_index": torch.cat(atom_edges, dim=1),
            "atom_edge_attr": torch.cat(atom_edge_attr, dim=0),
            "atom_to_motif": torch.cat(atom_to_motif, dim=0),
            "atom_batch": torch.cat(atom_batch, dim=0),
            "motif_x": torch.cat(motif_x, dim=0),
            "motif_edge_index": torch.cat(motif_edges, dim=1),
            "motif_batch": torch.cat(motif_batch, dim=0),
            "conformer_to_drug": torch.tensor(
                conformer_to_drug, dtype=torch.long
            ),
            "conformer_to_isomer": torch.tensor(
                conformer_to_isomer, dtype=torch.long
            ),
            "isomer_to_drug": torch.tensor(isomer_to_drug, dtype=torch.long),
            "drug_stereo_state": torch.tensor(
                selected_stereo_state_ids, dtype=torch.long
            ),
        }
        return {name: tensor.to(device) for name, tensor in batch.items()}


def load_or_build_graph_store(
    stereo_csv: Path,
    drug_ids: Sequence[str],
    cache_path: Path,
    force_rebuild: bool = False,
    seed: int = 0,
    local_cutoff: float = 4.5,
    max_spatial_neighbors: int = 16,
    rbf_bins: int = 16,
    max_3d_atoms: int = 128,
    num_conformers: int = 5,
    conformer_prune_rms: float = 0.5,
    max_stereo_isomers: int = 4,
    chiral_edge_features: bool = False,
    determinant_channels: str = DEFAULT_DETERMINANT_CHANNELS,
) -> MolecularGraphStore:
    

    stereo_csv = Path(stereo_csv)
    cache_path = Path(cache_path)
    determinant_indices = _determinant_channel_indices(determinant_channels)
    records_by_id = _load_stereo_records(stereo_csv)
    missing = [drug_id for drug_id in drug_ids if drug_id not in records_by_id]
    if missing:
        raise ValueError("Missing stereochemical SMILES for: {}".format(missing[:10]))

    settings = {
        "version": CACHE_VERSION,
        "source_digest": _source_digest(drug_ids, records_by_id),
        "coordinate_source": "generated-stereoisomer-multiconformer-ensemble",
        "seed": int(seed),
        "local_cutoff": float(local_cutoff),
        "max_spatial_neighbors": int(max_spatial_neighbors),
        "rbf_bins": int(rbf_bins),
        "max_3d_atoms": int(max_3d_atoms),
        "num_conformers": int(num_conformers),
        "conformer_prune_rms": float(conformer_prune_rms),
        "max_stereo_isomers": int(max_stereo_isomers),
        "chiral_edge_features": bool(chiral_edge_features),
    }
    if determinant_channels != DEFAULT_DETERMINANT_CHANNELS:
        settings["determinant_channels"] = str(determinant_channels)
    if cache_path.exists() and not force_rebuild:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            payload.get("settings") == settings
            and payload.get("drug_ids") == list(drug_ids)
            and payload.get("complete", True)
        ):
            print("loaded CSIL graph cache:", cache_path)
            return MolecularGraphStore(
                payload["drug_ids"], payload["graphs"], dict(payload.get("metadata", {}), explain_graph_settings=settings)
            )
        print("graph cache settings changed; rebuilding:", cache_path)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    graphs: List[List[dict]] = []
    geometry_sources: Dict[str, int] = {}
    conformer_counts: List[int] = []
    atom_counts: List[int] = []
    motif_counts: List[int] = []
    stereo_isomer_counts: List[int] = []
    atom_role_counts = np.zeros(3, dtype=np.int64)
    stereo_state_counts = {state: 0 for state in STEREO_STATES}
    for index, drug_id in enumerate(drug_ids):
        record = records_by_id[drug_id]
        conformer_graphs, geometry_source, stereo_isomer_count = (
            _build_molecular_ensemble_graphs(
                drug_id=drug_id,
                record=record,
                seed=seed,
                local_cutoff=local_cutoff,
                max_spatial_neighbors=max_spatial_neighbors,
                rbf_bins=rbf_bins,
                max_3d_atoms=max_3d_atoms,
                num_conformers=num_conformers,
                conformer_prune_rms=conformer_prune_rms,
                max_stereo_isomers=max_stereo_isomers,
                chiral_edge_features=chiral_edge_features,
                determinant_channels=determinant_channels,
            )
        )
        graphs.append(conformer_graphs)
        stereo_isomer_counts.append(stereo_isomer_count)
        stereo_state_counts[record["stereo_state"]] += 1
        geometry_sources[geometry_source] = geometry_sources.get(geometry_source, 0) + 1
        conformer_counts.append(len(conformer_graphs))
        atom_counts.extend(graph["num_atoms"] for graph in conformer_graphs)
        motif_counts.extend(graph["num_motifs"] for graph in conformer_graphs)
        for graph in conformer_graphs:
            atom_role_counts += np.bincount(
                graph["atom_role"].numpy(), minlength=3
            )
        if (index + 1) % 50 == 0 or index + 1 == len(drug_ids):
            print("prepared CSIL graphs: {}/{}".format(index + 1, len(drug_ids)))

    metadata = {
        "geometry_sources": geometry_sources,
        "requested_conformers_per_drug": int(num_conformers),
        "maximum_stereo_isomers_per_drug": int(max_stereo_isomers),
        "stereo_state_counts": stereo_state_counts,
        "determinant_channels": str(determinant_channels),
        "determinant_channel_names": [
            DETERMINANT_CHANNEL_NAMES[index] for index in determinant_indices
        ],
        "conformer_atom_role_counts": {
            "non_chiral": int(atom_role_counts[0]),
            "chiral_center": int(atom_role_counts[1]),
            "chiral_related": int(atom_role_counts[2]),
        },
        "total_enumerated_stereo_isomers": int(sum(stereo_isomer_counts)),
        "max_enumerated_stereo_isomers_per_drug": max(stereo_isomer_counts),
        "mean_enumerated_stereo_isomers_per_drug": float(
            np.mean(stereo_isomer_counts)
        ),
        "total_conformers": int(sum(conformer_counts)),
        "min_conformers_per_drug": min(conformer_counts),
        "max_conformers_per_drug": max(conformer_counts),
        "mean_conformers_per_drug": float(np.mean(conformer_counts)),
        "min_atoms": min(atom_counts),
        "max_atoms": max(atom_counts),
        "mean_atoms": float(np.mean(atom_counts)),
        "min_motifs": min(motif_counts),
        "max_motifs": max(motif_counts),
        "mean_motifs": float(np.mean(motif_counts)),
    }
    metadata["explain_graph_settings"] = settings
    torch.save(
        {
            "settings": settings,
            "drug_ids": list(drug_ids),
            "graphs": graphs,
            "metadata": metadata,
            "complete": True,
        },
        cache_path,
    )
    print("saved CSIL graph cache:", cache_path)
    print("graph metadata:", metadata)
    return MolecularGraphStore(drug_ids, graphs, metadata)


class ResidualAtomBlock(nn.Module):
    

    def __init__(self, hidden_dim: int, heads: int, edge_dim: int, dropout: float):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.attention = TransformerConv(
            hidden_dim,
            hidden_dim // heads,
            heads=heads,
            concat=True,
            beta=True,
            dropout=dropout,
            edge_dim=edge_dim,
        )
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        update = self.attention(h, edge_index, edge_attr)
        h = self.attention_norm(h + self.dropout(update))
        return self.ffn_norm(h + self.dropout(self.ffn(h)))


class SparseChiralCrossAttention(nn.Module):
    

    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        edge_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.heads = int(heads)
        self.head_dim = hidden_dim // heads
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.related_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.related_value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.other_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.other_value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, heads),
        )
        self.source_role_bias = nn.Embedding(3, heads)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        center_h: torch.Tensor,
        context_h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        atom_role: torch.Tensor,
        center_mask: torch.Tensor,
    ) -> torch.Tensor:
        source_all, target_all = edge_index
        selected = torch.nonzero(center_mask[target_all], as_tuple=False).flatten()
        if selected.numel() == 0:
            return center_h

        source = source_all[selected]
        target = target_all[selected]
        selected_edge_attr = edge_attr[selected]
        source_role = atom_role[source]
        related = (source_role == 2).unsqueeze(-1)

        query = self.query(center_h[target]).view(
            -1, self.heads, self.head_dim
        )
        related_key = self.related_key(context_h[source])
        other_key = self.other_key(context_h[source])
        related_value = self.related_value(context_h[source])
        other_value = self.other_value(context_h[source])
        key = torch.where(related, related_key, other_key).view(
            -1, self.heads, self.head_dim
        )
        value = torch.where(related, related_value, other_value).view(
            -1, self.heads, self.head_dim
        )

        scores = (query * key).sum(dim=-1) / math.sqrt(self.head_dim)
        scores = (
            scores
            + self.edge_bias(selected_edge_attr)
            + self.source_role_bias(source_role)
        )
        weights = segment_softmax(scores, target)
        messages = weights.unsqueeze(-1) * value
        aggregated = center_h.new_zeros(
            (center_h.size(0), self.heads, self.head_dim)
        )
        aggregated.index_add_(0, target, messages)
        update = self.output(aggregated.reshape(center_h.size(0), -1))
        candidate = self.attention_norm(center_h + self.dropout(update))
        candidate = self.ffn_norm(candidate + self.dropout(self.ffn(candidate)))
        return torch.where(center_mask.unsqueeze(-1), candidate, center_h)


class LocalGlobalMotifBlock(nn.Module):
    

    def __init__(self, hidden_dim: int, heads: int, dropout: float):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.local_attention = TransformerConv(
            hidden_dim,
            hidden_dim // heads,
            heads=heads,
            concat=True,
            beta=True,
            dropout=dropout,
        )
        self.global_attention = nn.MultiheadAttention(
            hidden_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.merge = nn.Linear(hidden_dim * 2, hidden_dim)
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        motif_batch: torch.Tensor,
    ) -> torch.Tensor:
        local = self.local_attention(h, edge_index)
        dense, mask = to_dense_batch(h, motif_batch)
        global_dense, _ = self.global_attention(
            dense,
            dense,
            dense,
            key_padding_mask=~mask,
            need_weights=False,
        )
        global_context = global_dense[mask]
        update = self.merge(torch.cat([local, global_context], dim=-1))
        h = self.attention_norm(h + self.dropout(update))
        return self.ffn_norm(h + self.dropout(self.ffn(h)))


class CSIL(nn.Module):
    

    def __init__(
        self,
        graph_store: MolecularGraphStore,
        event_num: int,
        hidden_dim: int = 96,
        atom_layers: int = 3,
        motif_layers: int = 2,
        heads: int = 4,
        coattention_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.graph_store = graph_store
        self.hidden_dim = hidden_dim
        self._drug_table = None
        self.atom_projection = nn.Sequential(
            nn.Linear(graph_store.atom_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.atom_role_embedding = nn.Embedding(3, hidden_dim)
        self.atom_role_norm = nn.LayerNorm(hidden_dim)
        self.atom_blocks = nn.ModuleList(
            [
                ResidualAtomBlock(
                    hidden_dim=hidden_dim,
                    heads=heads,
                    edge_dim=graph_store.edge_feature_dim,
                    dropout=dropout,
                )
                for _ in range(atom_layers)
            ]
        )
        self.chiral_projection = nn.Sequential(
            nn.Linear(graph_store.chiral_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.chiral_atom_score = nn.Linear(hidden_dim, 1)
        self.chiral_token_norm = nn.LayerNorm(hidden_dim)
        self.chiral_cross_attention = SparseChiralCrossAttention(
            hidden_dim=hidden_dim,
            heads=heads,
            edge_dim=graph_store.edge_feature_dim,
            dropout=dropout,
        )
        self.stereo_token_norm = nn.LayerNorm(hidden_dim)
        self.stereo_state_embedding = nn.Embedding(
            len(STEREO_STATES), hidden_dim
        )
        self.atom_to_motif_score = nn.Linear(hidden_dim, 1)
        self.motif_projection = nn.Sequential(
            nn.Linear(graph_store.motif_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.motif_input_norm = nn.LayerNorm(hidden_dim)
        self.motif_blocks = nn.ModuleList(
            [
                LocalGlobalMotifBlock(
                    hidden_dim=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(motif_layers)
            ]
        )
        self.conformer_motif_score = nn.Linear(hidden_dim, 1)
        self.conformer_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.isomer_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        coattention_dim = min(int(coattention_dim), hidden_dim)
        self.cross_query = nn.Linear(hidden_dim, coattention_dim, bias=False)
        self.cross_key = nn.Linear(hidden_dim, coattention_dim, bias=False)
        self.cross_value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.motif_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.motif_pool_score = nn.Linear(hidden_dim, 1)
        self.drug_stereo_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, event_num),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @staticmethod
    def _masked_softmax(
        scores: torch.Tensor,
        mask: torch.Tensor,
        dim: int,
    ) -> torch.Tensor:
        minimum = torch.finfo(scores.dtype).min
        return torch.softmax(scores.masked_fill(~mask, minimum), dim=dim)

    def _encode_unique_drugs(
        self,
        drug_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = drug_indices.device
        batch = self.graph_store.batch(drug_indices.detach(), device=device)
        atom_h = self.atom_role_norm(
            self.atom_projection(batch["atom_x"])
            + self.atom_role_embedding(batch["atom_role"])
        )
        for block in self.atom_blocks:
            atom_h = block(
                atom_h,
                batch["atom_edge_index"],
                batch["atom_edge_attr"],
            )

        chiral_atom_h = self.chiral_token_norm(
            atom_h + self.chiral_projection(batch["chiral_x"])
        )
        chiral_atom_h = self.chiral_cross_attention(
            center_h=chiral_atom_h,
            context_h=atom_h,
            edge_index=batch["atom_edge_index"],
            edge_attr=batch["atom_edge_attr"],
            atom_role=batch["atom_role"],
            center_mask=batch["chiral_mask"],
        )
        chiral_gate = torch.sigmoid(
            self.chiral_atom_score(chiral_atom_h).squeeze(-1)
        ) * batch["chiral_mask"].to(chiral_atom_h.dtype)
        conformer_count = int(batch["conformer_to_drug"].numel())
        conformer_chiral = chiral_atom_h.new_zeros(
            (conformer_count, self.hidden_dim)
        )
        conformer_chiral_weight = chiral_atom_h.new_zeros(conformer_count)
        conformer_chiral.index_add_(
            0,
            batch["atom_batch"],
            chiral_gate.unsqueeze(-1) * chiral_atom_h,
        )
        conformer_chiral_weight.index_add_(
            0, batch["atom_batch"], chiral_gate
        )
        conformer_chiral = conformer_chiral / conformer_chiral_weight.clamp_min(
            1e-6
        ).unsqueeze(-1)

        motif_index = batch["atom_to_motif"]
        motif_count = int(batch["motif_x"].size(0))
        atom_scores = self.atom_to_motif_score(atom_h).squeeze(-1)
        atom_weights = segment_softmax(atom_scores, motif_index)
        pooled_atoms = atom_h.new_zeros((motif_count, self.hidden_dim))
        pooled_atoms.index_add_(0, motif_index, atom_weights.unsqueeze(-1) * atom_h)
        motif_h = self.motif_input_norm(
            pooled_atoms + self.motif_projection(batch["motif_x"])
        )
        for block in self.motif_blocks:
            motif_h = block(
                motif_h,
                batch["motif_edge_index"],
                batch["motif_batch"],
            )
        conformer_motifs, conformer_mask = to_dense_batch(
            motif_h, batch["motif_batch"]
        )
        motif_scores = self.conformer_motif_score(conformer_motifs).squeeze(-1)
        motif_weights = self._masked_softmax(
            motif_scores,
            conformer_mask,
            dim=-1,
        )
        conformer_embeddings = torch.sum(
            motif_weights.unsqueeze(-1) * conformer_motifs,
            dim=1,
        )
        conformer_logits = self.conformer_score(
            conformer_embeddings
        ).squeeze(-1)
        conformer_to_drug = batch["conformer_to_drug"]
        conformer_to_isomer = batch["conformer_to_isomer"]
        within_isomer_weights = segment_softmax(
            conformer_logits,
            conformer_to_isomer,
        )

        drug_count = int(drug_indices.numel())
        isomer_to_drug = batch["isomer_to_drug"]
        isomer_count = int(isomer_to_drug.numel())
        isomer_embeddings = conformer_embeddings.new_zeros(
            (isomer_count, self.hidden_dim)
        )
        isomer_embeddings.index_add_(
            0,
            conformer_to_isomer,
            within_isomer_weights.unsqueeze(-1) * conformer_embeddings,
        )
        learned_isomer_weights = segment_softmax(
            self.isomer_score(isomer_embeddings).squeeze(-1),
            isomer_to_drug,
        )
        isomers_per_drug = conformer_embeddings.new_zeros(drug_count)
        isomers_per_drug.index_add_(
            0,
            isomer_to_drug,
            conformer_embeddings.new_ones(isomer_count),
        )
        equal_isomer_weights = 1.0 / isomers_per_drug[
            isomer_to_drug
        ].clamp_min(1.0)
        is_racemate = (
            batch["drug_stereo_state"][isomer_to_drug]
            == STEREO_STATE_TO_ID["racemate"]
        )
        isomer_weights = torch.where(
            is_racemate,
            equal_isomer_weights,
            learned_isomer_weights,
        )
        conformer_weights = (
            within_isomer_weights * isomer_weights[conformer_to_isomer]
        )

        max_motifs = int(conformer_motifs.size(1))
        drug_motifs = conformer_motifs.new_zeros(
            (drug_count, max_motifs, self.hidden_dim)
        )
        drug_motifs.index_add_(
            0,
            conformer_to_drug,
            conformer_weights[:, None, None] * conformer_motifs,
        )
        drug_mask_count = conformer_motifs.new_zeros(
            (drug_count, max_motifs)
        )
        drug_mask_count.index_add_(
            0,
            conformer_to_drug,
            conformer_mask.to(conformer_motifs.dtype),
        )
        drug_chiral = conformer_motifs.new_zeros(
            (drug_count, self.hidden_dim)
        )
        drug_chiral.index_add_(
            0,
            conformer_to_drug,
            conformer_weights.unsqueeze(-1) * conformer_chiral,
        )
        state_token = self.stereo_state_embedding(batch["drug_stereo_state"])
        stereo_token = self.stereo_token_norm(drug_chiral + state_token)

        drug_motifs = torch.cat(
            [drug_motifs, stereo_token.unsqueeze(1)], dim=1
        )
        drug_mask = torch.cat(
            [
                drug_mask_count > 0,
                torch.ones(
                    (drug_count, 1), dtype=torch.bool, device=device
                ),
            ],
            dim=1,
        )
        return drug_motifs, drug_mask, stereo_token

    @torch.no_grad()
    def build_drug_table(
        self,
        chunk_size: int = 256,
        device: torch.device | None = None,
    ) -> None:
        
        was_training = self.training
        self.eval()
        if device is None:
            device = next(self.parameters()).device
        total = len(self.graph_store)
        motif_parts, mask_parts, stereo_parts = [], [], []
        for start in range(0, total, chunk_size):
            drug_indices = torch.arange(
                start, min(start + chunk_size, total), device=device
            )
            motifs, mask, stereo = self._encode_unique_drugs(drug_indices)
            motif_parts.append(motifs)
            mask_parts.append(mask)
            stereo_parts.append(stereo)
        slots = max(part.size(1) for part in motif_parts)
        motif_table = torch.cat(
            [F.pad(part, (0, 0, 0, slots - part.size(1))) for part in motif_parts],
            dim=0,
        )
        mask_table = torch.cat(
            [F.pad(part, (0, slots - part.size(1))) for part in mask_parts],
            dim=0,
        )
        stereo_table = torch.cat(stereo_parts, dim=0)
        self._drug_table = (motif_table, mask_table, stereo_table)
        if was_training:
            self.train()

    def clear_drug_table(self) -> None:
        self._drug_table = None

    def _pool_motifs(self, motifs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.motif_pool_score(motifs).squeeze(-1)
        weights = self._masked_softmax(scores, mask, dim=-1)
        return torch.sum(weights.unsqueeze(-1) * motifs, dim=1)

    def forward(self, pair_indices: torch.Tensor, return_attention: bool = False):
        if pair_indices.ndim != 2 or pair_indices.size(1) != 2:
            raise ValueError("pair_indices must have shape [batch, 2]")

        if self._drug_table is not None:
            dense_motifs, dense_mask, stereo_tokens = self._drug_table
            pair_lookup = pair_indices
        else:
            flat = pair_indices.reshape(-1)
            unique_drugs, inverse = torch.unique(
                flat, sorted=True, return_inverse=True
            )
            dense_motifs, dense_mask, stereo_tokens = self._encode_unique_drugs(
                unique_drugs
            )
            pair_lookup = inverse.view(-1, 2)
        motifs_a = dense_motifs[pair_lookup[:, 0]]
        motifs_b = dense_motifs[pair_lookup[:, 1]]
        mask_a = dense_mask[pair_lookup[:, 0]]
        mask_b = dense_mask[pair_lookup[:, 1]]
        stereo_a = stereo_tokens[pair_lookup[:, 0]]
        stereo_b = stereo_tokens[pair_lookup[:, 1]]

        query_a = self.cross_query(motifs_a)
        query_b = self.cross_query(motifs_b)
        key_a = self.cross_key(motifs_a)
        key_b = self.cross_key(motifs_b)
        value_a = self.cross_value(motifs_a)
        value_b = self.cross_value(motifs_b)
        interaction = torch.bmm(query_a, key_b.transpose(1, 2)) / math.sqrt(
            query_a.size(-1)
        )
        pair_mask = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)
        attention_ab = self._masked_softmax(interaction, pair_mask, dim=2)
        attention_ba = self._masked_softmax(
            interaction.transpose(1, 2),
            pair_mask.transpose(1, 2),
            dim=2,
        )
        context_a = torch.bmm(attention_ab, value_b)
        context_b = torch.bmm(attention_ba, value_a)

        fused_a = self.motif_fusion(
            torch.cat(
                [
                    motifs_a,
                    context_a,
                    motifs_a * context_a,
                    torch.abs(motifs_a - context_a),
                ],
                dim=-1,
            )
        )
        fused_b = self.motif_fusion(
            torch.cat(
                [
                    motifs_b,
                    context_b,
                    motifs_b * context_b,
                    torch.abs(motifs_b - context_b),
                ],
                dim=-1,
            )
        )
        pooled_a = self._pool_motifs(fused_a, mask_a)
        pooled_b = self._pool_motifs(fused_b, mask_b)
        z_a = self.drug_stereo_fusion(
            torch.cat([pooled_a, stereo_a], dim=-1)
        )
        z_b = self.drug_stereo_fusion(
            torch.cat([pooled_b, stereo_b], dim=-1)
        )
        logits = self.classifier(torch.cat([z_a, z_b], dim=-1))
        if not return_attention:
            return logits
        return logits, {
            "interaction": interaction,
            "attention_ab": attention_ab,
            "attention_ba": attention_ba,
            "mask_a": mask_a,
            "mask_b": mask_b,
        }


__all__ = [
    "CACHE_VERSION",
    "MolecularGraphStore",
    "CSIL",
    "load_or_build_graph_store",
]
