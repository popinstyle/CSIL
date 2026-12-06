import argparse
import json
import hashlib
from ablation_config import ARMS, arm_settings
import importlib.util
import pandas as pd
import numpy as np
import csv
from collections import defaultdict
import os
import random
from pathlib import Path

import warnings

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = (
    SCRIPT_DIR.parent
    / "outputs"
    / "chiral_ddi_6952"
    / "task1_multiclass"
)
FOUR_SCENARIO_SPLIT_FILENAMES = {
    "known_known": "task1_known_known.csv",
    "known_parent_new_isomer": "task1_known_parent_new_isomer.csv",
    "known_drug_new_parent": "task1_known_drug_new_parent.csv",
    "new_parent_new_parent": "task1_new_parent_new_parent.csv",
}


def load_stereo_model():
    
    from module_ablation_model import CSIL, load_or_build_graph_store
    return CSIL, load_or_build_graph_store


def load_training_dependencies():
    
    global torch, nn, F, DataLoader, TensorDataset, WeightedRandomSampler
    global CSIL, load_or_build_graph_store
    global accuracy_score, auc, roc_auc_score, recall_score, f1_score
    global label_binarize, precision_recall_curve, precision_score
    import torch as _torch
    import torch.nn as _nn
    import torch.nn.functional as _functional
    from sklearn.metrics import accuracy_score as _accuracy_score
    from sklearn.metrics import auc as _auc
    from sklearn.metrics import roc_auc_score as _roc_auc_score
    from sklearn.metrics import recall_score as _recall_score
    from sklearn.metrics import f1_score as _f1_score
    from sklearn.preprocessing import label_binarize as _label_binarize
    from sklearn.metrics import precision_recall_curve as _precision_recall_curve
    from sklearn.metrics import precision_score as _precision_score
    from torch.utils.data import DataLoader as _DataLoader
    from torch.utils.data import TensorDataset as _TensorDataset
    from torch.utils.data import WeightedRandomSampler as _WeightedRandomSampler

    torch = _torch
    nn = _nn
    F = _functional
    DataLoader = _DataLoader
    TensorDataset = _TensorDataset
    WeightedRandomSampler = _WeightedRandomSampler
    accuracy_score = _accuracy_score
    auc = _auc
    roc_auc_score = _roc_auc_score
    recall_score = _recall_score
    f1_score = _f1_score
    label_binarize = _label_binarize
    precision_recall_curve = _precision_recall_curve
    precision_score = _precision_score
    CSIL, load_or_build_graph_store = load_stereo_model()

parser = argparse.ArgumentParser(
    description="ChiDeK-inspired CSIL for Task 1"
)
parser.add_argument("--epoches",type=int,default=80)
parser.add_argument("--batch_size",type=int,default=512)
parser.add_argument("--eval_batch_size",type=int,default=2048)
parser.add_argument("--weigh_decay",type=float,default=1e-4)
parser.add_argument("--lr",type=float,default=3e-4)
parser.add_argument(
    "--loss_mode",
    choices=["balanced_softmax", "weighted_ce", "ce"],
    default="balanced_softmax",
    help="Loss used throughout single-stage training.",
)
parser.add_argument(
    "--logit_adjust_tau",
    type=float,
    default=0.5,
    help="Class-frequency adjustment strength used by balanced_softmax.",
)
parser.add_argument(
    "--label_smoothing",
    type=float,
    default=0.0,
)
parser.add_argument(
    "--class_weight_power",
    type=float,
    default=1.0,
    help="Inverse-frequency exponent used only by weighted_ce.",
)
parser.add_argument(
    "--sampler_power",
    type=float,
    default=0.15,
    help="Mild class-aware sampling exponent used throughout training.",
)
parser.add_argument("--warmup_epochs", type=int, default=3)
parser.add_argument("--min_lr", type=float, default=1e-5)
parser.add_argument(
    "--infer_logit_adjust",
    choices=["tuned", "auto", "none"],
    default="tuned",
    help=(
        "Decision rule used at inference. Balanced Softmax trains on "
        "logits + tau*log_prior, so the deployed scorer keeps only "
        "(1-tau)(1-sampler_power)*log n_c of the class prior and "
        "systematically over-predicts rare classes. 'auto' restores the "
        "missing (1-tau) analytically; 'tuned' fits the coefficient on the "
        "validation split; 'none' reproduces the former behaviour."
    ),
)
parser.add_argument(
    "--val_fraction",
    type=float,
    default=0.1,
    help=(
        "Fraction held out of each training fold for checkpoint selection "
        "and inference calibration. 0 disables it and restores the former "
        "test-set model selection, which leaks the test fold."
    ),
)
parser.add_argument(
    "--eval_every",
    type=int,
    default=2,
    help="Validate every N epochs (the final epoch is always evaluated).",
)
parser.add_argument(
    "--chiral_edge_features",
    action="store_true",
    default=True,
    help=(
        "Add two signed edge channels carrying, for every message arriving "
        "at a chiral centre, the volume of the incoming direction in that "
        "centre's CIP frame. Every existing edge channel (RBF of a distance, "
        "bond type) is invariant under reflection, so without this the "
        "message passing cannot separate enantiomers at all and chirality "
        "reaches the readout only through per-atom scalars. Changes the "
        "graph cache key: the first run rebuilds conformers."
    ),
)
parser.add_argument(
    "--per_class_calibration",
    choices=["on", "off"],
    default="on",
    help=(
        "Refine the global prior coefficient into per-class logit offsets, "
        "fitted on half of validation and kept only if they also win on the "
        "other half. Rescues classes the argmax never selects despite usable "
        "ranking (17 of 73 in new_parent_new_parent at mean AUC 0.760)."
    ),
)
parser.add_argument(
    "--refit_full",
    action="store_true",
    default=True,
    help=(
        "After selecting the epoch count and calibration on validation, "
        "retrain from scratch on the FULL training fold for that many epochs "
        "and score the test fold with that model. Recovers the rows the "
        "validation holdout costs; roughly 1.5-2x the training time."
    ),
)
parser.add_argument(
    "--patience",
    type=int,
    default=8,
    help=(
        "Stop a fold after this many consecutive VALIDATION EVALUATIONS "
        "without a significant macro-F1 improvement. Counted in evaluations, "
        "not epochs, so the epoch budget is patience*eval_every. 0 disables "
        "early stopping and always runs the full --epoches."
    ),
)
parser.add_argument(
    "--min_delta",
    type=float,
    default=0.0,
    help=(
        "Validation macro-F1 gain that counts as an improvement for "
        "--patience. Checkpoint selection is unaffected and still keeps the "
        "single best evaluation."
    ),
)
parser.add_argument(
    "--deterministic",
    action="store_true",
    help=(
        "Force deterministic kernels and disable cuDNN. Reproducible but "
        "much slower; seeds alone are enough for development runs."
    ),
)
parser.add_argument(
    "--drug_table_chunk",
    type=int,
    default=256,
    help="Drugs encoded per chunk when caching the evaluation drug table.",
)
parser.add_argument(
    "--graph_store_device",
    choices=["auto", "cpu"],
    default="auto",
    help="Keep the concatenated molecular graph store on the training device.",
)

parser.add_argument("--neighbor_sample_size",choices=[4,6,10,16],type=int,default=6)
parser.add_argument("--event_num",type=int,default=None)

parser.add_argument("--n_drug",type=int,default=None)
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--dropout",type=float,default=0.1)
parser.add_argument("--embedding_num",type=int,choices=[64,96,128],default=128)
parser.add_argument("--atom_layers", type=int, default=3)
parser.add_argument("--motif_layers", type=int, default=2)
parser.add_argument("--attention_heads", type=int, default=4)
parser.add_argument("--coattention_dim", type=int, default=32)
parser.add_argument("--local_cutoff", type=float, default=4.5)
parser.add_argument("--max_spatial_neighbors", type=int, default=16)
parser.add_argument("--rbf_bins", type=int, default=16)
parser.add_argument("--max_3d_atoms", type=int, default=128)
parser.add_argument(
    "--num_conformers",
    type=int,
    default=5,
    help="Maximum ETKDG conformers generated and aggregated per drug.",
)
parser.add_argument(
    "--conformer_prune_rms",
    type=float,
    default=0.5,
    help=(
        "Heavy-atom RMS threshold (angstrom) for pruning near-duplicate "
        "conformers; negative values disable pruning."
    ),
)
parser.add_argument(
    "--max_stereo_isomers",
    type=int,
    default=4,
    help=(
        "Maximum enumerated stereoisomers used to represent racemic, partial, "
        "or unspecified structures as a molecular ensemble."
    ),
)
parser.add_argument(
    "--device",
    choices=["auto", "cpu", "cuda", "mps", "cuda:1", "cuda:0"],
    default="cpu",
)
parser.add_argument("--n_splits", type=int, default=5)
parser.add_argument(
    "--test_drug_fraction",
    type=float,
    default=0.30,
    help="Drug-level test fraction. The requested 7:3 split uses 0.30.",
)
parser.add_argument(
    "--data_dir",
    type=Path,
    default=DEFAULT_DATA_DIR,
    help="Directory containing final.csv, two_drugs.txt and dataset1-4.txt.",
)
parser.add_argument(
    "--stereo_audit",
    type=Path,
    default=None,
    help=(
        "drug_stereochemistry.csv used to identify XML-supported drugs with "
        "multiple fully assigned tetrahedral centres containing both R and S."
    ),
)
parser.add_argument(
    "--split_dir",
    type=Path,
    default=None,
    help="Directory for fold manifests and leakage-audit summaries.",
)
parser.add_argument(
    "--split_scenario",
    choices=sorted(FOUR_SCENARIO_SPLIT_FILENAMES) + ["legacy_multi_chiral"],
    default="known_known",
    help=(
        "Use one of the four predefined train/test scenarios. The latest "
        "394,475-row dataset defaults to known_known. Use "
        "legacy_multi_chiral only with the former dataset3 directory."
    ),
)
parser.add_argument(
    "--predefined_split_dir",
    type=Path,
    default=None,
    help=(
        "Directory containing the four scenario CSV manifests; defaults to "
        "data_dir/four_scenario_splits."
    ),
)
parser.add_argument(
    "--graph_cache",
    type=Path,
    default=None,
    help="Cached CSIL atom/motif tensors.",
)
parser.add_argument(
    "--force_rebuild_graph_cache",
    action="store_true",
    help="Ignore an existing molecular graph cache and rebuild it.",
)
parser.add_argument(
    "--swap_augmentation",
    action="store_true",
    help="Augment training DDI rows by swapping drug order.",
)
parser.add_argument(
    "--dry_run",
    action="store_true",
    help="Build and audit the five folds without building 3D graphs or training.",
)
parser.add_argument("--ablation_arm", choices=ARMS, default="full")
parser.add_argument("--result_dir", type=Path, default=SCRIPT_DIR / "results" / "ablation_855")
parser.add_argument("--prepare_graph_cache_only", action="store_true")
parser.add_argument("--export_pair_embeddings", action="store_true")
parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
parser.add_argument("--save_models", action="store_true")
parser.add_argument("--embedding_analysis_seed", type=int, default=0)
parser.add_argument("--embedding_max_per_class", type=int, default=50)
parser.add_argument("--embedding_max_total", type=int, default=5000)
parser.add_argument("--graph_seed", type=int, default=0)
parser.add_argument("--cpu_threads", type=int, default=4)
parser.add_argument("--no_chiral_edge_features", dest="chiral_edge_features", action="store_false")
parser.add_argument("--no_refit_full", dest="refit_full", action="store_false")
args = parser.parse_args()


def setup_seed():
    random.seed(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    np.random.seed(args.seed)
    if "torch" in globals():
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        if args.deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.enabled = False
        else:
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True


def resolve_device():
    if args.device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.device == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is not available")
    return torch.device(args.device)

def read_dataset(drug_name_id, num, data_dir):
    kg = defaultdict(list)
    tails = {}
    relations = {}
    filename = data_dir / ("dataset" + str(num) + ".txt")
    with open(filename, encoding="utf8") as reader:
        for line in reader:
            string= line.rstrip().split('//',2)
            if len(string) != 3:
                continue
            head=string[0]
            tail=string[1]
            relation=string[2]
            if head not in drug_name_id:
                continue
            if relation not in relations:
                relations[relation] = len(relations)
            if num==3:
                if tail not in drug_name_id:
                    continue
                kg[drug_name_id[head]].append((drug_name_id[tail], relations[relation]))
            else:
                if tail not in tails:
                    tails[tail] = len(tails)
                kg[drug_name_id[head]].append((tails[tail], relations[relation]))

    pad_relation = len(relations)
    relations["__PAD_RELATION__"] = pad_relation
    if num == 3:
        for drug_index in drug_name_id.values():
            if not kg[drug_index]:
                kg[drug_index].append((drug_index, pad_relation))
        return kg, len(drug_name_id), len(relations)

    pad_tail = len(tails)
    tails["__PAD_ENTITY__"] = pad_tail
    for drug_index in drug_name_id.values():
        if not kg[drug_index]:
            kg[drug_index].append((pad_tail, pad_relation))
    return kg,len(tails),len(relations)


def load_final_data(data_dir):
    ddi_path = data_dir / "final.csv"
    ddi = pd.read_csv(ddi_path).reset_index(drop=True)
    required = {"drugA", "drugB", "Map"}
    missing = required.difference(ddi.columns)
    if missing:
        raise ValueError("{} is missing columns: {}".format(ddi_path, sorted(missing)))
    labels = ddi["Map"].to_numpy(dtype=np.int64) - 1
    if "Maps" in ddi.columns and not np.array_equal(
        labels, ddi["Maps"].to_numpy(dtype=np.int64)
    ):
        raise ValueError("Map and Maps columns in {} are inconsistent".format(ddi_path))
    return ddi, labels


def load_core_multi_chiral_drugs(stereo_audit, ddi_drugs):
    
    audit = pd.read_csv(stereo_audit)
    required = {
        "drug_id",
        "structure_source",
        "tetrahedral_centers",
        "unassigned_tetrahedral_centers",
        "cip_signature",
    }
    missing = required.difference(audit.columns)
    if missing:
        raise ValueError("{} is missing columns: {}".format(stereo_audit, sorted(missing)))

    signature = audit["cip_signature"].fillna("").astype(str)
    mask = (
        audit["structure_source"].fillna("").eq("database513.xml")
        & (audit["tetrahedral_centers"] > 1)
        & (audit["unassigned_tetrahedral_centers"] == 0)
        & signature.str.contains(":R", regex=False)
        & signature.str.contains(":S", regex=False)
    )
    core = set(audit.loc[mask, "drug_id"]).intersection(ddi_drugs)
    if not core:
        raise ValueError("No XML-supported multi-centre mixed-R/S drugs were found")
    return core


def make_multi_chiral_test_folds(
    ddi,
    all_drugs,
    core_test_drugs,
    n_splits,
    test_drug_fraction,
    seed,
):
    
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if not 0.0 < test_drug_fraction < 1.0:
        raise ValueError("test_drug_fraction must be between 0 and 1")

    all_drugs = np.array(sorted(all_drugs), dtype=object)
    core_test_drugs = set(core_test_drugs)
    unknown_core = core_test_drugs.difference(all_drugs)
    if unknown_core:
        raise ValueError("Core test drugs absent from final.csv: {}".format(sorted(unknown_core)))

    test_drug_count = int(round(len(all_drugs) * test_drug_fraction))
    extra_per_fold = test_drug_count - len(core_test_drugs)
    if extra_per_fold < 0:
        raise ValueError(
            "Core test set ({}) already exceeds the requested test drug count ({})".format(
                len(core_test_drugs), test_drug_count
            )
        )

    drug_a = ddi["drugA"].to_numpy(dtype=object)
    drug_b = ddi["drugB"].to_numpy(dtype=object)
    core_row_mask = np.isin(drug_a, list(core_test_drugs)) | np.isin(
        drug_b, list(core_test_drugs)
    )
    labels = ddi["Map"].to_numpy(dtype=np.int64)
    baseline_labels = set(labels[~core_row_mask])
    baseline_train_label_types = len(baseline_labels)

    protected_train_drugs = set()
    protected_labels = set()
    for row_index in np.flatnonzero(~core_row_mask):
        label = int(labels[row_index])
        if label in protected_labels:
            continue
        protected_train_drugs.update(
            (drug_a[row_index], drug_b[row_index])
        )
        protected_labels.add(label)
        if protected_labels == baseline_labels:
            break

    ordinary = np.array(
        [
            drug
            for drug in all_drugs
            if drug not in core_test_drugs
            and drug not in protected_train_drugs
        ],
        dtype=object,
    )
    if extra_per_fold * n_splits > len(ordinary):
        raise ValueError(
            "Need {} disjoint ordinary test-drug slots but only {} are available".format(
                extra_per_fold * n_splits, len(ordinary)
            )
        )

    rng = np.random.default_rng(seed)
    ordinary = ordinary[rng.permutation(len(ordinary))]
    folds = []
    summaries = []
    drug_manifest = pd.DataFrame({"drug_id": all_drugs})
    drug_manifest["is_core_multi_chiral_test_drug"] = drug_manifest["drug_id"].isin(
        core_test_drugs
    ).astype(int)
    drug_manifest["is_protected_label_coverage_train_drug"] = drug_manifest[
        "drug_id"
    ].isin(protected_train_drugs).astype(int)
    ddi_manifest = ddi.copy()

    for fold in range(1, n_splits + 1):
        start = (fold - 1) * extra_per_fold
        stop = start + extra_per_fold
        extra_test_drugs = set(ordinary[start:stop])
        test_drugs = core_test_drugs.union(extra_test_drugs)
        train_drugs = set(all_drugs).difference(test_drugs)

        test_mask = np.isin(drug_a, list(test_drugs)) | np.isin(
            drug_b, list(test_drugs)
        )
        train_mask = ~test_mask
        train_idx = np.flatnonzero(train_mask)
        test_idx = np.flatnonzero(test_mask)
        train_label_types = int(np.unique(labels[train_idx]).size)
        test_label_types = int(np.unique(labels[test_idx]).size)

        train_record_drugs = set(drug_a[train_idx]).union(drug_b[train_idx])
        leaked = train_record_drugs.intersection(test_drugs)
        if leaked:
            raise RuntimeError(
                "Fold {} test-drug leakage into training: {}".format(
                    fold, sorted(leaked)
                )
            )
        missing_core = core_test_drugs.difference(test_drugs)
        if missing_core:
            raise RuntimeError(
                "Fold {} is missing core test drugs: {}".format(
                    fold, sorted(missing_core)
                )
            )

        role_column = "fold_{}_role".format(fold)
        drug_manifest[role_column] = np.where(
            drug_manifest["drug_id"].isin(test_drugs), "test", "train"
        )
        ddi_manifest[role_column] = np.where(test_mask, "test", "train")
        summaries.append(
            {
                "fold": fold,
                "all_drugs": len(all_drugs),
                "train_drugs": len(train_drugs),
                "test_drugs": len(test_drugs),
                "core_multi_chiral_test_drugs": len(core_test_drugs),
                "extra_test_drugs": len(extra_test_drugs),
                "protected_label_coverage_train_drugs": len(protected_train_drugs),
                "drug_train_fraction": len(train_drugs) / len(all_drugs),
                "drug_test_fraction": len(test_drugs) / len(all_drugs),
                "train_ddi_rows": len(train_idx),
                "test_ddi_rows": len(test_idx),
                "train_label_types": train_label_types,
                "test_label_types": test_label_types,
                "baseline_train_label_types_after_core_holdout": baseline_train_label_types,
                "additional_train_labels_lost": (
                    baseline_train_label_types
                    - train_label_types
                ),
                "test_drug_leakage": len(leaked),
            }
        )
        folds.append(
            {
                "fold": fold,
                "train_idx": train_idx,
                "test_idx": test_idx,
                "train_drugs": train_drugs,
                "test_drugs": test_drugs,
                "extra_test_drugs": extra_test_drugs,
            }
        )

    return folds, pd.DataFrame(summaries), drug_manifest, ddi_manifest


def save_split_audit(split_dir, summary, drug_manifest, ddi_manifest):
    split_dir.mkdir(parents=True, exist_ok=True)
    summary_path = split_dir / "task1_multi_chiral_5fold_summary.csv"
    drug_path = split_dir / "task1_multi_chiral_drug_manifest.csv"
    ddi_path = split_dir / "task1_multi_chiral_ddi_manifest.csv"
    summary.to_csv(summary_path, index=False)
    drug_manifest.to_csv(drug_path, index=False)
    ddi_manifest.to_csv(ddi_path, index=False)
    print(summary.to_string(index=False))
    print("fold summary:", summary_path)
    print("drug manifest:", drug_path)
    print("DDI manifest:", ddi_path)


def load_predefined_scenario_folds(
    ddi,
    split_dir,
    scenario,
    n_splits,
):
    
    manifest_path = split_dir / FOUR_SCENARIO_SPLIT_FILENAMES[scenario]
    manifest = pd.read_csv(manifest_path)
    required = {"source_row", "drugA", "drugB", "Map"}
    required.update(
        "fold_{}_role".format(fold)
        for fold in range(1, n_splits + 1)
    )
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(
            "{} is missing columns: {}".format(manifest_path, sorted(missing))
        )
    expected_rows = np.arange(len(ddi), dtype=np.int64)
    if len(manifest) != len(ddi) or not np.array_equal(
        manifest["source_row"].to_numpy(dtype=np.int64), expected_rows
    ):
        raise ValueError(
            "{} does not contain one ordered role row per final.csv row".format(
                manifest_path
            )
        )
    for column in ("drugA", "drugB"):
        if not np.array_equal(
            manifest[column].to_numpy(dtype=object),
            ddi[column].to_numpy(dtype=object),
        ):
            raise ValueError(
                "{} {} values do not match final.csv".format(
                    manifest_path, column
                )
            )
    if not np.array_equal(
        manifest["Map"].to_numpy(dtype=np.int64),
        ddi["Map"].to_numpy(dtype=np.int64),
    ):
        raise ValueError("{} Map labels do not match final.csv".format(manifest_path))

    labels = ddi["Map"].to_numpy(dtype=np.int64)
    drug_a = ddi["drugA"].to_numpy(dtype=object)
    drug_b = ddi["drugB"].to_numpy(dtype=object)
    folds = []
    summaries = []
    for fold in range(1, n_splits + 1):
        role_column = "fold_{}_role".format(fold)
        roles = manifest[role_column].fillna("").astype(str).to_numpy()
        invalid_roles = sorted(
            set(roles).difference({"train", "test", "excluded"})
        )
        if invalid_roles:
            raise ValueError(
                "{} contains invalid roles in {}: {}".format(
                    manifest_path, role_column, invalid_roles
                )
            )
        train_idx = np.flatnonzero(roles == "train")
        test_idx = np.flatnonzero(roles == "test")
        excluded_idx = np.flatnonzero(roles == "excluded")
        if not len(train_idx) or not len(test_idx):
            raise ValueError(
                "{} {} must contain both train and test rows".format(
                    manifest_path, role_column
                )
            )
        train_drugs = set(drug_a[train_idx]).union(drug_b[train_idx])
        test_drugs = set(drug_a[test_idx]).union(drug_b[test_idx])
        summaries.append(
            {
                "scenario": scenario,
                "fold": fold,
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
                "excluded_rows": len(excluded_idx),
                "train_drugs": len(train_drugs),
                "test_drugs": len(test_drugs),
                "train_label_types": int(np.unique(labels[train_idx]).size),
                "test_label_types": int(np.unique(labels[test_idx]).size),
            }
        )
        folds.append(
            {
                "fold": fold,
                "train_idx": train_idx,
                "test_idx": test_idx,
            }
        )
    summary = pd.DataFrame(summaries)
    print(summary.to_string(index=False))
    print("predefined split manifest:", manifest_path)
    return folds, summary, manifest


def prepare(mechanism, action):
    d_label = {}
    d_event = []
    new_label = []
    for i in range(len(mechanism)):
        d_event.append(mechanism[i] + " " + action[i])
    count = {}
    for i in d_event:
        if i in count:
            count[i] += 1
        else:
            count[i] = 1
    list1 = sorted(count.items(), key=lambda x: x[1], reverse=True)
    for i in range(len(list1)):
        d_label[list1[i][0]] = i
    for i in range(len(d_event)):
        new_label.append(d_label[d_event[i]])
    return new_label

def l2_re(parameter):
    reg=0
    for param in parameter:
        reg+=0.5*(param**2).sum()
    return reg


OVERALL_METRIC_NAMES = [
    "accuracy",
    "micro_aupr",
    "macro_aupr",
    "micro_auc",
    "macro_auc",
    "micro_f1",
    "macro_f1",
    "micro_precision",
    "macro_precision",
    "micro_recall",
    "macro_recall",
]

EACH_METRIC_NAMES = [
    "accuracy",
    "aupr",
    "auc",
    "f1",
    "precision",
    "recall",
]


def roc_aupr_score(y_true, y_score, average="macro"):
    def _binary_roc_aupr_score(y_true, y_score):
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_score)
        return auc(recall, precision)
    def _average_binary_score(binary_metric, y_true, y_score, average):  
        if average == "binary":
            return binary_metric(y_true, y_score)
        if average == "micro":
            y_true = y_true.ravel()
            y_score = y_score.ravel()
        if y_true.ndim == 1:
            y_true = y_true.reshape((-1, 1))
        if y_score.ndim == 1:
            y_score = y_score.reshape((-1, 1))
        n_classes = y_score.shape[1]
        score = np.zeros((n_classes,))
        for c in range(n_classes):
            y_true_c = y_true.take([c], axis=1).ravel()
            y_score_c = y_score.take([c], axis=1).ravel()
            score[c] = binary_metric(y_true_c, y_score_c)
        return np.average(score)
    return _average_binary_score(_binary_roc_aupr_score, y_true, y_score, average)

def evaluate(pred_type, pred_score, y_test, event_num):
    all_eval_type = 11
    result_all = np.zeros((all_eval_type, 1), dtype=float)
    each_eval_type = 6
    result_eve = np.zeros((event_num, each_eval_type), dtype=float)
    y_one_hot = label_binarize(y_test, classes=np.arange(event_num))
    pred_one_hot = label_binarize(pred_type,classes= np.arange(event_num))
    present_classes = np.flatnonzero(y_one_hot.sum(axis=0) > 0)
    present_true = y_one_hot[:, present_classes]
    present_score = pred_score[:, present_classes]
    result_all[0] = accuracy_score(y_test, pred_type)
    result_all[1] = roc_aupr_score(y_one_hot, pred_score, average='micro')
    result_all[2] = roc_aupr_score(present_true, present_score, average='macro')
    result_all[3] = roc_auc_score(y_one_hot, pred_score, average='micro')
    result_all[4] = roc_auc_score(present_true, present_score, average='macro')
    result_all[5] = f1_score(y_test, pred_type, average='micro')
    result_all[6] = f1_score(
        y_test, pred_type, labels=present_classes, average='macro',
        zero_division=0)
    result_all[7] = precision_score(y_test, pred_type, average='micro')
    result_all[8] = precision_score(
        y_test, pred_type, labels=present_classes, average='macro',
        zero_division=0)
    result_all[9] = recall_score(y_test, pred_type, average='micro')
    result_all[10] = recall_score(
        y_test, pred_type, labels=present_classes, average='macro',
        zero_division=0)
    for i in range(event_num):
        positives = int(y_one_hot[:, i].sum())
        negatives = len(y_test) - positives
        if positives == 0 or negatives == 0:
            result_eve[i, :] = np.nan
            continue
        result_eve[i, 0] = accuracy_score(y_one_hot.take([i], axis=1).ravel(), pred_one_hot.take([i], axis=1).ravel())
        result_eve[i, 1] = roc_aupr_score(y_one_hot.take([i], axis=1).ravel(), pred_score.take([i], axis=1).ravel(),
                                          average=None)
        result_eve[i, 2] = roc_auc_score(y_one_hot.take([i], axis=1).ravel(), pred_score.take([i], axis=1).ravel(),
                                         average=None)
        result_eve[i, 3] = f1_score(y_one_hot.take([i], axis=1).ravel(), pred_one_hot.take([i], axis=1).ravel(),
                                    average='binary')
        result_eve[i, 4] = precision_score(y_one_hot.take([i], axis=1).ravel(), pred_one_hot.take([i], axis=1).ravel(),
                                           average='binary')
        result_eve[i, 5] = recall_score(y_one_hot.take([i], axis=1).ravel(), pred_one_hot.take([i], axis=1).ravel(),
                                        average='binary')
    return [result_all, result_eve]


def save_result(filepath,result_type,result):
    with open(filepath+result_type +'task1'+'.csv', "w", newline='',encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        for i in result:
            writer.writerow(i)
    return 0


def summarize_fold_results(fold_results, allow_nan=False):
    
    values = np.asarray(fold_results, dtype=float)
    if values.ndim < 2:
        raise ValueError("fold_results must contain one result array per fold")
    if values.shape[0] == 1:
        if not allow_nan and not np.isfinite(values).all():
            raise ValueError("Overall fold metrics must all be finite")
        return values[0].copy(), np.full_like(values[0], np.nan)
    if values.shape[0] < 1:
        raise ValueError("At least one evaluated fold is required")
    if allow_nan:
        return np.nanmean(values, axis=0), np.nanstd(values, axis=0, ddof=1)
    if not np.isfinite(values).all():
        raise ValueError("Overall fold metrics must all be finite")
    return values.mean(axis=0), values.std(axis=0, ddof=1)

class LongTailedCrossEntropy:
    

    def __init__(
        self,
        labels,
        event_num,
        device,
        sampler_power=0.0,
    ):
        counts = np.bincount(
            np.asarray(labels, dtype=np.int64), minlength=event_num
        ).astype(np.float32)
        supported = counts > 0
        if not supported.any():
            raise ValueError("The training fold contains no labels")
        self.mode = args.loss_mode
        if self.mode not in {"balanced_softmax", "weighted_ce", "ce"}:
            raise ValueError("Unsupported loss mode: {}".format(self.mode))
        self.logit_adjust_tau = float(args.logit_adjust_tau)
        self.smoothing = float(args.label_smoothing)
        if not 0.0 <= self.smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        self.counts = torch.tensor(counts, dtype=torch.float32, device=device)
        self.supported = torch.tensor(
            supported, dtype=torch.bool, device=device
        )
        if not 0.0 <= float(sampler_power) <= 1.0:
            raise ValueError("sampler_power must be in [0, 1]")
        effective_counts = np.zeros(event_num, dtype=np.float32)
        effective_counts[supported] = np.power(
            counts[supported], 1.0 - float(sampler_power)
        )
        log_prior = np.zeros(event_num, dtype=np.float32)
        log_prior[supported] = np.log(
            effective_counts[supported] / effective_counts[supported].sum()
        )
        self.log_prior = torch.tensor(
            log_prior, dtype=torch.float32, device=device
        )
        weights = np.zeros(event_num, dtype=np.float32)
        weights[supported] = np.power(
            counts[supported], -float(args.class_weight_power)
        )
        weights[supported] /= weights[supported].mean()
        self.class_weights = torch.tensor(
            weights, dtype=torch.float32, device=device
        )
        self.sampler_power = float(sampler_power)
        if self.mode == "balanced_softmax":
            self.default_inference_delta = (
                1.0 / max(1.0 - self.sampler_power, 1e-6)
                - (1.0 - self.logit_adjust_tau)
            )
        else:
            self.default_inference_delta = 0.0
        self.inference_delta = (
            0.0 if args.infer_logit_adjust == "none"
            else self.default_inference_delta
        )
        self.inference_bias = (
            self.inference_delta * self.log_prior.detach().cpu().numpy()
        )

    def mask_logits(self, logits):
        return logits.masked_fill(~self.supported.unsqueeze(0), -1e4)

    def _smoothed_cross_entropy(self, logits, targets, sample_weights=None):
        log_probabilities = F.log_softmax(logits, dim=1)
        nll = -log_probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        smooth = -log_probabilities[:, self.supported].mean(dim=1)
        per_sample = (1.0 - self.smoothing) * nll + self.smoothing * smooth
        if sample_weights is None:
            return per_sample.mean()
        weighted = per_sample * sample_weights
        return weighted.sum() / sample_weights.sum().clamp_min(1e-12)

    def forward(self, logits, targets):
        masked_logits = self.mask_logits(logits)
        if self.mode == "balanced_softmax":
            adjusted_logits = (
                masked_logits
                + self.logit_adjust_tau * self.log_prior.unsqueeze(0)
            )
            return self._smoothed_cross_entropy(adjusted_logits, targets)
        if self.mode == "weighted_ce":
            return self._smoothed_cross_entropy(
                masked_logits,
                targets,
                self.class_weights[targets],
            )
        return self._smoothed_cross_entropy(masked_logits, targets)

    def __call__(self, logits, targets):
        return self.forward(logits, targets)


def _set_epoch_learning_rate(optimizer, epoch_index):
    warmup_epochs = max(int(args.warmup_epochs), 0)
    total_epochs = max(int(args.epoches), 1)
    if warmup_epochs and epoch_index < warmup_epochs:
        scale = float(epoch_index + 1) / float(warmup_epochs)
        learning_rate = args.lr * scale
    else:
        cosine_epochs = max(total_epochs - warmup_epochs, 1)
        progress = min(
            max((epoch_index - warmup_epochs) / cosine_epochs, 0.0), 1.0
        )
        learning_rate = args.min_lr + 0.5 * (args.lr - args.min_lr) * (
            1.0 + np.cos(np.pi * progress)
        )
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = float(learning_rate)
    return float(learning_rate)


def _collect_masked_logits(loader, net, loss_function, capture_embeddings=False):
    
    from embedding_io import collect_outputs
    return collect_outputs(loader, net, loss_function, args.drug_table_chunk, capture_embeddings)


def _metrics_from_logits(masked_logits, labels, loss_function, delta=None):
    
    labels = np.asarray(labels, dtype=np.int64)
    if delta is None:
        bias = torch.as_tensor(
            loss_function.inference_bias, dtype=masked_logits.dtype
        )
    else:
        bias = float(delta) * loss_function.log_prior.detach().cpu()
    logits = masked_logits
    if bool(torch.any(bias != 0)):
        logits = logits + bias.unsqueeze(0)
    predicted = logits.argmax(dim=1).numpy()

    label_tensor = torch.as_tensor(labels)
    supported = loss_function.supported.detach().cpu()
    batch_supported = supported[label_tensor]
    if bool(batch_supported.any()):
        loss = float(
            F.cross_entropy(
                logits[batch_supported],
                label_tensor[batch_supported],
                reduction="mean",
            )
        )
        accuracy = float(
            (predicted[batch_supported.numpy()] == labels[batch_supported.numpy()]).mean()
        )
        supported_examples = int(batch_supported.sum())
    else:
        loss, accuracy, supported_examples = float("inf"), 0.0, 0

    evaluable_labels = np.intersect1d(
        np.flatnonzero(supported.numpy()), np.unique(labels)
    )
    evaluable_rows = np.isin(labels, evaluable_labels)
    macro_f1 = f1_score(
        labels[evaluable_rows],
        predicted[evaluable_rows],
        labels=evaluable_labels,
        average="macro",
        zero_division=0,
    )
    histogram = np.bincount(predicted, minlength=args.event_num)
    return {
        "loss": loss,
        "accuracy": accuracy,
        "macro_f1": float(macro_f1),
        "predicted_classes": int((histogram > 0).sum()),
        "top_prediction_share": histogram.max() / max(len(labels), 1),
        "supported_examples": supported_examples,
    }


INFERENCE_DELTA_GRID = np.round(np.arange(-0.5, 1.51, 0.1), 3)
INFERENCE_DELTA_GRID[INFERENCE_DELTA_GRID == 0] = 0.0


def _fast_macro_f1(true_labels, predicted, evaluable):
    
    event_num = args.event_num
    true_positive = np.bincount(
        true_labels[true_labels == predicted], minlength=event_num
    ).astype(np.float64)
    predicted_count = np.bincount(predicted, minlength=event_num).astype(np.float64)
    actual_count = np.bincount(true_labels, minlength=event_num).astype(np.float64)
    tp = true_positive[evaluable]
    denominator = predicted_count[evaluable] + actual_count[evaluable]
    return float(np.mean(np.where(denominator > 0, 2.0 * tp / denominator, 0.0)))


PER_CLASS_BIAS_GRID = np.round(np.arange(-1.0, 3.01, 0.25), 3)


def _fit_per_class_bias(logits, labels, initial_bias, evaluable, passes=2):
    
    scores = logits + initial_bias[None, :]
    bias = initial_bias.copy()
    order = np.argsort(np.bincount(labels, minlength=args.event_num)[evaluable])
    visit = evaluable[order]
    best_score = _fast_macro_f1(labels, scores.argmax(1), evaluable)
    for _ in range(passes):
        improved_any = False
        for klass in visit:
            top2 = np.argpartition(scores, -2, axis=1)[:, -2:]
            top2_values = np.take_along_axis(scores, top2, axis=1)
            winner = np.argmax(top2_values, axis=1)
            top1_index = top2[np.arange(len(top2)), winner]
            top1_value = top2_values[np.arange(len(top2)), winner]
            runner_index = top2[np.arange(len(top2)), 1 - winner]
            runner_value = top2_values[np.arange(len(top2)), 1 - winner]
            is_current = top1_index == klass
            other_value = np.where(is_current, runner_value, top1_value)
            other_index = np.where(is_current, runner_index, top1_index)
            column = logits[:, klass]
            current = bias[klass]
            for candidate in PER_CLASS_BIAS_GRID + current:
                predicted = np.where(
                    column + candidate > other_value, klass, other_index
                )
                score = _fast_macro_f1(labels, predicted, evaluable)
                if score > best_score + 1e-9:
                    best_score = score
                    bias[klass] = candidate
                    improved_any = True
            if bias[klass] != current:
                scores[:, klass] = logits[:, klass] + bias[klass]
        if not improved_any:
            break
    return bias, best_score


def _frequency_bands(class_counts, band_count=5):
    
    positive = class_counts > 0
    bands = np.full(len(class_counts), -1, dtype=np.int64)
    if not positive.any():
        return bands, 0
    log_counts = np.log(np.maximum(class_counts[positive], 1.0))
    edges = np.quantile(log_counts, np.linspace(0, 1, band_count + 1)[1:-1])
    bands[positive] = np.searchsorted(edges, log_counts)
    return bands, band_count


BAND_BIAS_GRID = np.round(np.arange(-1.5, 3.01, 0.25), 3)


def _fit_band_bias(logits, labels, initial_bias, evaluable, bands, band_count):
    
    bias = initial_bias.copy()
    best = _fast_macro_f1(labels, (logits + bias[None, :]).argmax(1), evaluable)
    for _ in range(2):
        improved = False
        for band in range(band_count):
            members = bands == band
            if not members.any():
                continue
            current = float(bias[members][0]) - float(initial_bias[members][0])
            for step in BAND_BIAS_GRID:
                if step == current:
                    continue
                candidate = bias.copy()
                candidate[members] = initial_bias[members] + step
                score = _fast_macro_f1(
                    labels, (logits + candidate[None, :]).argmax(1), evaluable
                )
                if score > best + 1e-9:
                    best, bias, improved = score, candidate, True
        if not improved:
            break
    return bias, best


def _calibrate(logits, labels, loss_function, seed):
    
    labels = np.asarray(labels, dtype=np.int64)
    log_prior = loss_function.log_prior.detach().cpu().numpy()
    supported = loss_function.supported.detach().cpu().numpy()
    evaluable = np.intersect1d(np.flatnonzero(supported), np.unique(labels))
    raw = logits.numpy() if torch.is_tensor(logits) else np.asarray(logits)

    best_delta, best_score = 0.0, -1.0
    for delta in INFERENCE_DELTA_GRID:
        predicted = (raw + float(delta) * log_prior[None, :]).argmax(1)
        score = _fast_macro_f1(labels, predicted, evaluable)
        if score > best_score + 1e-9:
            best_score, best_delta = score, float(delta)
    global_bias = best_delta * log_prior

    if args.per_class_calibration == "off":
        return global_bias, best_delta, best_score, "global"

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(labels))
    half = len(labels) // 2
    a, b = permutation[:half], permutation[half:]
    if half < 4 * len(evaluable):
        return global_bias, best_delta, best_score, "global"

    class_counts = loss_function.counts.detach().cpu().numpy()
    bands, band_count = _frequency_bands(class_counts)
    evaluable_a = np.intersect1d(evaluable, np.unique(labels[a]))
    evaluable_b = np.intersect1d(evaluable, np.unique(labels[b]))

    banded_a, _ = _fit_band_bias(
        raw[a], labels[a], global_bias, evaluable_a, bands, band_count
    )
    per_class_a, _ = _fit_per_class_bias(
        raw[a], labels[a], global_bias, evaluable_a
    )

    def score_on_b(bias):
        return _fast_macro_f1(
            labels[b], (raw[b] + bias[None, :]).argmax(1), evaluable_b
        )

    candidates = [
        ("global", global_bias, score_on_b(global_bias)),
        ("banded", banded_a, score_on_b(banded_a)),
        ("per_class", per_class_a, score_on_b(per_class_a)),
    ]
    name, _, held_out = max(candidates, key=lambda item: item[2])
    print(
        "    calibration held-out half: {}".format(
            "  ".join("{}={:.4f}".format(n, v) for n, _, v in candidates)
        )
    )
    if name == "global":
        return global_bias, best_delta, best_score, "global"
    if name == "banded":
        final, final_score = _fit_band_bias(
            raw, labels, global_bias, evaluable, bands, band_count
        )
    else:
        final, final_score = _fit_per_class_bias(
            raw, labels, global_bias, evaluable
        )
    return final, best_delta, final_score, name


def make_validation_split(train_idx, pair_drugs, scenario, fraction, seed):
    
    if fraction <= 0.0:
        return train_idx, None
    rng = np.random.default_rng(seed)
    if scenario == "known_known":
        permutation = rng.permutation(len(train_idx))
        validation_size = int(round(len(train_idx) * fraction))
        if validation_size < 1:
            return train_idx, None
        return (
            train_idx[permutation[validation_size:]],
            train_idx[permutation[:validation_size]],
        )

    both_endpoints = scenario == "new_parent_new_parent"
    endpoints = pair_drugs[train_idx]
    train_drugs = np.unique(endpoints)

    def split_at(drug_fraction):
        size = int(round(len(train_drugs) * drug_fraction))
        if size < 1 or size >= len(train_drugs):
            return None, None, 0.0
        holdout = rng2.choice(train_drugs, size=size, replace=False)
        touched = np.isin(endpoints, holdout)
        if both_endpoints:
            is_validation = touched.all(axis=1)
            is_fit = ~touched.any(axis=1)
        else:
            is_validation = touched.any(axis=1)
            is_fit = ~is_validation
        return is_fit, is_validation, is_validation.mean()

    low, high, best = 0.0, 1.0, None
    for _ in range(24):
        middle = 0.5 * (low + high)
        rng2 = np.random.default_rng(seed)
        is_fit, is_validation, share = split_at(middle)
        if is_fit is None:
            low = middle
            continue
        best = (is_fit, is_validation, middle, share)
        if share < fraction:
            low = middle
        else:
            high = middle
    if best is None:
        return train_idx, None
    is_fit, is_validation, drug_fraction, share = best
    if not is_validation.any() or not is_fit.any():
        return train_idx, None
    print(
        "    validation drug_fraction={:.3f} -> {:.1%} of training rows"
        "{}".format(
            drug_fraction,
            share,
            " (mixed-endpoint rows dropped)" if both_endpoints else "",
        )
    )
    return train_idx[is_fit], train_idx[is_validation]


def _make_train_loader(
    train_x_tensor,
    train_y_tensor,
    class_counts,
    pin_memory,
    fold_number,
):
    

    generator = torch.Generator()
    generator.manual_seed(args.seed + 1000 * int(fold_number))
    dataset = TensorDataset(train_x_tensor, train_y_tensor)
    sampler_power = float(args.sampler_power)
    if sampler_power <= 0.0:
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            pin_memory=pin_memory,
        )

    sample_weights = np.power(
        class_counts[train_y_tensor.numpy()], -sampler_power
    )
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_y_tensor),
        replacement=True,
        generator=generator,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        pin_memory=pin_memory,
    )


def _describe_training(loss_function, class_counts):
    positive_counts = class_counts[class_counts > 0]
    print(
        "training_mode=single_stage loss_mode={} supported_labels={} "
        "train_support_min={} train_support_max={} sampler_power={} "
        "logit_adjust_tau={}".format(
            loss_function.mode,
            int((class_counts > 0).sum()),
            int(positive_counts.min()),
            int(positive_counts.max()),
            float(args.sampler_power),
            loss_function.logit_adjust_tau,
        )
    )


def train(
    train_x, train_y, test_x, test_y, net, device, fold_number,
    val_x=None, val_y=None, full_train_x=None, full_train_y=None,
    refit_net_factory=None, test_source_rows=None, checkpoint_context=None,
):
    train_x = np.asarray(train_x)
    train_y = np.asarray(train_y, dtype=np.int64)
    if args.swap_augmentation:
        train_x_original = train_x.copy()
        train_x_swapped = train_x[:, [1, 0]]
        train_x_total = torch.LongTensor(
            np.concatenate([train_x_original, train_x_swapped], axis=0)
        )
        train_y_total = np.concatenate([train_y, train_y])
    else:
        train_x_total = torch.LongTensor(train_x)
        train_y_total = train_y

    train_y_tensor = torch.LongTensor(train_y_total)
    test_x_tensor = torch.LongTensor(test_x)
    test_y_tensor = torch.LongTensor(test_y)
    pin_memory = device.type == "cuda"
    class_counts = np.bincount(train_y_total, minlength=args.event_num).astype(float)
    test_iter = DataLoader(
        TensorDataset(test_x_tensor, test_y_tensor),
        batch_size=args.eval_batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )
    has_validation = val_x is not None and len(val_x) > 0
    if has_validation:
        val_y = np.asarray(val_y, dtype=np.int64)
        selection_iter = DataLoader(
            TensorDataset(torch.LongTensor(val_x), torch.LongTensor(val_y)),
            batch_size=args.eval_batch_size,
            shuffle=False,
            pin_memory=pin_memory,
        )
        selection_labels = val_y
        selection_name = "val"
    else:
        selection_iter = test_iter
        selection_labels = np.asarray(test_y, dtype=np.int64)
        selection_name = "test(LEAKY)"

    train_iter = _make_train_loader(
        train_x_tensor=train_x_total,
        train_y_tensor=train_y_tensor,
        class_counts=class_counts,
        pin_memory=pin_memory,
        fold_number=fold_number,
    )
    train_loss_function = LongTailedCrossEntropy(
        train_y_total,
        args.event_num,
        device,
        sampler_power=args.sampler_power,
    )
    opti = torch.optim.Adam(
        net.parameters(),
        lr=args.lr,
        weight_decay=args.weigh_decay,
    )
    _describe_training(train_loss_function, class_counts)
    print(
        "train_rows={} val_rows={} test_rows={} selection={} "
        "inference_delta={:.3f} ({})".format(
            len(train_y_total),
            len(selection_labels) if has_validation else 0,
            len(test_y),
            selection_name,
            train_loss_function.inference_delta,
            args.infer_logit_adjust,
        )
    )

    selection_history = []
    best_state = None
    best_selection_f1 = -1.0
    best_selection_loss = float("inf")
    best_epoch = 0
    best_train_objective = float("nan")
    train_accuracy = float("nan")
    evaluate_every = max(int(args.eval_every), 1)
    patience = max(int(args.patience), 0)
    min_delta = max(float(args.min_delta), 0.0)
    evaluations_without_improvement = 0
    stopped_early = False

    for epoch in range(args.epoches):
        learning_rate = _set_epoch_learning_rate(opti, epoch)
        net.train()
        train_loss_sum = 0.0
        train_examples = 0
        train_correct = 0
        for pair_batch, label_batch in train_iter:
            pair_batch = pair_batch.to(device, non_blocking=pin_memory)
            label_batch = label_batch.to(device, non_blocking=pin_memory)
            opti.zero_grad(set_to_none=True)
            logits = net(pair_batch)
            loss = train_loss_function(logits, label_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            opti.step()

            batch_size = int(label_batch.size(0))
            train_loss_sum += float(loss.detach()) * batch_size
            train_examples += batch_size
            train_correct += int(
                (logits.detach().argmax(dim=1) == label_batch).sum()
            )

        train_objective = train_loss_sum / max(train_examples, 1)
        train_accuracy = train_correct / max(train_examples, 1)

        is_last_epoch = epoch + 1 == args.epoches
        if not (is_last_epoch or (epoch + 1) % evaluate_every == 0):
            print(
                "epoch {} lr={:.2e} train_objective={:.6f} "
                "train_acc={:.6f}".format(
                    epoch + 1, learning_rate, train_objective, train_accuracy
                )
            )
            continue

        selection_logits = _collect_masked_logits(
            selection_iter, net, train_loss_function
        )
        selection_metrics = _metrics_from_logits(
            selection_logits, selection_labels, train_loss_function
        )
        selection_history.append(selection_metrics["macro_f1"])

        significant = (
            selection_metrics["macro_f1"] > best_selection_f1 + min_delta
        )
        improved = (
            selection_metrics["macro_f1"] > best_selection_f1 + 1e-8
            or (
                abs(selection_metrics["macro_f1"] - best_selection_f1) <= 1e-8
                and selection_metrics["loss"] < best_selection_loss
            )
        )
        evaluations_without_improvement = (
            0 if significant else evaluations_without_improvement + 1
        )
        if improved:
            best_selection_f1 = selection_metrics["macro_f1"]
            best_selection_loss = selection_metrics["loss"]
            best_epoch = epoch + 1
            best_train_objective = train_objective
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in net.state_dict().items()
            }

        print(
            "epoch {} lr={:.2e} train_objective={:.6f} train_acc={:.6f} "
            "{}_loss={:.6f} {}_acc={:.6f} {}_macro_f1={:.6f} "
            "pred_classes={} top_pred_share={:.4f} best_epoch={}".format(
                epoch + 1,
                learning_rate,
                train_objective,
                train_accuracy,
                selection_name,
                selection_metrics["loss"],
                selection_name,
                selection_metrics["accuracy"],
                selection_name,
                selection_metrics["macro_f1"],
                selection_metrics["predicted_classes"],
                selection_metrics["top_prediction_share"],
                best_epoch,
            )
        )

        if patience and evaluations_without_improvement >= patience:
            stopped_early = True
            print(
                "fold {} early stop at epoch {}/{}: {} evaluations "
                "({} epochs) without a macro-F1 gain > {:.4g}; best_epoch={}. "
                "The cosine schedule was cut at lr={:.2e} instead of "
                "annealing to min_lr={:.2e}; lower --epoches to let it "
                "complete.".format(
                    fold_number,
                    epoch + 1,
                    args.epoches,
                    evaluations_without_improvement,
                    evaluations_without_improvement * evaluate_every,
                    min_delta,
                    best_epoch,
                    learning_rate,
                    args.min_lr,
                )
            )
            break

    epochs_run = epoch + 1
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    net.load_state_dict(best_state)
    net.to(device)

    if args.infer_logit_adjust != "none" and has_validation:
        validation_logits = _collect_masked_logits(
            selection_iter, net, train_loss_function
        )
        if args.infer_logit_adjust == "tuned":
            bias, delta, val_f1, rung = _calibrate(
                validation_logits, selection_labels, train_loss_function,
                seed=args.seed + 7919 * fold_number,
            )
            train_loss_function.inference_bias = bias
            train_loss_function.inference_delta = delta
            print(
                "fold {} calibration: global delta={:.2f} rung={} "
                "val macro_f1={:.6f} (analytic default={:.2f})".format(
                    fold_number, delta, rung, val_f1,
                    train_loss_function.default_inference_delta,
                )
            )
        else:
            print(
                "fold {} analytic calibration delta={:.3f}".format(
                    fold_number, train_loss_function.inference_delta
                )
            )

    if args.refit_full and has_validation and full_train_x is not None:
        refit_epochs = max(best_epoch, 1)
        print(
            "fold {} refit on full training fold: {} -> {} rows, "
            "{} epochs".format(
                fold_number, len(train_y_total), len(full_train_y), refit_epochs
            )
        )
        refit_seed = args.seed + 1000 * fold_number + 500000
        random.seed(refit_seed)
        np.random.seed(refit_seed)
        torch.manual_seed(refit_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(refit_seed)
        net = refit_net_factory()
        net.to(device)
        refit_x = torch.LongTensor(np.asarray(full_train_x))
        refit_y_raw = np.asarray(full_train_y, dtype=np.int64)
        if args.swap_augmentation:
            refit_x = torch.LongTensor(
                np.concatenate(
                    [np.asarray(full_train_x), np.asarray(full_train_x)[:, [1, 0]]],
                    axis=0,
                )
            )
            refit_y_raw = np.concatenate([refit_y_raw, refit_y_raw])
        refit_counts = np.bincount(
            refit_y_raw, minlength=args.event_num
        ).astype(float)
        refit_iter = _make_train_loader(
            train_x_tensor=refit_x,
            train_y_tensor=torch.LongTensor(refit_y_raw),
            class_counts=refit_counts,
            pin_memory=pin_memory,
            fold_number=fold_number,
        )
        refit_optimizer = torch.optim.Adam(
            net.parameters(), lr=args.lr, weight_decay=args.weigh_decay
        )
        refit_loss = LongTailedCrossEntropy(
            refit_y_raw, args.event_num, device,
            sampler_power=args.sampler_power,
        )
        refit_loss.inference_bias = train_loss_function.inference_bias
        refit_loss.inference_delta = train_loss_function.inference_delta
        for refit_epoch in range(refit_epochs):
            _set_epoch_learning_rate(refit_optimizer, refit_epoch)
            net.train()
            for pair_batch, label_batch in refit_iter:
                pair_batch = pair_batch.to(device, non_blocking=pin_memory)
                label_batch = label_batch.to(device, non_blocking=pin_memory)
                refit_optimizer.zero_grad(set_to_none=True)
                loss = refit_loss(net(pair_batch), label_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
                refit_optimizer.step()
        train_loss_function = refit_loss

    test_result = _collect_masked_logits(test_iter, net, train_loss_function, args.export_pair_embeddings)
    test_logits = test_result[0] if args.export_pair_embeddings else test_result
    test_metrics = _metrics_from_logits(
        test_logits, test_y, train_loss_function
    )
    inference_bias = torch.as_tensor(
        train_loss_function.inference_bias, dtype=test_logits.dtype
    )
    scored_logits = test_logits
    if bool(torch.any(inference_bias != 0)):
        scored_logits = test_logits + inference_bias.unsqueeze(0)
    test_probabilities = F.softmax(scored_logits, dim=1)
    fold_dir = args.result_dir / args.split_scenario / args.ablation_arm / ("fold_" + str(fold_number))
    fold_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fold_dir / "test_predictions.npz", pair_indices=np.asarray(test_x),
        labels=np.asarray(test_y), masked_raw_logits=test_logits.numpy(),
        probabilities=test_probabilities.numpy(), inference_bias=inference_bias.numpy())
    pd.DataFrame({"validation_macro_f1": selection_history}).to_csv(fold_dir / "selection_history.csv", index=False)
    if args.save_models:
        from checkpoint_io import save_final_model
        save_final_model(fold_dir, net, checkpoint_context,
            supported_classes=train_loss_function.supported,
            inference_bias=inference_bias, class_counts=train_loss_function.counts,
            metadata=dict(scenario=args.split_scenario, arm=args.ablation_arm, fold=fold_number,
                seed=args.seed, refitted=bool(args.refit_full and has_validation and full_train_x is not None),
                best_epoch=best_epoch, epochs_run=epochs_run))
    if args.export_pair_embeddings:
        from embedding_io import save_test_embeddings
        if test_source_rows is None:
            raise ValueError("Embedding export requires final.csv row identities")
        save_test_embeddings(fold_dir, test_result[1].numpy(), test_y, test_source_rows,
            test_x, net.graph_store.drug_ids, train_loss_function.supported.detach().cpu().numpy(),
            np.bincount(np.asarray(full_train_y), minlength=args.event_num),
            metadata=dict(scenario=args.split_scenario, arm=args.ablation_arm, fold=fold_number,
                seed=args.seed, refitted=bool(args.refit_full and has_validation and full_train_x is not None),
                best_epoch=best_epoch, epochs_run=epochs_run, weights_saved=args.save_models,
                model_file="model.pt" if args.save_models else None),
            seed=args.embedding_analysis_seed + fold_number,
            max_per_class=args.embedding_max_per_class, max_total=args.embedding_max_total)

    print(
        "best_epoch={} epochs_run={}{} test_loss={:.6f} test_acc={:.6f} "
        "test_macro_f1={:.6f} test_pred_classes={} "
        "test_top_pred_share={:.4f}".format(
            best_epoch,
            epochs_run,
            " (early stop)" if stopped_early else "",
            test_metrics["loss"],
            test_metrics["accuracy"],
            test_metrics["macro_f1"],
            test_metrics["predicted_classes"],
            test_metrics["top_prediction_share"],
        )
    )

    return (
        test_metrics["loss"],
        test_metrics["accuracy"],
        best_train_objective,
        train_accuracy,
        selection_history,
        test_probabilities,
    )



def main():
    if len(args.folds) != len(set(args.folds)):
        raise ValueError("folds must be unique")
    args.folds = sorted(args.folds)
    if args.embedding_analysis_seed < 0 or args.embedding_max_per_class < 2 or args.embedding_max_total < 4:
        raise ValueError("Embedding analysis requires nonnegative seed, per-class limit >= 2 and total limit >= 4")
    if args.batch_size < 1 or args.cpu_threads < 1:
        raise ValueError("batch_size and cpu_threads must be positive")
    if args.val_fraction <= 0:
        raise ValueError("Ablation runs require a validation split; test-based model selection is forbidden")
    if args.n_splits != 5:
        raise ValueError("The split manifest must contain five folds; select evaluated folds with --folds")
    if args.split_scenario == "legacy_multi_chiral" and not np.isclose(
        args.test_drug_fraction, 0.30
    ):
        raise ValueError("The requested drug-level 7:3 split requires 0.30")
    if not 0.0 <= args.sampler_power <= 1.0:
        raise ValueError("sampler_power must be in [0, 1]")
    if args.logit_adjust_tau < 0.0:
        raise ValueError("logit_adjust_tau must be non-negative")
    if not 0.0 <= args.val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    if args.eval_every < 1:
        raise ValueError("eval_every must be at least 1")
    if args.drug_table_chunk < 1:
        raise ValueError("drug_table_chunk must be at least 1")
    if args.patience < 0:
        raise ValueError("patience must be non-negative")
    if args.min_delta < 0.0:
        raise ValueError("min_delta must be non-negative")
    if args.refit_full and args.val_fraction <= 0.0:
        raise ValueError("refit_full requires a validation split")
    if args.lr <= 0.0 or args.min_lr <= 0.0 or args.min_lr > args.lr:
        raise ValueError("Require 0 < min_lr <= lr")
    if args.num_conformers < 1:
        raise ValueError("num_conformers must be at least 1")
    if args.max_stereo_isomers < 1:
        raise ValueError("max_stereo_isomers must be at least 1")

    if args.stereo_audit is None:
        args.stereo_audit = (
            args.data_dir / "chiral_dataset" / "drug_stereochemistry.csv"
        )
    if args.split_dir is None:
        args.split_dir = args.data_dir / "multi_chiral_drug_splits"
    if args.predefined_split_dir is None:
        args.predefined_split_dir = args.data_dir / "four_scenario_splits"
    if args.graph_cache is None:
        from ablation_config import graph_mode
        key = dict(mode=graph_mode(args.ablation_arm), graph_seed=args.graph_seed,
                   num_conformers=args.num_conformers, max_stereo_isomers=args.max_stereo_isomers,
                   edges=args.chiral_edge_features, cutoff=args.local_cutoff,
                   neighbors=args.max_spatial_neighbors, bins=args.rbf_bins,
                   max_atoms=args.max_3d_atoms, prune=args.conformer_prune_rms)
        token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
        args.graph_cache = args.result_dir / "_graph_cache" / (token + ".pt")
    if args.embedding_num % args.attention_heads != 0:
        raise ValueError("embedding_num must be divisible by attention_heads")

    ddi, new_label = load_final_data(args.data_dir)
    all_drugs = set(ddi["drugA"]).union(ddi["drugB"])

    drug_file = args.data_dir / "two_drugs.txt"
    with drug_file.open(encoding="utf-8") as handle:
        drug_ids = [line.strip() for line in handle if line.strip()]
    if len(drug_ids) != len(set(drug_ids)):
        raise ValueError("Duplicate DrugBank IDs in {}".format(drug_file))
    if set(drug_ids) != all_drugs:
        missing = sorted(all_drugs.difference(drug_ids))
        extra = sorted(set(drug_ids).difference(all_drugs))
        raise ValueError(
            "{} does not match final.csv; missing={}, extra={}".format(
                drug_file, missing, extra
            )
        )

    dict1 = {drug_id: index for index, drug_id in enumerate(drug_ids)}
    args.n_drug = len(dict1)
    drug_name = list(range(args.n_drug))
    x_datasets = np.column_stack(
        (
            ddi["drugA"].map(dict1).to_numpy(dtype=np.int64),
            ddi["drugB"].map(dict1).to_numpy(dtype=np.int64),
        )
    )

    inferred_events = int(new_label.max()) + 1
    if args.event_num is None:
        args.event_num = inferred_events
    elif args.event_num < inferred_events:
        raise ValueError(
            "event_num={} is smaller than {} labels in final.csv".format(
                args.event_num, inferred_events
            )
        )

    if args.split_scenario != "legacy_multi_chiral":
        folds, split_summary, ddi_manifest = load_predefined_scenario_folds(
            ddi=ddi,
            split_dir=args.predefined_split_dir,
            scenario=args.split_scenario,
            n_splits=args.n_splits,
        )
        print(
            "DDI rows={}, drugs={}, split scenario={}, event types={}".format(
                len(ddi), args.n_drug, args.split_scenario, args.event_num
            )
        )
    else:
        core_test_drugs = load_core_multi_chiral_drugs(
            args.stereo_audit, all_drugs
        )
        folds, split_summary, drug_manifest, ddi_manifest = (
            make_multi_chiral_test_folds(
                ddi=ddi,
                all_drugs=all_drugs,
                core_test_drugs=core_test_drugs,
                n_splits=args.n_splits,
                test_drug_fraction=args.test_drug_fraction,
                seed=args.seed,
            )
        )
        save_split_audit(
            args.split_dir, split_summary, drug_manifest, ddi_manifest
        )
        print(
            "DDI rows={}, drugs={}, core multi-chiral test drugs={}, "
            "event types={}".format(
                len(ddi), args.n_drug, len(core_test_drugs), args.event_num
            )
        )
    folds = [spec for spec in folds if int(spec["fold"]) in args.folds]
    if {int(spec["fold"]) for spec in folds} != set(args.folds):
        raise ValueError("Selected folds are absent from the original split manifest")
    print("Selected existing folds:", args.folds)
    if args.dry_run:
        return

    load_training_dependencies()
    setup_seed()
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device()
    print("training device:", device)
    graph_store = load_or_build_graph_store(
        stereo_csv=args.stereo_audit,
        drug_ids=drug_ids,
        cache_path=args.graph_cache,
        force_rebuild=args.force_rebuild_graph_cache,
        seed=args.graph_seed,
        local_cutoff=args.local_cutoff,
        max_spatial_neighbors=args.max_spatial_neighbors,
        rbf_bins=args.rbf_bins,
        max_3d_atoms=args.max_3d_atoms,
        num_conformers=args.num_conformers,
        conformer_prune_rms=args.conformer_prune_rms,
        max_stereo_isomers=args.max_stereo_isomers,
        chiral_edge_features=args.chiral_edge_features,
        ablation_arm=args.ablation_arm,
    )
    from ablation_graphs import describe_store
    if args.prepare_graph_cache_only:
        return
    result_dir = args.result_dir / args.split_scenario / args.ablation_arm
    result_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["resolved_ablation"] = arm_settings(args.ablation_arm)
    config["fold_seed_rule"] = "seed + 1000 * fold; refit seed + 1000 * fold + 500000"
    config["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (SCRIPT_DIR / name for name in ("MKG-FENN-task1.py", "modeltask1 2.py", "module_ablation_model.py", "ablation_graphs.py", "ablation_config.py", "original_model.py", "embedding_io.py", "checkpoint_io.py"))}
    config["graph_metadata"] = graph_store.metadata
    config["save_models"] = args.save_models
    (result_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (result_dir / "ensemble_audit.json").write_text(json.dumps(describe_store(graph_store), indent=2), encoding="utf-8")
    (result_dir / "drug_ids.json").write_text(json.dumps(drug_ids), encoding="utf-8")
    store_device = device if args.graph_store_device == "auto" else torch.device("cpu")
    try:
        graph_store.prepare_device_cache(store_device)
    except (RuntimeError, MemoryError) as error:
        print("graph store cache on {} failed ({}); using cpu".format(
            store_device, error))
        graph_store.prepare_device_cache(torch.device("cpu"))
    print("graph store cached on {}: {:.2f} GB".format(
        graph_store._cache_device, graph_store.cache_bytes() / 1e9))
    checkpoint_context = None
    if args.save_models:
        from checkpoint_io import checkpoint_context_from_args
        checkpoint_context = checkpoint_context_from_args(args, graph_store, config)
    train_sum, test_sum = 0, 0
    fold_overall_results = []
    fold_each_results = []
    fold_metric_records = []

    for i, fold_spec in enumerate(folds, start=1):
        fold_number = int(fold_spec.get("fold", i))
        train_idx = fold_spec["train_idx"]
        test_idx = fold_spec["test_idx"]
        def build_network():
            return CSIL(
                graph_store=graph_store,
                event_num=args.event_num,
                hidden_dim=args.embedding_num,
                atom_layers=args.atom_layers,
                motif_layers=args.motif_layers,
                heads=args.attention_heads,
                coattention_dim=args.coattention_dim,
                dropout=args.dropout,
                ablation_arm=args.ablation_arm,
            )

        fold_seed = args.seed + 1000 * fold_number
        random.seed(fold_seed)
        np.random.seed(fold_seed)
        torch.manual_seed(fold_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fold_seed)
        net = build_network().to(device)
        parameter_count = sum(
            parameter.numel() for parameter in net.parameters()
            if parameter.requires_grad
        )
        print(
            "fold {} CSIL trainable parameters: {:,}".format(
                fold_number, parameter_count
            )
        )
        config["trainable_parameters"] = parameter_count
        (result_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        fit_idx, validation_idx = make_validation_split(
            train_idx=train_idx,
            pair_drugs=x_datasets,
            scenario=args.split_scenario,
            fraction=args.val_fraction,
            seed=args.seed + fold_number,
        )
        train_x = x_datasets[fit_idx]
        train_y = new_label[fit_idx]
        if validation_idx is None:
            val_x = val_y = None
            print(
                "fold {} WARNING: no validation split; checkpoint selection "
                "falls back to the test fold".format(fold_number)
            )
        else:
            val_x = x_datasets[validation_idx]
            val_y = new_label[validation_idx]
            print(
                "fold {} validation holdout: {} rows ({:.1%} of the training "
                "fold), {} label types".format(
                    fold_number,
                    len(validation_idx),
                    len(validation_idx) / max(len(train_idx), 1),
                    int(np.unique(val_y).size),
                )
            )
        fold_dir = result_dir / ("fold_" + str(fold_number))
        fold_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fold_dir / "split_indices.npz", train_idx=train_idx, fit_idx=fit_idx,
                            validation_idx=np.asarray([] if validation_idx is None else validation_idx, dtype=np.int64),
                            test_idx=test_idx)
        test_x = x_datasets[test_idx]
        test_y = new_label[test_idx]
        missing_train_labels = sorted(
            set(range(args.event_num)).difference(np.unique(train_y))
        )
        if missing_train_labels:
            print(
                "fold {} labels without training examples (0-based): {}".format(
                    fold_number, missing_train_labels
                )
            )
        test_loss, test_acc, train_loss, train_acc, test_history,test_output = train(
            train_x, train_y, test_x, test_y, net, device, fold_number,
            val_x=val_x, val_y=val_y,
            full_train_x=x_datasets[train_idx],
            full_train_y=new_label[train_idx],
            refit_net_factory=build_network,
            test_source_rows=test_idx,
            checkpoint_context=checkpoint_context,
        )
        train_sum += train_acc
        test_sum += test_acc
        pred_type = torch.argmax(test_output, dim=1).numpy()
        fold_result_all, fold_result_eve = evaluate(
            pred_type,
            test_output.numpy(),
            test_y,
            args.event_num,
        )
        fold_overall = fold_result_all[:, 0]
        fold_overall_results.append(fold_overall)
        fold_each_results.append(fold_result_eve)

        train_labels = np.unique(new_label[train_idx] if args.refit_full else train_y)
        supported_test_mask = np.isin(test_y, train_labels)
        summary_row = split_summary.loc[
            split_summary["fold"].astype(int) == fold_number
        ].iloc[0]
        fold_record = {
            "scenario": args.split_scenario,
            "fold": fold_number,
            "train_rows": int(len(train_idx) if args.refit_full else len(train_y)),
            "fit_rows": int(len(train_y)),
            "full_train_rows": int(len(train_idx)),
            "test_rows": int(len(test_y)),
            "excluded_rows": int(summary_row.get("excluded_rows", 0)),
            "supported_test_rows": int(supported_test_mask.sum()),
            "unsupported_test_rows": int((~supported_test_mask).sum()),
            "event_num": int(args.event_num),
        }
        fold_record.update(
            {
                metric_name: float(metric_value)
                for metric_name, metric_value in zip(
                    OVERALL_METRIC_NAMES,
                    fold_overall,
                )
            }
        )
        fold_metric_records.append(fold_record)
        print('fold %d, test_loss_supported %f, test_acc_supported %f, train_loss %f, train_acc %f' % (
            fold_number, test_loss, test_acc, train_loss, train_acc))
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result_all_mean, result_all_std = summarize_fold_results(
        fold_overall_results
    )
    result_each_mean, result_each_std = summarize_fold_results(
        fold_each_results,
        allow_nan=True,
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    save_result(
        str(result_dir) + os.sep,
        "all",
        result_all_mean.reshape(-1, 1),
    )
    save_result(
        str(result_dir) + os.sep,
        "std",
        result_all_std.reshape(-1, 1),
    )
    save_result(str(result_dir) + os.sep, "each", result_each_mean)
    save_result(str(result_dir) + os.sep, "eachstd", result_each_std)

    fold_metrics = pd.DataFrame(fold_metric_records).sort_values("fold")
    fold_metrics.to_csv(result_dir / "foldtask1.csv", index=False)
    pd.DataFrame(
        {
            "metric": OVERALL_METRIC_NAMES,
            "mean": result_all_mean,
            "std": result_all_std,
        }
    ).to_csv(result_dir / "summarytask1.csv", index=False)
    each_summary = pd.DataFrame(
        {
            "class_index": np.arange(args.event_num, dtype=int),
            "map_label": np.arange(1, args.event_num + 1, dtype=int),
        }
    )
    for metric_index, metric_name in enumerate(EACH_METRIC_NAMES):
        each_summary[metric_name + "_mean"] = result_each_mean[:, metric_index]
        each_summary[metric_name + "_std"] = result_each_std[:, metric_index]
    each_summary.to_csv(result_dir / "eachsummarytask1.csv", index=False)

    print("Single-fold metrics (SD unavailable):" if len(folds) == 1 else "Selected-fold metric summary (mean ± sample std):")
    for metric_name, metric_mean, metric_std in zip(
        OVERALL_METRIC_NAMES,
        result_all_mean,
        result_all_std,
    ):
        if len(folds) == 1:
            print("{}: {:.6f} (fold {}; SD unavailable)".format(metric_name, metric_mean, args.folds[0]))
        else:
            print("{}: {:.6f} ± {:.6f}".format(metric_name, metric_mean, metric_std))
    print('%d-fold evaluation: avg train acc %f, avg supported-label test acc %f' % (
        len(folds),
        train_sum / len(folds),
        test_sum / len(folds),
    ))
    return

if __name__ == '__main__':
    setup_seed()
    main()
