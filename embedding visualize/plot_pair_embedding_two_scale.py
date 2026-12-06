#!/usr/bin/env python3

import argparse
import colorsys
import csv
import inspect
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score


TASKS = (
    "known_known", "known_parent_new_isomer", "known_drug_new_parent",
    "new_parent_new_parent",
)
ARMS = ("atom_only", "atom_motif", "atom_chiral", "atom_motif_chiral", "full")
HEADINGS = ("Atom", "Atom + motif", "Atom + chiral", "Atom + motif + chiral", "CSIL")
VIEWS = ("focus", "global")
GOLDEN = 0.6180339887498949
CANVAS_COLOR = "#FFFFFF"
PANEL_COLOR = "#F3F6FA"
FONT_SIZES = dict(base=14, column_title=16, panel_letter=20,
                  metric=15, focus_legend=14, global_legend=12.2)
FIGURE_STYLE = dict(font="Times New Roman", metric_box="lower right, white, alpha 0.8",
    focus_legend="class numbers", global_legend="full figure width, Label numbers, close to panel b",
    panel_aspect="square", canvas_background=CANVAS_COLOR,
    panel_background=PANEL_COLOR, font_sizes_pt=FONT_SIZES, global_legend_columns=12,
    top_title=False, in_figure_footnote=False)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": FONT_SIZES["base"],
    "axes.linewidth": 0.55,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.facecolor": CANVAS_COLOR,
})


def color_for_label(label):
    
    hue = ((int(label) + 1) * GOLDEN) % 1.0
    saturation = (0.70, 0.83, 0.59)[int(label) % 3]
    value = (0.79, 0.91)[(int(label) // 3) % 2]
    return colorsys.hsv_to_rgb(hue, saturation, value)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_reference(root, task, args):
    path = root / task / ARMS[0] / "fold_1" / "pair_embeddings.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        labels = data["labels"].astype(np.int64)
        source_rows = data["source_rows"].astype(np.int64)
        pairs = data["pair_indices"].astype(np.int64)
        drug_ids = data["drug_ids"].astype(str)
    if not (len(labels) == len(source_rows) == len(pairs)) or len(np.unique(source_rows)) != len(labels):
        raise ValueError(task + ": reference labels, pairs or source rows are invalid")
    counts = np.bincount(labels)
    eligible = np.flatnonzero(counts >= args.focus_pairs)
    if len(eligible) < args.focus_classes:
        raise ValueError(task + ": too few test classes with enough focus pairs")
    rng = np.random.default_rng(np.random.SeedSequence([args.sample_seed, TASKS.index(task), 100]))
    focus_labels = np.sort(rng.choice(eligible, size=args.focus_classes, replace=False))
    focus = []
    for label in focus_labels:
        positions = np.flatnonzero(labels == label)
        chosen = rng.choice(positions, size=args.focus_pairs, replace=False)
        focus.extend(chosen.tolist())
    focus = np.asarray(focus, dtype=np.int64)
    focus = focus[np.argsort(source_rows[focus], kind="stable")]

    rng = np.random.default_rng(np.random.SeedSequence([args.sample_seed, TASKS.index(task), 200]))
    global_indices = []
    for label in np.flatnonzero(counts):
        positions = np.flatnonzero(labels == label)
        chosen = rng.choice(positions, size=min(args.global_pairs, len(positions)), replace=False)
        global_indices.extend(chosen.tolist())
    global_indices = np.asarray(global_indices, dtype=np.int64)
    global_indices = global_indices[np.argsort(source_rows[global_indices], kind="stable")]
    return dict(labels=labels, source_rows=source_rows, pairs=pairs, drug_ids=drug_ids,
                focus_labels=focus_labels, indices={"focus": focus, "global": global_indices},
                test_class_counts=counts)


def load_model_samples(root, task, arm, reference, selections):
    folder = root / task / arm / "fold_1"
    with np.load(folder / "pair_embeddings.npz", allow_pickle=False) as data:
        for key, expected in (("labels", reference["labels"]),
                              ("source_rows", reference["source_rows"]),
                              ("pair_indices", reference["pairs"]),
                              ("drug_ids", reference["drug_ids"])):
            if not np.array_equal(data[key], expected):
                raise ValueError("Test rows differ: {} / {} / {}".format(task, arm, key))
        if data["embedding"].shape[1] != 256:
            raise ValueError("Expected 256-dimensional classifier-input embedding")
        embeddings = {view: np.asarray(data["embedding"][index], dtype=np.float64)
                      for view, index in selections.items()}
    return embeddings


def normalized(embedding):
    if not np.isfinite(embedding).all():
        raise ValueError("Embedding contains non-finite values")
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    return embedding / np.maximum(norm, 1e-12)


def make_projection(embedding, seed, iterations):
    x = normalized(embedding)
    if len(x) < 6:
        raise ValueError("t-SNE needs at least six selected pairs")
    if np.var(x, axis=0).sum() < 1e-20:
        return np.zeros((len(x), 2)), {"degenerate": True}
    dimensions = min(50, x.shape[1], len(x) - 1)
    pca = PCA(n_components=dimensions,
              svd_solver="full" if len(x) < 100 else "randomized", random_state=seed)
    scores = pca.fit_transform(x)
    perplexity = min(30.0, (len(x) - 1) / 3.0)
    options = dict(n_components=2, perplexity=perplexity, random_state=seed,
                   init="pca", learning_rate="auto", method="barnes_hut",
                   metric="euclidean", early_exaggeration=12.0)
    options["max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"] = iterations
    model = TSNE(**options)
    coordinates = model.fit_transform(scores)
    if not np.isfinite(coordinates).all():
        raise ValueError("t-SNE produced non-finite coordinates")
    return coordinates, dict(degenerate=False, pca_components=dimensions,
                             perplexity=perplexity, iterations=iterations,
                             kl_divergence=float(model.kl_divergence_))


def metrics(embedding, labels):
    x = normalized(embedding)
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    eligible = classes[counts >= 2]
    valid = np.isin(labels, eligible)
    silhouette = None
    if len(eligible) >= 2 and len(eligible) < int(valid.sum()):
        silhouette = float(silhouette_score(x[valid], labels[valid], metric="euclidean"))
    return dict(silhouette_256d=silhouette,
                silhouette_pairs=int(valid.sum()), singleton_classes=int((counts == 1).sum()))


def draw_task(task, records, reference, output):
    width_in, height_in = 11.8, 7.1
    panel_in, gap_in = 2.026, .28
    row_bottom_in = (4.62, 1.76)
    fig = plt.figure(figsize=(width_in, height_in), dpi=150)
    axes = np.empty((2, len(ARMS)), dtype=object)
    for row, bottom_in in enumerate(row_bottom_in):
        for col in range(len(ARMS)):
            left_in = .45 + col * (panel_in + gap_in)
            axes[row, col] = fig.add_axes((left_in / width_in, bottom_in / height_in,
                                          panel_in / width_in, panel_in / height_in))
    fig.patch.set_facecolor(CANVAS_COLOR)
    for col, title in enumerate(HEADINGS):
        axes[0, col].set_title(title, fontsize=FONT_SIZES["column_title"], fontweight="bold", pad=8)
    fig.text(.007, .936, "a", fontsize=FONT_SIZES["panel_letter"], weight="bold")
    fig.text(.007, .533, "b", fontsize=FONT_SIZES["panel_letter"], weight="bold")
    for row, view in enumerate(VIEWS):
        indices = reference["indices"][view]
        y = reference["labels"][indices]
        for col, arm in enumerate(ARMS):
            record = records[(view, arm)]
            ax = axes[row, col]
            ax.set_box_aspect(1)
            ax.set_facecolor(PANEL_COLOR)
            coords = record["coordinates"]
            for label in np.unique(y):
                positions = y == label
                ax.scatter(coords[positions, 0], coords[positions, 1],
                           s=16 if view == "focus" else 5,
                           color=color_for_label(label), marker="o", alpha=.86,
                           edgecolors="none", rasterized=False)
            m = record["metrics"]
            value = "NA" if m["silhouette_256d"] is None else "{:.4f}".format(m["silhouette_256d"])
            ax.text(.985, .025, "Silhouette: {}".format(value),
                    transform=ax.transAxes, va="bottom", ha="right", fontsize=FONT_SIZES["metric"],
                    bbox=dict(boxstyle="round,pad=.23", fc="white", ec="none", alpha=.8))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(True, color="#EBEDF0", linewidth=.4, zorder=0)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_color("#AEB4BA")
                spine.set_linewidth(.55)
            ax.margins(.08)
    top_labels = reference["focus_labels"]
    handles = [Line2D([], [], marker="s", linestyle="", markersize=6,
                      color=color_for_label(label), label=str(label + 1))
               for label in top_labels]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.50, .562),
               ncol=len(handles), fontsize=FONT_SIZES["focus_legend"], columnspacing=1.6, frameon=False)
    global_labels = np.unique(reference["labels"][reference["indices"]["global"]])
    handles = [Line2D([], [], marker="s", linestyle="", markersize=5,
                      color=color_for_label(label), label="Label {}".format(label + 1))
               for label in global_labels]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.035, .025, .93, .19),
               mode="expand", ncol=12, fontsize=FONT_SIZES["global_legend"], columnspacing=.5,
               handletextpad=.2, labelspacing=.37, frameon=False, borderaxespad=0)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / (task + "_two_scale." + extension), dpi=350)
    plt.close(fig)


def process_task(root, task, output, args, metric_rows, coordinate_rows):
    reference = read_reference(root, task, args)
    selection_rows = []
    for view, positions in reference["indices"].items():
        for position in positions:
            a, b = reference["pairs"][position]
            selection_rows.append(dict(task=task, view=view, test_index=int(position),
                source_row=int(reference["source_rows"][position]),
                map_label=int(reference["labels"][position]) + 1,
                drug_a=reference["drug_ids"][a], drug_b=reference["drug_ids"][b]))
    write_csv(output / (task + "_selected_pairs.csv"), selection_rows,
              ("task", "view", "test_index", "source_row", "map_label", "drug_a", "drug_b"))
    records = {}
    for arm in ARMS:
        embedding = load_model_samples(root, task, arm, reference, reference["indices"])
        for view in VIEWS:
            positions = reference["indices"][view]
            labels = reference["labels"][positions]
            m = metrics(embedding[view], labels)
            coordinates, projection = make_projection(embedding[view], args.tsne_seed, args.iterations)
            records[(view, arm)] = dict(metrics=m, coordinates=coordinates, projection=projection)
            metric_rows.append(dict(task=task, view=view, arm=arm, fold=1,
                selected_pairs=len(positions), selected_classes=len(np.unique(labels)),
                **m, **projection))
            for position, label, xy in zip(positions, labels, coordinates):
                coordinate_rows.append(dict(task=task, view=view, arm=arm,
                    source_row=int(reference["source_rows"][position]),
                    map_label=int(label) + 1, x=float(xy[0]), y=float(xy[1])))
        print("{} {:>19}: focus S={}; global S={}".format(
            task, arm,
            "NA" if records[("focus", arm)]["metrics"]["silhouette_256d"] is None else
            "{:.3f}".format(records[("focus", arm)]["metrics"]["silhouette_256d"]),
            "NA" if records[("global", arm)]["metrics"]["silhouette_256d"] is None else
            "{:.3f}".format(records[("global", arm)]["metrics"]["silhouette_256d"])), flush=True)
    draw_task(task, records, reference, output)
    return dict(task=task, focus_map_labels=(reference["focus_labels"] + 1).tolist(),
                focus_pairs=len(reference["indices"]["focus"]),
                global_pairs=len(reference["indices"]["global"]),
                global_classes=int(np.unique(reference["labels"][reference["indices"]["global"]]).size),
                total_test_pairs=len(reference["labels"]))


def render_existing(root, output, args):
    
    manifest = json.loads((output / "two_scale_manifest.json").read_text())
    settings = (("sample_seed", args.sample_seed), ("tsne_seed", args.tsne_seed),
                ("iterations", args.iterations))
    if any(manifest[name] != value for name, value in settings):
        raise ValueError("Saved data use different seeds or t-SNE iterations; rerun without --render-only")
    if (manifest["focus"]["classes"] != args.focus_classes or
        manifest["focus"]["pairs_per_class"] != args.focus_pairs or
        manifest["global_sample"]["pairs_per_class_max"] != args.global_pairs):
        raise ValueError("Saved data use different sampling counts; rerun without --render-only")
    with (output / "two_scale_metrics.csv").open(newline="", encoding="utf-8") as handle:
        metric_rows = list(csv.DictReader(handle))
    with (output / "two_scale_coordinates.csv").open(newline="", encoding="utf-8") as handle:
        coordinate_rows = list(csv.DictReader(handle))
    for task in args.tasks:
        if task not in manifest["tasks"]:
            raise ValueError("Task is absent from the saved drawing data: " + task)
        reference = read_reference(root, task, args)
        records = {}
        for view in VIEWS:
            indices = reference["indices"][view]
            expected = {int(reference["source_rows"][i]): int(reference["labels"][i]) + 1 for i in indices}
            for arm in ARMS:
                metric = next((row for row in metric_rows if row["task"] == task and
                               row["view"] == view and row["arm"] == arm), None)
                if metric is None or int(metric["selected_pairs"]) != len(indices):
                    raise ValueError("Saved metrics missing or sample count differs: {} {} {}".format(task, view, arm))
                points = [row for row in coordinate_rows if row["task"] == task and
                          row["view"] == view and row["arm"] == arm]
                actual = {int(row["source_row"]): row for row in points}
                if len(actual) != len(points) or set(actual) != set(expected) or any(
                    int(actual[source]["map_label"]) != label for source, label in expected.items()
                ):
                    raise ValueError("Saved plot coordinates differ from the fixed test sample")
                xy = np.asarray([[float(actual[int(reference["source_rows"][i])][key])
                                  for key in ("x", "y")] for i in indices], dtype=float)
                if not np.isfinite(xy).all():
                    raise ValueError("Saved plot coordinates are non-finite")
                score = metric["silhouette_256d"]
                records[(view, arm)] = dict(coordinates=xy, metrics=dict(
                    silhouette_256d=float(score) if score else None))
        draw_task(task, records, reference, output)
        print("Re-rendered", task, "from saved coordinates and metrics", flush=True)
    manifest["figure_style"] = FIGURE_STYLE
    (output / "two_scale_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True,
                        help="Directory with <task>/<arm>/fold_1/*.npz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--tsne-seed", type=int, default=0)
    parser.add_argument("--focus-classes", type=int, default=4)
    parser.add_argument("--focus-pairs", type=int, default=5)
    parser.add_argument("--global-pairs", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--render-only", action="store_true",
                        help="Restyle figures from saved coordinates and metrics without rerunning t-SNE")
    args = parser.parse_args()
    if args.sample_seed < 0 or args.tsne_seed < 0 or min(args.focus_classes, args.focus_pairs, args.global_pairs) < 2 or args.iterations < 250:
        parser.error("Seeds must be nonnegative, sampling counts at least 2, and iterations at least 250")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Task names must be unique")
    root = args.input_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        render_existing(root, output, args)
        return
    metrics_rows, coordinate_rows, summaries = [], [], []
    for task in args.tasks:
        summaries.append(process_task(root, task, output, args, metrics_rows, coordinate_rows))
    write_csv(output / "two_scale_metrics.csv", metrics_rows,
        ("task", "view", "arm", "fold", "selected_pairs", "selected_classes",
         "silhouette_256d", "silhouette_pairs", "singleton_classes",
         "degenerate", "pca_components", "perplexity", "iterations", "kl_divergence"))
    write_csv(output / "two_scale_coordinates.csv", coordinate_rows,
        ("task", "view", "arm", "source_row", "map_label", "x", "y"))
    metadata = dict(input_root=str(root), tasks=args.tasks, fold=1, sample_seed=args.sample_seed,
        tsne_seed=args.tsne_seed, iterations=args.iterations,
        focus=dict(classes=args.focus_classes, pairs_per_class=args.focus_pairs),
        global_sample=dict(pairs_per_class_max=args.global_pairs, insufficient_classes_use_all=True),
        comparison="Same selected test pairs for all five models within each task and view",
        selection="Seeded random labels and pairs from true test labels; no model scores used",
        silhouette="Mean sample silhouette in row-L2-normalized original 256-D classifier-input space; singleton classes excluded",
        projection="Independent PCA plus t-SNE per model; 2D cluster area is not directly comparable across columns",
        figure_style=FIGURE_STYLE,
        figures=summaries)
    (output / "two_scale_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "figure_caption.txt").write_text(
        "Fold-1 held-out drug-pair representations from five independently trained model configurations. "
        "For each task, the upper row shows four randomly selected true classes with five randomly selected pairs per class; "
        "the lower row samples up to {} pairs from each true class, using all pairs for smaller classes. ".format(args.global_pairs) +
        "A fixed seed chooses each row's pairs before reading model outputs; all five columns use the identical pairs. "
        "Colors encode true Map class. Silhouette is measured in the original row-L2-normalized 256-D "
        "classifier-input space, excluding singleton classes from that metric. "
        "Each column is projected independently by PCA and t-SNE with identical parameters; scatter coordinates and "
        "cluster areas are not directly comparable. Only existing fold 1 is shown; no confidence intervals or "
        "significance tests are implied. The figure reports observed outcomes, with no selection for a favourable Full result.\n")
    print("Saved figures and source data to", output, flush=True)


if __name__ == "__main__":
    main()
