#!/usr/bin/env python3
"""Recover coreset indices from selected .xyz files and quantify their representativeness in TDA space.

Workflow
--------
1. Read the original dataset and the K-means / FPS subsets (any ASE-readable format).
2. Match every subset structure to the original dataset by exact structural identity
   (atom count, ordered atomic numbers, positions, cell, PBC) within a strict float tolerance.
   Identical duplicates in the original are reported as ambiguous; they are assigned
   deterministically (lowest unused index) and their feature rows are checked for equality.
   No approximate/nearest matching is ever used.
3. Validate the indices against the TDA feature matrix (row count, optional FPS-order check).
4. Compute d_i(S) = min_{j in S} ||X_i - X_j||_2 in the original feature space (no rescaling).
5. Summarise distances for the full dataset and for the omitted configurations; plot ECDFs.

Nothing in this script reruns TDA feature extraction, K-means or FPS (the optional
--check-fps-order only re-evaluates the first K FPS steps as a consistency check).
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ID_KEYS = ("config_id", "id", "name", "config_type", "label", "structure_id")


# --------------------------------------------------------------------------- IO

def read_frames(path: Path):
    import ase.io

    frames = ase.io.read(str(path), index=":")
    if not frames:
        raise ValueError(f"No frames read from {path}")
    return frames


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def structure_id(atoms, id_key):
    keys = [id_key] if id_key else ID_KEYS
    for k in keys:
        if k and k in atoms.info:
            return str(atoms.info[k])
    return ""


# --------------------------------------------------------------------- matching

def _arrays(atoms):
    return atoms.numbers, atoms.positions, np.asarray(atoms.cell.array), np.asarray(atoms.pbc, dtype=bool)


def structure_key(atoms, decimals: int) -> bytes:
    numbers, pos, cell, pbc = _arrays(atoms)
    h = hashlib.sha1()
    h.update(np.int64(len(numbers)).tobytes())
    h.update(numbers.astype(np.int64).tobytes())
    h.update((np.round(pos, decimals) + 0.0).tobytes())
    h.update((np.round(cell, decimals) + 0.0).tobytes())
    h.update(pbc.tobytes())
    return h.digest()


def same_structure(a, b, atol: float) -> bool:
    na, pa, ca, ba = _arrays(a)
    nb, pb, cb, bb = _arrays(b)
    return (
        len(na) == len(nb)
        and np.array_equal(na, nb)
        and np.array_equal(ba, bb)
        and np.allclose(pa, pb, rtol=0.0, atol=atol)
        and np.allclose(ca, cb, rtol=0.0, atol=atol)
    )


class OriginalIndex:
    """Hash index of the original dataset with a strict-tolerance fallback for rounding-boundary cases."""

    def __init__(self, frames, decimals: int, atol: float):
        self.frames = frames
        self.decimals = decimals
        self.atol = atol
        self.by_key = defaultdict(list)
        self.by_composition = defaultdict(list)
        for i, a in enumerate(frames):
            self.by_key[structure_key(a, decimals)].append(i)
            self.by_composition[a.numbers.tobytes()].append(i)

    def candidates(self, atoms) -> list[int]:
        cand = [i for i in self.by_key.get(structure_key(atoms, self.decimals), []) if same_structure(atoms, self.frames[i], self.atol)]
        if cand:
            return cand
        # Same identity test, but over all frames with identical composition (catches values sitting on a rounding boundary).
        return [i for i in self.by_composition.get(atoms.numbers.tobytes(), []) if same_structure(atoms, self.frames[i], self.atol)]

    def duplicate_groups(self) -> list[list[int]]:
        groups = []
        for idx in self.by_key.values():
            remaining = list(idx)
            while remaining:
                head = remaining.pop(0)
                grp = [head] + [j for j in remaining if same_structure(self.frames[head], self.frames[j], self.atol)]
                remaining = [j for j in remaining if j not in grp]
                if len(grp) > 1:
                    groups.append(grp)
        return groups


def match_subset(subset, index: OriginalIndex):
    """Return per-structure records preserving subset order."""
    used: set[int] = set()
    records = []
    for pos, atoms in enumerate(subset):
        cand = index.candidates(atoms)
        free = [i for i in cand if i not in used]
        if not cand:
            status, idx = "unmatched", -1
        elif not free:
            status, idx = "duplicate_in_subset", -1
        else:
            idx = free[0]
            status = "ambiguous" if len(cand) > 1 else "unique"
            used.add(idx)
        records.append({"subset_position": pos, "original_index": idx, "status": status, "n_candidates": len(cand), "candidates": cand})
    return records


# --------------------------------------------------------------- feature checks

def check_fps_order(features: np.ndarray, fps_idx: np.ndarray, k: int, rtol: float = 1e-9):
    """Re-evaluate the first k FPS steps: pick s_k must maximise min-distance to s_0..s_{k-1}."""
    k = min(k, len(fps_idx))
    if k < 2:
        return 0, 0
    min_d = np.linalg.norm(features - features[fps_idx[0]], axis=1)
    ok = 0
    for step in range(1, k):
        s = fps_idx[step]
        best = min_d.max()
        if min_d[s] >= best * (1 - rtol) - 1e-12:
            ok += 1
        np.minimum(min_d, np.linalg.norm(features - features[s], axis=1), out=min_d)
    return ok, k - 1


# ------------------------------------------------------------------- distances

def nearest_selected_distances(features: np.ndarray, selected: np.ndarray) -> np.ndarray:
    from sklearn.metrics import pairwise_distances_argmin_min

    _, d = pairwise_distances_argmin_min(features, features[selected], metric="euclidean")
    d = np.asarray(d, dtype=np.float64)
    d[selected] = 0.0
    return d


def stats(d: np.ndarray) -> dict:
    return {
        "n": int(len(d)),
        "mean": float(np.mean(d)),
        "median": float(np.median(d)),
        "p95": float(np.percentile(d, 95)),
        "max": float(np.max(d)),
        "std": float(np.std(d)),
    }


# ----------------------------------------------------------------------- plots

def _ecdf(ax, d, **kw):
    x = np.sort(d)
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(x, y, where="post", **kw)


def plot_ecdf(dists: dict, title_pop: str, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tda_selector.plotting import OKABE_ITO_BLUE, OKABE_ITO_VERMILLION, PUBLICATION_RC

    colors = {"K-means": OKABE_ITO_BLUE, "FPS": OKABE_ITO_VERMILLION}
    with plt.rc_context(PUBLICATION_RC):
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        for name, d in dists.items():
            s = stats(d)
            _ecdf(ax, d, color=colors[name], lw=1.2, label=f"{name} (median {s['median']:.3f}, P95 {s['p95']:.3f})")
            ax.axvline(s["p95"], color=colors[name], lw=0.6, ls=":")
        ax.set_xlabel("Distance to nearest selected configuration\n(TDA feature space, Euclidean)")
        ax.set_ylabel(f"Cumulative fraction ({title_pop})")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(left=0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, borderaxespad=0.3)
        fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def plot_summary(rows: list[dict], out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tda_selector.plotting import PUBLICATION_RC

    header = ["Method", "Population", "n", "Mean", "Median", "P95", "Max"]
    cells = [[r["method"], r["population"], f"{r['n']}", f"{r['mean']:.4f}", f"{r['median']:.4f}", f"{r['p95']:.4f}", f"{r['max']:.4f}"] for r in rows]
    with plt.rc_context(PUBLICATION_RC):
        fig, ax = plt.subplots(figsize=(7.0, 0.35 * (len(rows) + 1) + 0.2))
        ax.axis("off")
        table = ax.table(cellText=cells, colLabels=header, loc="center", cellLoc="center", edges="horizontal")
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1.0, 1.3)
        for (r, _), cell in table.get_celld().items():
            cell.set_linewidth(0.6)
            if r == 0:
                cell.set_text_props(weight="bold")
        fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


# ------------------------------------------------------------------------ main

def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--original", required=True, type=Path, help="Original dataset (e.g. training.extxyz)")
    p.add_argument("--features", type=Path, help="TDA feature matrix .npy used for the selection (rows = original frames); written when --reconstruct is given")
    p.add_argument("--kmeans", required=True, type=Path, help="K-means selected structures (.xyz)")
    p.add_argument("--fps", required=True, type=Path, help="FPS selected structures (.xyz)")
    p.add_argument("--output-dir", type=Path, default=Path("analysis/coreset_representativeness"))
    p.add_argument("--expected-size", type=int, default=None, help="Expected size of each subset (e.g. 12000)")
    p.add_argument("--label", default="12k", help="Tag used in index file names, e.g. kmeans_12k_indices.npy")
    p.add_argument("--decimals", type=int, default=5, help="Rounding used for the exact-match hash")
    p.add_argument("--atol", type=float, default=1e-6, help="Absolute tolerance (Angstrom) for positions/cell in the identity check")
    p.add_argument("--id-key", default=None, help="atoms.info key holding a structure identifier (auto-detected if omitted)")
    p.add_argument("--check-fps-order", type=int, default=200, help="Re-evaluate the first K FPS steps (0 disables)")
    p.add_argument("--fig-format", default="png", choices=["png", "pdf", "svg", "tiff"])
    p.add_argument("--reconstruct", action="store_true",
                   help="Rebuild the feature matrix from --original with the descriptor settings below (defaults = tda-selector CLI defaults) and save it to --features")
    p.add_argument("--max-edge-length", type=float, default=6.0)
    p.add_argument("--homology-dims", nargs="+", type=int, default=[0, 1])
    p.add_argument("--bandwidth", type=float, default=0.5)
    p.add_argument("--resolution", nargs=2, type=int, default=[20, 20], metavar=("W", "H"))
    p.add_argument("--no-per-species", dest="per_species", action="store_false")
    p.add_argument("--species", nargs="+", default=None)
    p.add_argument("--max-atoms-per-species", type=int, default=None)
    p.add_argument("--supercell", nargs=3, type=int, default=[1, 1, 1], metavar=("NA", "NB", "NC"))
    p.add_argument("--n-jobs", type=int, default=-1)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def log(line=""):
        print(line)
        report.append(line)

    if args.features is None:
        print("Error: --features is required (or pass --reconstruct to rebuild it)", file=sys.stderr)
        return 2
    for f in (args.original, args.kmeans, args.fps):
        if not f.exists():
            print(f"Error: {f} not found", file=sys.stderr)
            return 2
    if not args.reconstruct and not args.features.exists():
        print(f"Error: {args.features} not found", file=sys.stderr)
        return 2

    log("== Inputs ==")
    for name, f in (("original", args.original), ("features", args.features), ("kmeans", args.kmeans), ("fps", args.fps)):
        sha = file_sha256(f)[:16] if f.exists() else "to be created"
        log(f"{name:9s} {f.resolve()}  sha256={sha}")

    original = read_frames(args.original)

    descriptor_params = {
        "implementation": "tda-selector persistence-image features: per-species RipsComplex (gudhi) -> PersistenceImage; each species/dim block L2-normalised, concatenated",
        "max_edge_length": args.max_edge_length,
        "homology_dims": list(args.homology_dims),
        "max_dim_computed": max(args.homology_dims) + 1,
        "bandwidth": args.bandwidth,
        "resolution": list(args.resolution),
        "per_species": args.per_species,
        "species_filter": args.species,
        "max_atoms_per_species": args.max_atoms_per_species,
        "supercell": list(args.supercell),
        "post_scaling": "none (features used raw by FPS and K-means)",
        "pi_ranges": "fitted by gudhi PersistenceImage.fit on the diagrams of this dataset",
    }

    if args.reconstruct:
        from tda_selector.features import compute_all_diagrams, diagrams_to_features

        if args.max_atoms_per_species is not None:
            print("Error: refusing to reconstruct with --max-atoms-per-species: the original pipeline draws a "
                  "random subsample per structure, so the matrix would not be deterministic", file=sys.stderr)
            return 2
        reconstruction_status = (
            "RECONSTRUCTION: deterministic rebuild from --original using the stated parameters "
            "(see descriptor_params.json). It equals the original matrix iff the same parameters and code path "
            "produced it (no random subsampling; PI ranges fitted on the full dataset). "
            "The FPS-order check is the consistency test against the original selections."
        )
        log("== Reconstructing feature matrix ==")
        log(json.dumps(descriptor_params, indent=1))
        diagrams = compute_all_diagrams(
            original,
            max_edge_length=args.max_edge_length,
            max_dim=max(args.homology_dims) + 1,
            per_species=args.per_species,
            max_atoms_per_species=None,
            species_filter=args.species,
            supercell=tuple(args.supercell),
            n_jobs=args.n_jobs,
        )
        features = diagrams_to_features(
            diagrams,
            homology_dims=tuple(args.homology_dims),
            bandwidth=args.bandwidth,
            resolution=tuple(args.resolution),
        )
        np.save(args.features, features)
    else:
        reconstruction_status = "Feature matrix supplied via --features (no reconstruction)."
        features = np.load(args.features)

    (out / "descriptor_params.json").write_text(json.dumps(descriptor_params, indent=1) + "\n", encoding="utf-8")
    log("")
    log(reconstruction_status)

    subsets = {"K-means": read_frames(args.kmeans), "FPS": read_frames(args.fps)}
    n = len(original)

    log("\n== Sizes ==")
    log(f"Original configurations:   {n}")
    log(f"Feature matrix shape:      {features.shape}")
    for name, frames in subsets.items():
        log(f"{name} subset size:{'':{11 - len(name)}}{len(frames)}")
    problems = []
    fatal = False
    if features.shape[0] != n:
        fatal = True
        problems.append(f"feature rows ({features.shape[0]}) != original frames ({n}); ordering cannot be assumed")
    if args.expected_size:
        for name, frames in subsets.items():
            if len(frames) != args.expected_size:
                problems.append(f"{name} has {len(frames)} structures, expected {args.expected_size}")

    index = OriginalIndex(original, args.decimals, args.atol)
    dup_groups = index.duplicate_groups()
    log(f"Duplicate groups in original (identical structures): {len(dup_groups)} "
        f"({sum(len(g) for g in dup_groups)} configurations)")
    if dup_groups and features.shape[0] == n:
        diff = max(float(np.abs(features[g] - features[g[0]]).max()) for g in dup_groups)
        log(f"Max feature difference within duplicate groups: {diff:.3e}")

    log("\n== Matching ==")
    recovered = {}
    for name, frames in subsets.items():
        recs = match_subset(frames, index)
        counts = defaultdict(int)
        for r in recs:
            counts[r["status"]] += 1
        idx = np.array([r["original_index"] for r in recs], dtype=int)
        good = idx[idx >= 0]
        log(f"{name}: unique={counts['unique']} ambiguous={counts['ambiguous']} "
            f"unmatched={counts['unmatched']} duplicate_in_subset={counts['duplicate_in_subset']} "
            f"matched_total={len(good)}/{len(frames)}")
        if len(good) and good.max() >= n:
            fatal = True
            problems.append(f"{name} indices out of range")
        for r in recs:
            if r["status"] in ("unmatched", "duplicate_in_subset"):
                log(f"  {name} subset #{r['subset_position']}: {r['status']}")
            elif r["status"] == "ambiguous":
                log(f"  {name} subset #{r['subset_position']}: ambiguous among {r['candidates']} -> assigned {r['original_index']}")
        if counts["unmatched"] or counts["duplicate_in_subset"]:
            fatal = True
            problems.append(f"{name}: {counts['unmatched']} unmatched, {counts['duplicate_in_subset']} duplicate structures")

        tag = "kmeans" if name == "K-means" else "fps"
        np.save(out / f"{tag}_{args.label}_indices.npy", good)
        with open(out / f"{tag}_{args.label}_indices.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["subset_position", "original_index", "structure_id", "status", "n_candidates"])
            for r in recs:
                sid = structure_id(original[r["original_index"]], args.id_key) if r["original_index"] >= 0 else ""
                w.writerow([r["subset_position"], r["original_index"], sid, r["status"], r["n_candidates"]])
        recovered[name] = good

    common = np.intersect1d(recovered["K-means"], recovered["FPS"])
    log(f"Configurations selected by both methods: {len(common)}")

    log("\n== Feature-row validation ==")
    if features.shape[0] == n:
        log(f"Feature rows == original frames ({n}): OK")
        if args.check_fps_order and len(recovered["FPS"]) == len(subsets["FPS"]):
            ok, total = check_fps_order(features, recovered["FPS"], args.check_fps_order + 1)
            log(f"FPS order check: {ok}/{total} of the first recovered FPS picks are argmax picks in the feature matrix")
            if ok != total:
                problems.append("FPS order check failed: features, ordering or FPS settings differ from the original run")
        elif args.check_fps_order:
            log("FPS order check skipped: not every FPS structure was matched")
    else:
        log("Feature rows != original frames: cannot validate")

    if problems:
        log("\n== Problems ==")
        for pr in problems:
            log(f"- {pr}")
        if fatal:
            (out / "matching_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
            print(f"\nStopping before distance analysis; see {out / 'matching_report.txt'}", file=sys.stderr)
            return 1

    log("\n== Nearest-selected distances (original TDA feature space, no rescaling) ==")
    rows = []
    for name, sel in recovered.items():
        d = nearest_selected_distances(features, sel)
        tag = "kmeans" if name == "K-means" else "fps"
        np.save(out / f"{tag}_nearest_distances.npy", d)
        omitted = np.setdiff1d(np.arange(n), sel)
        for pop, vals in (("all", d), ("omitted", d[omitted])):
            s = stats(vals)
            rows.append({"method": name, "population": pop, **s})
            log(f"{name:8s} {pop:8s} n={s['n']:6d} mean={s['mean']:.5f} median={s['median']:.5f} "
                f"p95={s['p95']:.5f} max={s['max']:.5f} std={s['std']:.5f}")

    with open(out / "representativeness_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "population", "n", "mean", "median", "p95", "max", "std"])
        w.writeheader()
        w.writerows(rows)

    dist = {name: np.load(out / f"{'kmeans' if name == 'K-means' else 'fps'}_nearest_distances.npy") for name in recovered}
    omitted = {name: dist[name][np.setdiff1d(np.arange(n), recovered[name])] for name in recovered}
    ext = args.fig_format
    plot_ecdf(omitted, "omitted configurations", out / f"panel_B_omitted_ecdf.{ext}")
    plot_ecdf(dist, "full dataset", out / f"panel_B_full_dataset_ecdf.{ext}")
    plot_summary(rows, out / f"panel_B_summary.{ext}")

    (out / "matching_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nOutputs written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
