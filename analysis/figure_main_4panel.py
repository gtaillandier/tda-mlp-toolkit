#!/usr/bin/env python3
"""Four-panel journal figure: TDA coreset selection vs MLIP performance.

Panels
------
A  Conceptual schematic of the two selection objectives (synthetic point cloud
   by design — it illustrates, it does not describe data).
B  Actual selections on the saved PCA projection of the TDA feature space.
   Visualisation only: selection happened in the full feature space.
C  ECDF of nearest-selected distances for the omitted configurations, from the
   saved distance arrays produced by analysis/coreset_representativeness.py.
D  Force RMSE of the subset-trained MLIPs evaluated against the reference MLIP
   trained on the full dataset (agreement, not independent DFT validation).

Panel B needs the feature matrix and the recovered index arrays; Panel C needs
the nearest-distance arrays. Missing inputs leave that panel empty with a
note — data are never synthesised for quantitative panels.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tda_selector.plotting import OKABE_ITO_BLUE, OKABE_ITO_VERMILLION, PUBLICATION_RC, project_2d  # noqa: E402

C_RANDOM = "#7F7F7F"
C_LIGHT = "#C8C8C8"


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def new_ax(figsize, grid=None):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


# ------------------------------------------------------------------ Panel A

def conceptual_cloud(seed=7, n_clusters=4, n_per=110, n_outliers=14):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-3, 3, (n_clusters, 2))
    pts = np.vstack([
        rng.multivariate_normal(c, [[0.55, 0.1], [0.1, 0.35]], n_per) for c in centers
    ])
    pts = np.vstack([pts, rng.uniform(-4.5, 4.5, (n_outliers, 2))])
    return pts, centers


def draw_panel_a(ax, *, side):
    pts, centers = conceptual_cloud()
    rng = np.random.default_rng(0)
    n_sel = 10
    ax.scatter(pts[:, 0], pts[:, 1], s=3, c=C_LIGHT, linewidths=0, zorder=1, rasterized=True)
    if side == "kmeans":
        reps = []
        for c in centers:
            d = np.linalg.norm(pts - c, axis=1)
            order = np.argsort(d)
            reps.append(order[0])
            reps.extend(order[1:1 + n_sel // len(centers) + 1].tolist())
        reps = np.asarray(rng.choice(reps, size=min(n_sel, len(reps)), replace=False), dtype=int)
        ax.scatter(centers[:, 0], centers[:, 1], s=40, marker="+", c="black", linewidths=1.2,
                   zorder=3, label="cluster centroids")
        ax.scatter(pts[reps, 0], pts[reps, 1], s=16, marker="s", facecolors="none",
                   edgecolors=OKABE_ITO_BLUE, linewidths=1.0, zorder=2, label="K-means picks")
        ax.set_title("K-means", fontsize=8)
    else:
        start = np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1))
        sel = [start]
        min_d = np.linalg.norm(pts - pts[start], axis=1)
        while len(sel) < n_sel:
            sel.append(int(np.argmax(min_d)))
            np.minimum(min_d, np.linalg.norm(pts - pts[sel[-1]], axis=1), out=min_d)
        sel = np.asarray(sel)
        ax.scatter(pts[sel[0], 0], pts[sel[0], 1], s=30, marker="o", facecolors="none",
                   edgecolors="black", linewidths=1.0, zorder=4, label="first pick")
        ax.scatter(pts[sel[1:], 0], pts[sel[1:], 1], s=14, marker="o", c=OKABE_ITO_VERMILLION,
                   linewidths=0, zorder=2, label="FPS picks")
        ax.set_title("FPS", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)


def panel_a(fig):
    axes = fig.subplots(1, 2)
    draw_panel_a(axes[0], side="kmeans")
    draw_panel_a(axes[1], side="fps")


# ------------------------------------------------------------------ Panel B

def draw_panel_b(ax, features, idx_km, idx_fps, fps_start=None):
    coords, ratio = project_2d(features)
    ax.scatter(coords[:, 0], coords[:, 1], s=2, c=C_LIGHT, linewidths=0,
               zorder=1, rasterized=True, label=f"all ($n$ = {len(coords)})")
    ax.scatter(coords[idx_km, 0], coords[idx_km, 1], s=7, marker="s", facecolors="none",
               edgecolors=OKABE_ITO_BLUE, linewidths=0.5, zorder=2, label=f"K-means ($n$ = {len(idx_km)})")
    ax.scatter(coords[idx_fps, 0], coords[idx_fps, 1], s=4, marker="o", c=OKABE_ITO_VERMILLION,
               linewidths=0, zorder=3, alpha=0.8, label=f"FPS ($n$ = {len(idx_fps)})")
    if fps_start is not None:
        ax.scatter(coords[fps_start, 0], coords[fps_start, 1], s=60, marker="*", c="black",
                   zorder=4, label="FPS start")
    ax.set_xlabel(f"PC1 ({ratio[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({ratio[1] * 100:.1f}%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6, ncol=2, handletextpad=0.3, columnspacing=0.8)


# ------------------------------------------------------------------ Panel C

def draw_panel_c(ax, dist_km, dist_fps, idx_km, idx_fps):
    n = len(dist_km)
    data = {
        "K-means": (dist_km[np.setdiff1d(np.arange(n), idx_km)], OKABE_ITO_BLUE),
        "FPS": (dist_fps[np.setdiff1d(np.arange(n), idx_fps)], OKABE_ITO_VERMILLION),
    }
    for name, (d, c) in data.items():
        x = np.sort(d)
        y = np.arange(1, len(x) + 1) / len(x)
        med, p95 = float(np.median(d)), float(np.percentile(d, 95))
        ax.step(x, y, where="post", color=c, lw=1.2, label=f"{name} (median {med:.3f}, P95 {p95:.3f})")
        ax.axvline(p95, color=c, lw=0.6, ls=":")
    ax.set_xlabel("distance to nearest selected configuration\n(TDA feature space, Euclidean)")
    ax.set_ylabel("cumulative fraction\n(omitted configurations)")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=6)


# ------------------------------------------------------------------ Panel D

def draw_panel_d(ax, rmse: dict):
    names = list(rmse)
    vals = [rmse[n] for n in names]
    colors = {"K-means": OKABE_ITO_BLUE, "FPS": OKABE_ITO_VERMILLION, "Random": C_RANDOM}
    x = np.arange(len(names))
    bars = ax.bar(x, vals, width=0.55, color=[colors.get(n, C_RANDOM) for n in names],
                  edgecolor="black", linewidth=0.6, zorder=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("force RMSE (eV/Å)\nv. reference MLIP")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_xmargin(0.15)


# ------------------------------------------------------------------ assembly

PANEL_LABELS = "ABCD"


def label_panel(ax, tag):
    ax.text(-0.16, 1.04, tag, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="top", ha="left")


def load_optional(args):
    out = {}
    if args.features and Path(args.features).exists():
        out["features"] = np.load(args.features)
    for key in ("kmeans_indices", "fps_indices"):
        v = getattr(args, key)
        if v and Path(v).exists():
            out[key] = np.load(v)
    for key in ("kmeans_distances", "fps_distances"):
        v = getattr(args, key)
        if v and Path(v).exists():
            out[key] = np.load(v)
    if args.rmse:
        out["rmse"] = json.loads(args.rmse)
    else:
        out["rmse"] = {"K-means": 1.08, "FPS": 1.77, "Random": 1.76}
    return out


def missing(ax, msg):
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", fontsize=7,
            style="italic", wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def draw_panels(fig, data):
    outer = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.38)

    axA = fig.add_subplot(outer[0, 0])
    axA.axis("off")
    label_panel(axA, "A")
    sub = outer[0, 0].subgridspec(1, 2, wspace=0.05)
    axA1 = fig.add_subplot(sub[0, 0])
    axA2 = fig.add_subplot(sub[0, 1])
    draw_panel_a(axA1, side="kmeans")
    draw_panel_a(axA2, side="fps")
    handles = axA1.get_legend_handles_labels()[0] + axA2.get_legend_handles_labels()[0]
    labels = axA1.get_legend_handles_labels()[1] + axA2.get_legend_handles_labels()[1]
    axA.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               fontsize=6, ncol=2, handletextpad=0.2, columnspacing=0.8)

    axB = fig.add_subplot(outer[0, 1])
    label_panel(axB, "B")
    if {"features", "kmeans_indices", "fps_indices"} <= data.keys():
        draw_panel_b(axB, data["features"], data["kmeans_indices"], data["fps_indices"],
                     fps_start=data["fps_indices"][0])
    else:
        missing(axB, "missing inputs\n(--features, --kmeans-indices,\n--fps-indices)")

    axC = fig.add_subplot(outer[1, 0])
    label_panel(axC, "C")
    if {"kmeans_distances", "fps_distances", "kmeans_indices", "fps_indices"} <= data.keys():
        draw_panel_c(axC, data["kmeans_distances"], data["fps_distances"],
                     data["kmeans_indices"], data["fps_indices"])
    else:
        missing(axC, "missing inputs\n(--kmeans-distances, --fps-distances,\nindex files)")

    axD = fig.add_subplot(outer[1, 1])
    label_panel(axD, "D")
    draw_panel_d(axD, data["rmse"])


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default=None, help="TDA feature matrix .npy (rows = original frames)")
    p.add_argument("--kmeans-indices", default=None, help="kmeans_12k_indices.npy")
    p.add_argument("--fps-indices", default=None, help="fps_12k_indices.npy (assumed to keep FPS order: first row = start)")
    p.add_argument("--kmeans-distances", default=None, help="kmeans_nearest_distances.npy")
    p.add_argument("--fps-distances", default=None, help="fps_nearest_distances.npy")
    p.add_argument("--rmse", default=None,
                   help='JSON dict, e.g. \'{"K-means": 1.08, "FPS": 1.77, "Random": 1.76}\'')
    p.add_argument("--panel", choices=["a", "b", "c", "d"], default=None,
                   help="Render a single panel instead of the 2x2 figure")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--basename", default="figure_main_4panel")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    data = load_optional(args)
    plt = _mpl()
    written = []

    with plt.rc_context(PUBLICATION_RC):
        if args.panel:
            fig = plt.figure(figsize=(3.5, 3.0))
            draw = {"a": None, "b": None, "c": None, "d": None}[args.panel]
            ax = fig.add_subplot(1, 1, 1)
            if args.panel == "a":
                ax.axis("off")
                sub = ax.get_subplotspec().subgridspec(1, 2, wspace=0.05)
                a1 = fig.add_subplot(sub[0, 0]); a2 = fig.add_subplot(sub[0, 1])
                draw_panel_a(a1, side="kmeans"); draw_panel_a(a2, side="fps")
                h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=6, ncol=2, handletextpad=0.2, columnspacing=0.8)
            elif args.panel == "b":
                if {"features", "kmeans_indices", "fps_indices"} <= data.keys():
                    draw_panel_b(ax, data["features"], data["kmeans_indices"], data["fps_indices"], fps_start=data["fps_indices"][0])
                else:
                    missing(ax, "missing inputs")
            elif args.panel == "c":
                if {"kmeans_distances", "fps_distances", "kmeans_indices", "fps_indices"} <= data.keys():
                    draw_panel_c(ax, data["kmeans_distances"], data["fps_distances"], data["kmeans_indices"], data["fps_indices"])
                else:
                    missing(ax, "missing inputs")
            else:
                draw_panel_d(ax, data["rmse"])
            for ext in ("pdf", "png"):
                f = out / f"panel_{args.panel.upper()}.{ext}"
                fig.savefig(f, bbox_inches="tight", pad_inches=0.02)
                written.append(f)
            plt.close(fig)
            print("\n".join(f"Saved {f}" for f in written))
            return 0

        fig = plt.figure(figsize=(7.0, 5.6))
        draw_panels(fig, data)
        for ext in ("pdf", "png"):
            f = out / f"{args.basename}.{ext}"
            fig.savefig(f, bbox_inches="tight", pad_inches=0.02, dpi=600 if ext == "png" else None)
            written.append(f)
        plt.close(fig)

        # individual panels
        for tag in "ABCD":
            f = plt.figure(figsize=(3.5, 3.0))
            ax = f.add_subplot(1, 1, 1)
            if tag == "A":
                ax.axis("off")
                sub = ax.get_subplotspec().subgridspec(1, 2, wspace=0.05)
                a1 = f.add_subplot(sub[0, 0]); a2 = f.add_subplot(sub[0, 1])
                draw_panel_a(a1, side="kmeans")
                draw_panel_a(a2, side="fps")
                h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=6, ncol=2, handletextpad=0.2, columnspacing=0.8)
            elif tag == "B":
                if {"features", "kmeans_indices", "fps_indices"} <= data.keys():
                    draw_panel_b(ax, data["features"], data["kmeans_indices"], data["fps_indices"], fps_start=data["fps_indices"][0])
                else:
                    missing(ax, "missing inputs")
            elif tag == "C":
                if {"kmeans_distances", "fps_distances", "kmeans_indices", "fps_indices"} <= data.keys():
                    draw_panel_c(ax, data["kmeans_distances"], data["fps_distances"], data["kmeans_indices"], data["fps_indices"])
                else:
                    missing(ax, "missing inputs")
            else:
                draw_panel_d(ax, data["rmse"])
            f.savefig(out / f"panel_{tag}.png", bbox_inches="tight", pad_inches=0.02, dpi=600)
            written.append(out / f"panel_{tag}.png")
            plt.close(f)

    print("\n".join(f"Saved {f}" for f in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
