#!/usr/bin/env python3
"""PCA / t-SNE / UMAP projections of the TDA feature space with K-means/FPS selections overlaid.

Embeddings are computed on the original feature matrix as-is (no rescaling — the
persistence-image blocks are already L2-normalised, matching the selection space).
They are visualisations only: both selections were made in the full feature space,
so visual separation in 2D does not measure coverage.

Categories per configuration (from the recovered index files, order-free):
  all (grey), K-means-only (blue squares), FPS-only (orange circles), common (purple diamonds).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tda_selector.plotting import OKABE_ITO_BLUE, OKABE_ITO_VERMILLION, PUBLICATION_RC  # noqa: E402

C_COMMON = "#CC79A7"  # reddish purple (Okabe-Ito)
C_LIGHT = "#C8C8C8"


def categories(n, idx_km, idx_fps):
    cat = np.zeros(n, dtype=int)  # 0 none, 1 km only, 2 fps only, 3 both
    cat[idx_km] += 1
    cat[idx_fps] += 2
    return cat


def legend_items():
    import matplotlib.lines as mlines

    return (
        [
            mlines.Line2D([], [], linestyle="", marker="o", ms=3, mfc=C_LIGHT, mec="none", label="all"),
            mlines.Line2D([], [], linestyle="", marker="D", ms=4, mfc=C_COMMON, mec="none", label="both"),
            mlines.Line2D([], [], linestyle="", marker="s", ms=5, mfc="none", mec=OKABE_ITO_BLUE, label="K-means only"),
            mlines.Line2D([], [], linestyle="", marker="o", ms=4, mfc=OKABE_ITO_VERMILLION, mec="none", label="FPS only"),
        ],
        ["all", "both", "K-means only", "FPS only"],
    )


def draw_selection(ax, coords, cat):
    n_sel = int((cat > 0).sum())
    ax.scatter(coords[cat == 0, 0], coords[cat == 0, 1], s=2, c=C_LIGHT, linewidths=0,
               zorder=1, rasterized=True, label=f"all ($n$ = {(cat == 0).sum()})")
    ax.scatter(coords[cat == 3, 0], coords[cat == 3, 1], s=4, marker="D", c=C_COMMON,
               linewidths=0, zorder=2, alpha=0.8, label=f"both ($n$ = {(cat == 3).sum()})")
    ax.scatter(coords[cat == 1, 0], coords[cat == 1, 1], s=7, marker="s", facecolors="none",
               edgecolors=OKABE_ITO_BLUE, linewidths=0.5, zorder=3,
               label=f"K-means only ($n$ = {(cat == 1).sum()})")
    ax.scatter(coords[cat == 2, 0], coords[cat == 2, 1], s=4, marker="o", c=OKABE_ITO_VERMILLION,
               linewidths=0, zorder=3, alpha=0.8, label=f"FPS only ($n$ = {(cat == 2).sum()})")
def embed(features, method, **params):
    if method == "pca":
        from sklearn.decomposition import PCA

        pca = PCA(n_components=2, random_state=params.get("seed", 42))
        coords = pca.fit_transform(features)
        return coords, {"explained_variance_ratio": pca.explained_variance_ratio_.tolist()}
    if method == "tsne":
        from sklearn.manifold import TSNE

        tsne = TSNE(n_components=2, init="pca", learning_rate="auto",
                    perplexity=params["perplexity"], random_state=params["seed"])
        return tsne.fit_transform(features), params
    if method == "umap":
        from umap import UMAP

        m = UMAP(n_components=2, n_neighbors=params["n_neighbors"], min_dist=params["min_dist"],
                 random_state=params["seed"])
        return m.fit_transform(features), params
    raise ValueError(method)


def draw_exclusive(ax, coords, cat, grey_background):
    """cat==1 K-means-only (blue circles), cat==2 FPS-only (orange circles); same marker for both."""
    if grey_background:
        ax.scatter(coords[:, 0], coords[:, 1], s=1.5, c=C_LIGHT, linewidths=0,
                   zorder=1, rasterized=True, label=f"all ($n$ = {len(coords)})")
    ax.scatter(coords[cat == 1, 0], coords[cat == 1, 1], s=4, marker="o", c=OKABE_ITO_BLUE,
               linewidths=0, alpha=0.6, zorder=2,
               label=f"K-means only ($n$ = {(cat == 1).sum()})")
    ax.scatter(coords[cat == 2, 0], coords[cat == 2, 1], s=4, marker="o", c=OKABE_ITO_VERMILLION,
               linewidths=0, alpha=0.6, zorder=3,
               label=f"FPS only ($n$ = {(cat == 2).sum()})")
    ax.set_aspect("equal")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6, ncol=3,
              handletextpad=0.3, columnspacing=0.8, frameon=False)


def axis_labels(ax, method, meta):
    if method == "pca":
        r = meta["explained_variance_ratio"]
        ax.set_xlabel(f"PC1 ({r[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({r[1] * 100:.1f}%)")
    else:
        ax.set_xlabel(f"{method} 1")
        ax.set_ylabel(f"{method} 2")
        ax.set_xticks([])
        ax.set_yticks([])


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--kmeans-indices", required=True, type=Path)
    p.add_argument("--fps-indices", required=True, type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--perplexities", nargs="*", type=int, default=[30, 50, 100], help="empty = skip t-SNE")
    p.add_argument("--n-neighbors", nargs="*", type=int, default=[15, 30, 50], help="empty = skip UMAP")
    p.add_argument("--min-dists", nargs="+", type=float, default=[0.1, 0.3])
    p.add_argument("--save-embeddings", action="store_true",
                   help="Cache each computed embedding next to the figures (embedding caches embed_*.npy)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    features = np.load(args.features)
    idx_km = np.load(args.kmeans_indices)
    idx_fps = np.load(args.fps_indices)
    cat = categories(len(features), idx_km, idx_fps)
    n_common = int((cat == 3).sum())
    print(f"n={len(features)}  K-means={len(idx_km)}  FPS={len(idx_fps)}  common={n_common}")

    embeds = []  # (key, title, coords, meta)

    coords, meta = embed(features, "pca", seed=args.seed)
    embeds.append(("pca", "PCA", coords, meta))

    for per in args.perplexities:
        coords, meta = embed(features, "tsne", perplexity=per, seed=args.seed)
        embeds.append((f"tsne_perp{per}", f"perplexity {per}", coords, meta))

    try:
        import umap  # noqa: F401
        have_umap = True
    except ImportError:
        have_umap = False
        print("umap-learn not installed; skipping UMAP", file=sys.stderr)
    if have_umap:
        for nn in args.n_neighbors:
            for md in args.min_dists:
                coords, meta = embed(features, "umap", n_neighbors=nn, min_dist=md, seed=args.seed)
                embeds.append((f"umap_nn{nn}_md{md}", f"n_neighbors={nn}, min_dist={md}", coords, meta))

    meta_out = {"n": len(features), "kmeans": len(idx_km), "fps": len(idx_fps), "common": n_common,
                "seed": args.seed, "embeddings": {}}
    with plt.rc_context(PUBLICATION_RC):
        for key, title, coords, meta in embeds:
            meta_out["embeddings"][key] = meta
            if args.save_embeddings:
                np.save(out / f"embed_{key}.npy", coords.astype(np.float32))
            fig, ax = plt.subplots(figsize=(3.5, 3.0))
            draw_selection(ax, coords, cat)
            axis_labels(ax, key.split("_")[0], meta)
            ax.set_title(("PCA" if key == "pca" else ("t-SNE " if key.startswith("tsne") else "UMAP ") + title if key != "pca" else "PCA"), fontsize=8)
            handles, labels = legend_items()
            fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.98),
                       fontsize=6, ncol=4, handletextpad=0.3, columnspacing=0.8, frameon=False)
            for ext in ("pdf", "png"):
                fig.savefig(out / f"selection_{key}.{ext}", bbox_inches="tight", pad_inches=0.02,
                            dpi=600 if ext == "png" else None)
            plt.close(fig)

        # composite: PCA centered on row 0, t-SNE params on row 1, UMAP params on row 2
        umap_count = len(args.n_neighbors) * len(args.min_dists) if have_umap else 0
        n_cols = max(len(args.perplexities), umap_count, 1)
        n_cols = max(n_cols, 3)
        n_rows = 1 + (1 if args.perplexities else 0) + (1 if have_umap else 0)
        fig = plt.figure(figsize=(3.0 * n_cols + 0.6, 3.4 * n_rows + 0.5), layout="constrained")
        gs = fig.add_gridspec(n_rows, n_cols)

        def fill_row(row, group_key, col_slice):
            group = [e for e in embeds if e[0].startswith(group_key)]
            for col, (key, title, coords, meta) in zip(col_slice, group):
                ax = fig.add_subplot(gs[row, col])
                draw_selection(ax, coords, cat)
                axis_labels(ax, group_key, meta)
                ax.set_title(title, fontsize=8)
            return bool(group)

        pca_cols = range((n_cols - 1) // 2, (n_cols - 1) // 2 + 1)
        fill_row(0, "pca", pca_cols)
        r = 1

        def row_tag(row, text):
            # centered label on the left edge of a filled grid row
            y = 1 - (row + 0.5) / n_rows
            fig.text(0.005, y, text, rotation=90, va="center", ha="left", fontsize=8)

        if args.perplexities:
            fill_row(r, "tsne", range(len(args.perplexities)))
            row_tag(r, "t-SNE")
            r += 1
        if have_umap:
            fill_row(r, "umap", range(umap_count))
            row_tag(r, "UMAP")
            r += 1
        handles, labels = legend_items()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99),
                   fontsize=7, ncol=4, handletextpad=0.3, columnspacing=0.8, frameon=False)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"selection_embeddings_comparison.{ext}", bbox_inches="tight",
                        pad_inches=0.02, dpi=600 if ext == "png" else None)
        plt.close(fig)

        # exclusive selections: same PCA transform, same limits as the full PCA figure
        pca_coords, pca_meta = next((c, m) for k, _, c, m in embeds if k == "pca")
        xlim = (pca_coords[:, 0].min(), pca_coords[:, 0].max())
        ylim = (pca_coords[:, 1].min(), pca_coords[:, 1].max())
        for suffix, grey in (("selection_exclusive_only", False), ("selection_exclusive_overlay", True)):
            fig, ax = plt.subplots(figsize=(3.5, 3.0))
            draw_exclusive(ax, pca_coords, cat, grey)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            axis_labels(ax, "pca", pca_meta)
            for ext in ("pdf", "png"):
                fig.savefig(out / f"{suffix}.{ext}", bbox_inches="tight", pad_inches=0.02,
                            dpi=600 if ext == "png" else None)
            plt.close(fig)

    (out / "embedding_params.json").write_text(json.dumps(meta_out, indent=1) + "\n", encoding="utf-8")
    print(f"Outputs written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
