# Tutorial

1. Prepare an ASE-readable multi-frame trajectory file.
2. Run selection:

```bash
python tda_selector.py your_traj.xyz --n-select 20 --output-dir run1
```

3. Inspect:
- run1/selected_indices.txt
- run1/selected_structures.xyz
- run1/summary.txt

4. Reuse cached features:

```bash
python tda_selector.py your_traj.xyz --n-select 20 --features-cache feats.npy --output-dir run2
```

5. Compare FPS and K-means on the same plot (needs `pip install tda-selector[plot]`):

```bash
python plot_selection_comparison.py your_traj.xyz --n-select 20 --features-cache feats.npy --output compare.pdf
```

The figure is styled for journals (3.5 in single column, 8 pt sans-serif, colour-blind-safe Okabe-Ito colours, vector output for `.pdf`/`.svg`, 600 dpi for raster). It shows the full dataset (grey) in the first two PCA components of the TDA features, with FPS picks (vermillion dots) and K-means picks (blue open squares) overlaid. Use `--figure-width double` for a 7 in figure and `--show-fps-start` to mark the FPS start structure. Add `--cluster-colors` to colour structures by K-means cluster (with `--kmeans-indices`, each structure takes the colour of its nearest K-means pick). To plot existing runs instead of re-selecting, pass `--fps-indices run1/selected_indices.txt --kmeans-indices run_km/selected_indices.txt`.

6. Recover coreset indices from selected `.xyz` files and compare their representativeness (Panel B):

```bash
python analysis/coreset_representativeness.py \
    --original training.extxyz --features feats.npy \
    --kmeans kmeans_run/selected_structures.xyz --fps fps_run/selected_structures.xyz \
    --expected-size 12000 --fig-format pdf
```

Structures are matched exactly (ordered atomic numbers, positions, cell, PBC within `--atol`, default 1e-6 Å); identical duplicates are reported as ambiguous. Nearest-selected distances are computed in the unscaled feature matrix. Outputs go to `analysis/coreset_representativeness/` (indices `.npy`/`.csv`, `matching_report.txt`, `representativeness_summary.csv`, per-configuration distances, ECDF and summary-table figures). The script stops before the distance analysis if any structure is unmatched or the feature rows do not match the dataset.

If the original feature matrix was lost, reconstruct it with the same descriptor settings (defaults shown = CLI defaults) by adding:

```bash
    --features tda_features_reconstructed.npy --reconstruct \
    --max-edge-length 6.0 --resolution 20 20 --bandwidth 0.5
```

Pass `--max-edge-length` etc. to match the original run (check `summary.txt`/log of the selection, or the `tda_perT_sc…_mel…_bw…_res…` output-dir name). Without `--max-atoms-per-species`, reconstruction is deterministic. The report labels the matrix "deterministic reconstruction"; the FPS-order check is the consistency test against the original selections.

7. Compare dimensionality-reduction views of the selections (PCA / t-SNE / UMAP; visualisation only — selection happened in the full TDA space):

```bash
python analysis/selection_embeddings.py \
    --features tda_features_reconstructed.npy \
    --kmeans-indices coreset_representativeness/kmeans_12k_indices.npy \
    --fps-indices coreset_representativeness/fps_12k_indices.npy \
    --output-dir embeddings
```

Splits picks into K-means-only / FPS-only / common (purple). Writes per-embedding `selection_{pca,tsne_perp*,umap_nn*_md*}.{pdf,png}` plus `selection_embeddings_comparison.{pdf,png}` and `embedding_params.json`. Needs `pip install umap-learn` for UMAP; without it UMAP is skipped.
