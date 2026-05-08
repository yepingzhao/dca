"""DCA supervised MAE diagnostics and visualization helpers.

Output format aligned with stereo-cell-1m's
``call_backs/xc_plot_stereocell_denoise.py`` reference:

- ``*_detail.csv``: one row per cell with metrics, embeddings and clustering
- ``*_summary.csv``: long-format ``metric / mean / std / median`` table
- ``overview.png``: rows = clustering / metadata, cols = spatial / raw_umap /
  (latent_umap) / denoise_umap
"""

from __future__ import absolute_import, division, print_function

import os

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA


_METADATA_COLUMNS = (
    "mapped_source_dataset",
    "mapped_source_label",
    "mixed_cell_label",
    "is_doublet",
)
_MAPPED_SOURCE_DATASET_KEY = "mapped_source_dataset"
_MAPPED_SOURCE_DATASET_PALETTE = (
    (0.89, 0.10, 0.11, 1.0),
    (0.20, 0.63, 0.17, 1.0),
    (0.12, 0.47, 0.71, 1.0),
    (1.00, 0.50, 0.00, 1.0),
    (0.60, 0.31, 0.64, 1.0),
    (0.89, 0.47, 0.76, 1.0),
    (0.65, 0.34, 0.16, 1.0),
    (0.50, 0.50, 0.50, 1.0),
    (0.74, 0.74, 0.13, 1.0),
    (0.09, 0.75, 0.81, 1.0),
)
_MAX_LEGEND_CATEGORIES = 10
_FORCE_LEGEND_LABELS = {"metadata.mapped_source_dataset"}
_POINT_SIZE = 1.0
_POINT_ALPHA = 0.80


def _as_dense_float32(matrix):
    if sp.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def _matrix_from_raw(raw):
    if raw is None:
        raise ValueError("DCA MAE diagnostics require adata.raw to contain input counts.")
    return raw.X


def _resolve_gene_indices(adata, gene_names):
    gene_names = np.asarray(gene_names, dtype=str)
    if gene_names.ndim != 1 or gene_names.shape[0] == 0:
        raise ValueError("gene_names must be a non-empty one-dimensional array.")
    if pd.Index(gene_names).has_duplicates:
        duplicated = pd.Index(gene_names)[pd.Index(gene_names).duplicated()].unique()
        raise ValueError("gene_names contains duplicate values: %s" % list(duplicated))

    var_names = pd.Index(np.asarray(adata.var_names, dtype=str))
    if var_names.has_duplicates:
        raise ValueError("adata.var_names must be unique for DCA MAE diagnostics.")

    indexer = var_names.get_indexer(gene_names)
    if np.any(indexer < 0):
        missing = gene_names[indexer < 0]
        raise ValueError("DCA MAE gene_names are missing from adata.var_names: %s" % list(missing[:10]))
    return indexer


def _subset_columns(matrix, indices):
    return matrix[:, indices] if sp.issparse(matrix) else np.asarray(matrix)[:, indices]


def compute_dca_mae_metrics(observed, denoised, target, eps=1e-8):
    """Compute per-cell DCA denoise MAE metrics against a clean target."""
    observed = _as_dense_float32(observed)
    denoised = _as_dense_float32(denoised)
    target = _as_dense_float32(target)
    if observed.shape != denoised.shape or observed.shape != target.shape:
        raise ValueError(
            "observed, denoised, and target must have the same shape; "
            "got observed=%s, denoised=%s, target=%s."
            % (observed.shape, denoised.shape, target.shape)
        )
    if observed.ndim != 2:
        raise ValueError("observed, denoised, and target must be 2D matrices.")

    input_mae = np.mean(np.abs(observed - target), axis=1, dtype=np.float32).astype(np.float32)
    remaining_mae = np.mean(np.abs(denoised - target), axis=1, dtype=np.float32).astype(np.float32)
    removed_mae = (input_mae - remaining_mae).astype(np.float32)
    improvement_rate = np.divide(
        removed_mae,
        input_mae,
        out=np.zeros_like(removed_mae, dtype=np.float32),
        where=input_mae > float(eps),
    ).astype(np.float32)
    recon_error = np.mean(
        np.square(denoised - observed), axis=1, dtype=np.float32
    ).astype(np.float32)
    clean_shift_norm = np.linalg.norm(denoised - observed, axis=1).astype(np.float32)
    return pd.DataFrame(
        {
            "input_crosstalk_mae": input_mae,
            "remaining_crosstalk_mae": remaining_mae,
            "removed_crosstalk_mae": removed_mae,
            "denoise_improvement_rate": improvement_rate,
            "denoise_is_improved": improvement_rate > 0.0,
            "recon_error": recon_error,
            "clean_shift_norm": clean_shift_norm,
        }
    )


def _normalize_log1p(matrix):
    values = _as_dense_float32(matrix)
    values = np.clip(values, 0.0, None)
    library_size = values.sum(axis=1, keepdims=True)
    scale = np.divide(
        1e4,
        library_size,
        out=np.zeros_like(library_size, dtype=np.float32),
        where=library_size > 0,
    )
    return np.log1p(values * scale).astype(np.float32)


def _pca_features(matrix, n_components, random_state):
    values = _normalize_log1p(matrix)
    max_components = min(int(n_components), values.shape[0] - 1, values.shape[1])
    if max_components <= 0:
        return np.zeros((values.shape[0], 1), dtype=np.float32)
    if np.allclose(values.var(axis=0), 0.0):
        return np.zeros((values.shape[0], max_components), dtype=np.float32)
    return PCA(n_components=max_components, random_state=random_state).fit_transform(values).astype(np.float32)


def _umap_from_rep(adata, rep, rep_key, neighbors_key, n_neighbors, random_state):
    rep = np.asarray(rep, dtype=np.float32)
    if rep.shape[0] <= 2 or rep.shape[1] < 2:
        embedding = rep[:, :2] if rep.shape[1] >= 1 else np.zeros((rep.shape[0], 2), dtype=np.float32)
        if embedding.shape[1] == 1:
            embedding = np.concatenate(
                [embedding, np.zeros((embedding.shape[0], 1), dtype=embedding.dtype)],
                axis=1,
            )
        return np.asarray(embedding, dtype=np.float32)
    adata.obsm[rep_key] = rep
    neighbors = min(max(2, int(n_neighbors)), int(rep.shape[0]) - 1)
    sc.pp.neighbors(adata, n_neighbors=neighbors, use_rep=rep_key, key_added=neighbors_key)
    sc.tl.umap(adata, neighbors_key=neighbors_key, random_state=random_state)
    return np.asarray(adata.obsm["X_umap"], dtype=np.float32)


def _leiden_from_rep(adata, rep, rep_key, leiden_key, n_neighbors, resolution):
    rep = np.asarray(rep, dtype=np.float32)
    if rep.shape[0] < 2 or rep.shape[1] < 1:
        return np.repeat("0", int(rep.shape[0])).astype(str)
    adata.obsm[rep_key] = rep
    neighbors = min(max(2, int(n_neighbors)), int(rep.shape[0]) - 1)
    neighbors_key = f"{leiden_key}_nn"
    sc.pp.neighbors(adata, n_neighbors=neighbors, use_rep=rep_key, key_added=neighbors_key)
    sc.tl.leiden(
        adata,
        neighbors_key=neighbors_key,
        key_added=leiden_key,
        resolution=float(resolution),
        n_iterations=2,
        directed=False,
    )
    return adata.obs[leiden_key].astype(str).to_numpy()


def _categorical_color_map(categories, label=None):
    unique = list(dict.fromkeys([str(c) for c in categories]))
    if label == "metadata.mapped_source_dataset":
        return {
            cat: _MAPPED_SOURCE_DATASET_PALETTE[idx % len(_MAPPED_SOURCE_DATASET_PALETTE)]
            for idx, cat in enumerate(unique)
        }
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique), 1)))
    return {cat: tuple(colors[idx % len(colors)]) for idx, cat in enumerate(unique)}


def _plot_cell(ax, embedding, values, title, label, continuous):
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    if continuous:
        sc_obj = ax.scatter(
            embedding[:, 0], embedding[:, 1],
            c=np.asarray(values, dtype=np.float32),
            s=_POINT_SIZE, alpha=_POINT_ALPHA, cmap="viridis", linewidths=0,
        )
        plt.colorbar(sc_obj, ax=ax, fraction=0.046, pad=0.02)
        return

    cats = np.asarray(values).astype(str)
    color_map = _categorical_color_map(cats, label=label)
    unique = list(dict.fromkeys(cats.tolist()))
    for cat in unique:
        mask = cats == cat
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            s=_POINT_SIZE, alpha=_POINT_ALPHA,
            color=color_map[cat], label=cat, linewidths=0,
        )
    force_legend = label in _FORCE_LEGEND_LABELS
    if force_legend or len(unique) <= _MAX_LEGEND_CATEGORIES:
        kwargs = dict(fontsize=6 if force_legend else 7,
                      frameon=False, markerscale=3.0,
                      handletextpad=0.3, borderaxespad=0.0)
        if force_legend:
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), **kwargs)
        else:
            ax.legend(loc="best", **kwargs)


def _build_overview(embeddings, color_specs, title="DCA MAE overview"):
    rows = len(color_specs)
    cols = len(embeddings)
    fig, axes = plt.subplots(
        rows, cols, figsize=(5.2 * cols, 4.8 * rows), dpi=120, squeeze=False,
    )
    fig.suptitle(title, fontsize=14)
    for r, spec in enumerate(color_specs):
        for c, (emb_name, emb) in enumerate(embeddings):
            _plot_cell(
                axes[r, c], emb,
                spec["values"],
                f"{emb_name} | {spec['label']}",
                label=spec["label"],
                continuous=bool(spec["continuous"]),
            )
    has_forced = any(s["label"] in _FORCE_LEGEND_LABELS for s in color_specs)
    right = 0.93 if has_forced else 0.99
    fig.tight_layout(rect=(0.01, 0.01, right, 0.97))
    return fig


def _build_summary(detail):
    skip = {"cell_index"}
    rows = []
    for col in detail.columns:
        if col in skip:
            continue
        if col.startswith("x_") or col.startswith("y_"):
            continue
        series = detail[col]
        if pd.api.types.is_bool_dtype(series):
            values = series.astype(np.int64).astype(float)
        elif pd.api.types.is_numeric_dtype(series):
            values = series.astype(float)
        else:
            continue
        rows.append({
            "metric": col,
            "mean": float(values.mean()),
            "std": float(values.std()),
            "median": float(values.median()),
        })
    return pd.DataFrame(rows, columns=["metric", "mean", "std", "median"])


def build_dca_mae_diagnostics(
    adata,
    denoised,
    target_layer,
    gene_names,
    make_viz=False,
    pca_components=50,
    umap_neighbors=15,
    leiden_resolution=1.0,
    random_state=42,
):
    """Build DCA MAE detail/summary tables and (optionally) overview figure."""
    if target_layer not in adata.layers:
        raise ValueError("DCA MAE target layer is missing: adata.layers['%s']." % target_layer)

    gene_indices = _resolve_gene_indices(adata, gene_names)
    observed = _subset_columns(_matrix_from_raw(adata.raw), gene_indices)
    target = _subset_columns(adata.layers[target_layer], gene_indices)
    denoised = _as_dense_float32(denoised)
    if denoised.shape[1] != len(gene_indices):
        raise ValueError(
            "denoised matrix gene dimension (%s) must match gene_names length (%s)."
            % (denoised.shape[1], len(gene_indices))
        )

    metrics = compute_dca_mae_metrics(observed, denoised, target)

    detail = pd.DataFrame(
        {
            "cell_id": np.asarray(adata.obs_names, dtype=str),
            "cell_index": np.arange(int(adata.n_obs), dtype=np.int64),
        }
    )
    for column in _METADATA_COLUMNS:
        if column in adata.obs:
            detail[column] = adata.obs[column].astype(str).to_numpy()

    if "spatial" in adata.obsm:
        spatial = np.asarray(adata.obsm["spatial"], dtype=np.float32)
        if spatial.ndim == 2 and spatial.shape[0] == adata.n_obs and spatial.shape[1] >= 2:
            detail["x_spatial"] = spatial[:, 0]
            detail["y_spatial"] = spatial[:, 1]

    figures = {}
    has_latent = "X_dca" in adata.obsm

    if make_viz:
        work = AnnData(np.zeros((int(adata.n_obs), 1), dtype=np.float32))
        work.obs_names = np.asarray(adata.obs_names, dtype=str)

        observed_pca = _pca_features(observed, pca_components, random_state)
        denoised_pca = _pca_features(denoised, pca_components, random_state)

        raw_umap = _umap_from_rep(work, observed_pca, "X_input_pca",
                                  "input_nn", umap_neighbors, random_state)
        denoise_umap = _umap_from_rep(work, denoised_pca, "X_denoise_pca",
                                      "denoise_nn", umap_neighbors, random_state)
        detail["x_raw_umap"] = raw_umap[:, 0]
        detail["y_raw_umap"] = raw_umap[:, 1]
        detail["x_denoise_umap"] = denoise_umap[:, 0]
        detail["y_denoise_umap"] = denoise_umap[:, 1]

        latent_umap = None
        if has_latent:
            latent_rep = np.asarray(adata.obsm["X_dca"], dtype=np.float32)
            latent_umap = _umap_from_rep(work, latent_rep, "X_latent",
                                         "latent_nn", umap_neighbors, random_state)
            detail["x_latent_umap"] = latent_umap[:, 0]
            detail["y_latent_umap"] = latent_umap[:, 1]

        input_leiden = _leiden_from_rep(work, observed_pca, "X_input_pca",
                                        "input_leiden", umap_neighbors, leiden_resolution)
        detail["input_leiden"] = input_leiden
        if has_latent:
            latent_leiden = _leiden_from_rep(work, np.asarray(adata.obsm["X_dca"], dtype=np.float32),
                                             "X_latent", "latent_leiden",
                                             umap_neighbors, leiden_resolution)
            detail["latent_leiden"] = latent_leiden
        denoise_leiden = _leiden_from_rep(work, denoised_pca, "X_denoise_pca",
                                          "denoise_leiden", umap_neighbors, leiden_resolution)
        detail["denoise_leiden"] = denoise_leiden

    detail = pd.concat([detail, metrics], axis=1)

    summary = _build_summary(detail)

    if make_viz:
        embeddings = []
        if "x_spatial" in detail.columns:
            embeddings.append(("spatial", np.column_stack([detail["x_spatial"], detail["y_spatial"]]).astype(np.float32)))
        embeddings.append(("raw_umap", np.column_stack([detail["x_raw_umap"], detail["y_raw_umap"]]).astype(np.float32)))
        if has_latent:
            embeddings.append(("latent_umap", np.column_stack([detail["x_latent_umap"], detail["y_latent_umap"]]).astype(np.float32)))
        embeddings.append(("denoise_umap", np.column_stack([detail["x_denoise_umap"], detail["y_denoise_umap"]]).astype(np.float32)))

        color_specs = [
            {"label": "structure.input_leiden",
             "values": detail["input_leiden"].to_numpy(), "continuous": False},
        ]
        if has_latent:
            color_specs.append({"label": "structure.latent_leiden",
                                "values": detail["latent_leiden"].to_numpy(), "continuous": False})
        color_specs.append({"label": "structure.denoise_leiden",
                            "values": detail["denoise_leiden"].to_numpy(), "continuous": False})
        if _MAPPED_SOURCE_DATASET_KEY in detail.columns:
            color_specs.append({"label": "metadata.mapped_source_dataset",
                                "values": detail[_MAPPED_SOURCE_DATASET_KEY].to_numpy(),
                                "continuous": False})

        figures["overview"] = _build_overview(embeddings, color_specs)

    return detail, summary, figures


def save_dca_mae_outputs(output_dir, detail, summary, figures=None):
    os.makedirs(output_dir, exist_ok=True)
    detail.to_csv(os.path.join(output_dir, "dca_mae_detail.csv"), index=False)
    summary.to_csv(os.path.join(output_dir, "dca_mae_summary.csv"), index=False)
    for name, figure in (figures or {}).items():
        filename = "overview.png" if name == "overview" else f"dca_mae_{name}.png"
        path = os.path.join(output_dir, filename)
        figure.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(figure)
