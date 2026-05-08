import os

import numpy as np
import scanpy as sc
import scipy.sparse as sp

from dca.mae_viz import (
    build_dca_mae_diagnostics,
    compute_dca_mae_metrics,
    save_dca_mae_outputs,
)


def test_compute_dca_mae_metrics_uses_l1_improvement_rate():
    observed = np.asarray(
        [
            [3.0, 3.0],
            [3.0, 3.0],
            [3.0, 3.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    denoised = np.asarray(
        [
            [1.0, 1.0],
            [3.0, 3.0],
            [5.0, 5.0],
            [0.5, 0.5],
        ],
        dtype=np.float32,
    )
    target = np.asarray(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )

    metrics = compute_dca_mae_metrics(observed, denoised, target)

    assert np.allclose(metrics["input_crosstalk_mae"], [2.0, 2.0, 2.0, 0.0])
    assert np.allclose(metrics["remaining_crosstalk_mae"], [0.0, 2.0, 4.0, 0.5])
    assert np.allclose(metrics["removed_crosstalk_mae"], [2.0, 0.0, -2.0, -0.5])
    assert np.allclose(metrics["denoise_improvement_rate"], [1.0, 0.0, -1.0, 0.0])
    assert metrics["denoise_is_improved"].tolist() == [True, False, False, False]
    assert "recon_error" in metrics.columns
    assert "clean_shift_norm" in metrics.columns


def test_compute_dca_mae_metrics_rejects_shape_mismatch():
    observed = np.zeros((2, 3), dtype=np.float32)
    denoised = np.zeros((2, 2), dtype=np.float32)
    target = np.zeros((2, 3), dtype=np.float32)

    try:
        compute_dca_mae_metrics(observed, denoised, target)
    except ValueError as exc:
        assert "same shape" in str(exc)
    else:
        raise AssertionError("Expected shape mismatch to raise ValueError")


def test_build_dca_mae_diagnostics_supports_sparse_source_and_gene_subset():
    observed = np.asarray(
        [
            [10.0, 20.0, 30.0],
            [1.0, 2.0, 3.0],
        ],
        dtype=np.float32,
    )
    source = np.asarray(
        [
            [9.0, 18.0, 27.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    denoised_subset = np.asarray(
        [
            [18.0, 27.0],
            [1.5, 1.5],
        ],
        dtype=np.float32,
    )
    adata = sc.AnnData(sp.csr_matrix(observed))
    adata.raw = adata.copy()
    adata.layers["source"] = sp.csr_matrix(source)
    adata.obs_names = ["cell_a", "cell_b"]
    adata.var_names = ["gene_a", "gene_b", "gene_c"]
    adata.obs["mapped_source_label"] = ["type_a", "type_b"]
    adata.obsm["spatial"] = np.asarray([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)

    detail, summary, figures = build_dca_mae_diagnostics(
        adata,
        denoised_subset,
        target_layer="source",
        gene_names=np.asarray(["gene_b", "gene_c"]),
        make_viz=False,
        pca_components=2,
        random_state=0,
    )

    assert detail["cell_id"].tolist() == ["cell_a", "cell_b"]
    assert detail["mapped_source_label"].tolist() == ["type_a", "type_b"]
    assert np.allclose(detail["x_spatial"], [0.0, 2.0])
    assert np.allclose(detail["input_crosstalk_mae"], [2.5, 1.5])
    assert np.allclose(detail["remaining_crosstalk_mae"], [0.0, 0.5])
    assert np.allclose(detail["denoise_improvement_rate"], [1.0, 2.0 / 3.0])

    assert list(summary.columns) == ["metric", "mean", "std", "median"]
    metrics_in_summary = set(summary["metric"].tolist())
    for name in (
        "input_crosstalk_mae",
        "remaining_crosstalk_mae",
        "removed_crosstalk_mae",
        "denoise_improvement_rate",
        "denoise_is_improved",
        "recon_error",
        "clean_shift_norm",
    ):
        assert name in metrics_in_summary

    improved_row = summary[summary["metric"] == "denoise_is_improved"].iloc[0]
    assert 0.0 <= improved_row["mean"] <= 1.0
    assert "x_latent_umap" not in detail.columns
    assert figures == {}


def test_build_dca_mae_diagnostics_rejects_missing_target_layer():
    adata = sc.AnnData(np.ones((2, 2), dtype=np.float32))
    adata.raw = adata.copy()

    try:
        build_dca_mae_diagnostics(
            adata,
            np.ones((2, 2), dtype=np.float32),
            target_layer="source",
            gene_names=np.asarray(["0", "1"]),
        )
    except ValueError as exc:
        assert "layers['source']" in str(exc)
    else:
        raise AssertionError("Expected missing target layer to raise ValueError")


def test_save_dca_mae_outputs_writes_csv_files(tmpdir):
    metrics = compute_dca_mae_metrics(
        np.asarray([[2.0, 2.0]], dtype=np.float32),
        np.asarray([[1.0, 1.0]], dtype=np.float32),
        np.asarray([[1.0, 1.0]], dtype=np.float32),
    )
    summary = metrics.mean(numeric_only=True).to_frame().T

    save_dca_mae_outputs(str(tmpdir), metrics, summary, figures={})

    assert os.path.exists(os.path.join(str(tmpdir), "dca_mae_detail.csv"))
    assert os.path.exists(os.path.join(str(tmpdir), "dca_mae_summary.csv"))
