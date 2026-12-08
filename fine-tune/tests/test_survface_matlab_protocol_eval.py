"""Unit tests for QMUL official MATLAB SurvFace protocol replication and history preservation."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules import survface_matlab_protocol_eval as mat_eval


def _reference_matlab_script(gallery_feats, gallery_ids, mated_feats, mated_ids, unmated_feats):
    """Direct line-by-line NumPy translation of construct_template.m + test_open_set_face_identification.m."""
    unique_ids = sorted(set(gallery_ids))
    tmpl = np.stack(
        [gallery_feats[np.array(gallery_ids) == uid].mean(axis=0) for uid in unique_ids], axis=0
    )
    query = np.vstack([mated_feats, unmated_feats])
    # Euclidean distance matrix [Q, G]
    diff = query[:, None, :] - tmpl[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))

    n_mated = len(mated_feats)
    scores1 = dist[n_mated:].min(axis=1)
    step = (scores1.max() - scores1.min()) / 1000.0
    thresholds = []
    fpirs = []
    t = scores1.min()
    while t <= scores1.max() + 1e-12 * max(1.0, abs(scores1.max())):
        thresholds.append(t)
        fpirs.append(np.sum(scores1 < t) / len(scores1))
        t += step
    thresholds = np.asarray(thresholds, dtype=np.float64)
    fpirs = np.asarray(fpirs, dtype=np.float64)

    gt_scores = np.empty(n_mated, dtype=np.float64)
    for p in range(n_mated):
        good_idx = unique_ids.index(mated_ids[p])
        row = dist[p]
        index = np.argsort(row, kind="stable")
        pos = np.flatnonzero(index[:20] == good_idx)
        gt_scores[p] = row[good_idx] if len(pos) else 100000.0

    fnirs = np.asarray([1.0 - np.sum(gt_scores < thr) / len(gt_scores) for thr in thresholds])
    order = np.argsort(fpirs, kind="stable")
    fpirs, fnirs, thresholds = fpirs[order], fnirs[order], thresholds[order]

    out = {}
    for target in (0.30, 0.20, 0.10, 0.05, 0.01):
        idx = int(np.argsort(np.abs(fpirs - target), kind="stable")[0])
        out[f"{target:.2f}"] = float(1.0 - fnirs[idx])
    fn = getattr(np, "trapezoid", None) or np.trapz
    return out, float(fn(1.0 - fnirs, fpirs))


def test_matlab_grid_matches_direct_script_translation():
    rng = np.random.default_rng(8972)
    gallery_ids = [f"id_{i:02d}" for i in range(25) for _ in range(4)]
    gallery_raw = rng.normal(size=(100, 16)).astype(np.float32)
    mated_ids = [f"id_{i:02d}" for i in range(25) for _ in range(2)]
    mated_raw = rng.normal(size=(50, 16)).astype(np.float32)
    unmated_raw = rng.normal(size=(80, 16)).astype(np.float32)

    probe_raw = np.vstack([mated_raw, unmated_raw])
    probe_ids = mated_ids + [f"unk_{i}" for i in range(80)]
    registered = np.array([True] * 50 + [False] * 80)

    metrics, _, _ = mat_eval.score_embeddings_all_protocols(
        gallery_raw, gallery_ids, probe_raw, probe_ids, registered, device="cpu", batch_size=17
    )

    gallery_unit = (gallery_raw / np.linalg.norm(gallery_raw, axis=1, keepdims=True)).astype(np.float64)
    mated_unit = (mated_raw / np.linalg.norm(mated_raw, axis=1, keepdims=True)).astype(np.float64)
    unmated_unit = (unmated_raw / np.linalg.norm(unmated_raw, axis=1, keepdims=True)).astype(np.float64)
    ref_unit, auc_unit = _reference_matlab_script(
        gallery_unit, gallery_ids, mated_unit, mated_ids, unmated_unit
    )
    obs_unit = metrics["matlab_unit_unnorm_euclid"]
    assert obs_unit["matlab_auc"] == pytest.approx(auc_unit, abs=1e-12)
    for k, v in ref_unit.items():
        assert obs_unit["matlab_grid"][k]["tpir_at_20"] == pytest.approx(v, abs=1e-12)

    ref_raw, auc_raw = _reference_matlab_script(
        gallery_raw.astype(np.float64),
        gallery_ids,
        mated_raw.astype(np.float64),
        mated_ids,
        unmated_raw.astype(np.float64),
    )
    obs_raw = metrics["matlab_raw_unnorm_euclid"]
    assert obs_raw["matlab_auc"] == pytest.approx(auc_raw, abs=1e-12)
    for k, v in ref_raw.items():
        assert obs_raw["matlab_grid"][k]["tpir_at_20"] == pytest.approx(v, abs=1e-12)


def test_unnormalized_template_suppresses_noisy_hub_gallery_impostors():
    # Identity 0 ("noisy hub"): two nearly opposite blurry vectors whose average points along +x with tiny norm 0.1,
    # whereas re-normalizing inflates it to [1, 0, 0] and creates 0.99 impostor cosine scores!
    gallery_ids = ["hub", "hub", "clean", "clean"]
    theta = np.arccos(0.1)
    gallery_raw = np.array(
        [
            [np.cos(theta), np.sin(theta), 0.0],
            [np.cos(theta), -np.sin(theta), 0.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 10.0],
        ],
        dtype=np.float32,
    )
    # Registered probe belongs to "clean" with moderate cosine ~0.80; 10 unknowns align near +x ("hub" direction).
    mated_probe = np.array([[0.6, 0.0, 0.8]], dtype=np.float32)
    unknowns = np.tile(np.array([[0.99, 0.14106736, 0.0]], dtype=np.float32), (10, 1))
    probe_raw = np.vstack([mated_probe, unknowns])
    probe_ids = ["clean"] + [f"u{i}" for i in range(10)]
    registered = np.array([True] + [False] * 10)

    metrics, norm_stats, _ = mat_eval.score_embeddings_all_protocols(
        gallery_raw, gallery_ids, probe_raw, probe_ids, registered, device="cpu"
    )
    assert norm_stats["unit_mean_before_renorm"]["min"] == pytest.approx(0.1, abs=1e-5)
    # Under re-normalized cosine, all 10 unknowns hit ~0.99 against "hub", pushing FPIR 10% cutoff > 0.80 -> tp = 0.
    assert metrics["unit_mean_renorm_cosine"]["exact_roc"]["0.10"]["tp"] == 0
    # Under QMUL unnormalized Euclidean, "hub" template has norm 0.1 so distance to unknowns is ~0.905 while
    # genuine distance to "clean" (norm 1.0) is sqrt(2 - 1.6) = 0.632 -> tp = 1!
    assert metrics["matlab_unit_unnorm_euclid"]["exact_roc"]["0.10"]["tp"] == 1


def test_raw_mean_norm_cosine_weights_high_norm_gallery_samples():
    # Identity "id0" has one high-norm sharp sample (norm 20 along [0, 1, 0]) and one low-norm noisy sample (norm 1 along [1, 0, 0]).
    gallery_ids = ["id0", "id0", "id1", "id1"]
    gallery_raw = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 20.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )
    probe_raw = np.array([[0.0, 1.0, 0.0]] + [[1.0, 0.0, 0.0]] * 10, dtype=np.float32)
    probe_ids = ["id0"] + [f"u{i}" for i in range(10)]
    registered = np.array([True] + [False] * 10)

    metrics, _, _ = mat_eval.score_embeddings_all_protocols(
        gallery_raw, gallery_ids, probe_raw, probe_ids, registered, device="cpu"
    )
    # Equal unit weighting gives [1, 1, 0]/sqrt(2) -> genuine and unknown both score 0.7071 -> tp = 0.
    assert metrics["unit_mean_renorm_cosine"]["exact_roc"]["0.10"]["tp"] == 0
    # Raw norm-weighted mean gives [1, 20, 0]/sqrt(401) -> genuine scores 0.9988 vs unknown 0.0499 -> tp = 1.
    assert metrics["raw_mean_norm_cosine"]["exact_roc"]["0.10"]["tp"] == 1


def test_prior_history_and_28_protocol_files_untouched():
    data_root = Path("F:/face_datasets")
    clean_dir = Path("F:/models/facex/clean_ucface/clean_mfn1024_s8972_v3")
    if not data_root.exists() or not clean_dir.exists():
        pytest.skip("Workspace datasets/models not mounted")
    report = mat_eval.verify_environment(data_root, clean_dir)
    assert report["protected_files"] == 28
    assert report["pilot1_sha256"] == mat_eval.PRIOR_PILOT1_SHA256
    assert report["pilot2_sha256"] == mat_eval.PRIOR_PILOT2_SHA256
    assert report["matlab_scripts_present"] is True
