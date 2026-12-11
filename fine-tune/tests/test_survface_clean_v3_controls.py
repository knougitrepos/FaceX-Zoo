import numpy as np

from modules import survface_clean_v3_controls as control
from modules.survface_clean_v3_promotion import bootstrap_weights, compare, choose_short, combined_settings


def test_dev_roles_strictly_disjoint_on_fixed_source():
    _, train, dev, description = control.dev_cohort()
    assert len(train) == 166432
    assert description["identities"] == {
        "train": 3487, "registered": 256,
        **dict.fromkeys(control.DEV_UNKNOWN_ROLES, 128),
    }
    assert set(r[1] for r in train).isdisjoint(r[1] for r in dev)
    assert all(r[3].startswith("training_set/") for r in [*train, *dev])
    assert sum(r[0] == "probe" for r in dev) == 1536
    assert sum(r[0] == "dev_unknown_eval" for r in dev) == 1024


def test_padding_and_geometric_rejection():
    crop = control.aspect_pad(np.zeros((40, 20, 3), dtype=np.uint8))
    assert crop.shape == (112, 112, 3)
    assert np.all(crop[:, :28] == 128)
    assert np.all(crop[:, 28:84] == 0)
    valid = control.TEMPLATE / 112
    got, reason = control.landmark_affine(valid, 112, 112)
    assert reason == "aligned"
    np.testing.assert_allclose(got, [[1, 0, 0], [0, 1, 0]], atol=1e-12)
    broken = valid.copy()
    broken[2, 1] = .1
    assert control.landmark_affine(broken, 112, 112)[1] == "ordering"
    assert control.landmark_affine(np.full((5, 2), 1.1), 50, 50)[1] == "bounds"


def test_safe_bound_respects_tied_negatives():
    fit = np.array([.9, .9, .1, .1], dtype=np.float32)
    safety = np.array([.8, .8, .7, .6], dtype=np.float32)
    threshold = control.safe_boundary(fit, safety, .25)
    assert int((fit.astype(float) >= threshold).sum()) == 0
    assert int((safety.astype(float) >= threshold).sum()) == 0


def test_epoch_and_combination_never_use_test_performance():
    milestones = set(control.EARLY)
    state = {"epochs": []}
    for epoch in range(1, 11):
        row = {"epoch": epoch}
        if epoch in milestones:
            row.update(development=[dict(target=.1, variant="raw", realized_fpir=.2 if epoch==10 else .09,
                                         tpir=.8 if epoch in (4, 5) else .9 if epoch==10 else .4)],
                       paired_hits={"raw":[True]})
        state["epochs"].append(row)
    assert choose_short(state, "raw") == 4
    result, stop = combined_settings(dict(arm=control.A1, epoch=4), dict(arm="B2_pfld_5pt_fallback"))
    assert result == ("pfld_5pt_fallback", 1e-4, False) and stop == 4
    result, stop = combined_settings(dict(arm="A2_backbone_lr_1e5", epoch=10),
                                     dict(arm="B3_lowres_degradation_aug"))
    assert result == ("resize_only", 1e-5, True) and stop == 10


def test_paired_gate_counts_compare_exact_queries():
    ref = np.array([0, 1, 0, 0] * 20, dtype=bool)
    new = np.array([1, 1, 1, 0] * 20, dtype=bool)
    report = compare(ref, new, bootstrap_weights(np.repeat(np.arange(20), 4)))
    assert report["gained"] == 40 and report["lost"] == 0
    assert report["ci_low_pp"] == report["ci_high_pp"] == 50
