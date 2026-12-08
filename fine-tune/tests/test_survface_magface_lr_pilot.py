"""Development scoring, paired inference, epoch transition and recovery checks."""

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules import survface_magface_lr_pilot as pilot
from modules.clean_benchmarks import survface_roc
from modules.clean_training import configure_epoch, optimizer_for


@pytest.fixture
def synthetic_roles(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    roles = data_root / "QMUL-SurvFace" / pilot.ROLE_FILE
    roles.parent.mkdir(parents=True)
    image_counts = dict(a=8, b=8, c=9, d=10, e=11, f=12, g=12, h=7, i=29)
    with roles.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_identity_id", "image_path", "role", "fr_train"))
        for identity, count in reversed(list(image_counts.items())):
            for index in range(count):
                writer.writerow((identity, f"training_set/{identity}/{index}.jpg", "train", "1"))
        for index in range(8):
            writer.writerow(("official", f"test/official/{index}.jpg", "test_gallery", "1"))
            writer.writerow(("excluded", f"training_set/excluded/{index}.jpg", "excluded", "0"))
    monkeypatch.setattr(pilot, "ROLES_SHA256", pilot.compute_sha256(roles))
    monkeypatch.setattr(pilot, "FR_IDENTITIES", len(image_counts))
    monkeypatch.setattr(pilot, "DEV_GROUP_SIZES", {"registered": 2, "unknown": 4})
    monkeypatch.setattr(pilot, "TRAIN_IDENTITIES", 3)
    monkeypatch.setattr(pilot, "TRAIN_IMAGES", 48)
    return data_root


def test_cohort_selects_small_identities_then_shuffles_groups(synthetic_roles, monkeypatch):
    _, cohorts, selection = pilot.load_cohort(synthetic_roles, include_selection=True)
    # The size-12 boundary tie selects g over f. The second hash order mixes sizes.
    expected_ids = dict(registered=["g", "e"], unknown=["a", "c", "b", "d"], train=["f", "h", "i"])
    assert {group: list(dict.fromkeys(row[1] for row in rows)) for group, rows in cohorts.items()} == expected_ids
    assert selection["eligible_identities"] == 8
    assert selection["source_images_per_identity"] == {
        "registered": dict(min=11, median=11.5, max=12),
        "unknown": dict(min=8, median=8.5, max=10),
        "train": dict(min=7, median=12, max=29),
    }
    assert [row[0] for row in cohorts["registered"]] == (["gallery"] * 2 + ["probe"] * 6) * 2
    assert [len(cohorts[group]) for group in ("registered", "unknown", "train")] == [16, 32, 48]
    paths = {group: {row[3] for row in rows} for group, rows in cohorts.items()}
    for group, ids in expected_ids.items():
        assert set(ids).isdisjoint({"official", "excluded"})
        assert len(paths[group]) == len(cohorts[group])
    for first, second in combinations(cohorts, 2):
        assert set(expected_ids[first]).isdisjoint(expected_ids[second])
        assert paths[first].isdisjoint(paths[second])
    assert pilot.load_cohort(synthetic_roles)[1] == cohorts
    monkeypatch.setattr(pilot, "TRAIN_IMAGES", 47)
    with pytest.raises(AssertionError, match="Expected 47 training images, got 48"):
        pilot.load_cohort(synthetic_roles)


def test_pinned_roles_have_expected_development_and_training_counts():
    root = Path("F:/face_datasets")
    if not (root / "QMUL-SurvFace" / pilot.ROLE_FILE).is_file():
        pytest.skip("Pinned SurvFace roles are unavailable")
    _, cohorts = pilot.load_cohort(root)
    assert pilot.cohort_counts(cohorts) == {
        "registered": dict(identities=256, images=2048),
        "unknown": dict(identities=512, images=4096),
        "train": dict(identities=3487, images=166432),
    }
    assert sum(row[0] == "gallery" for row in cohorts["registered"]) == 512
    assert sum(row[0] == "probe" for row in cohorts["registered"]) == 1536
    for first, second in combinations(cohorts, 2):
        for column in (1, 3):
            assert {row[column] for row in cohorts[first]}.isdisjoint(
                row[column] for row in cohorts[second]
            )


def test_development_uses_official_roc_with_conservative_rank_and_cutoff_ties(monkeypatch):
    rows, vectors = [], []
    for label in range(21):
        identity = f"tied_{label:02d}"
        rows.extend(("gallery", identity, label, f"{identity}/{i}") for i in range(2))
        vectors.extend(([.6, 0., .8], [.6, 0., -.8]))
    rows.extend([
        ("gallery", "solo", 21, "solo/0"), ("gallery", "solo", 21, "solo/1"),
        ("probe", "tied_00", 0, "tied_00/2"), ("probe", "solo", 21, "solo/2"),
        ("probe", "solo", 21, "solo/3"),
    ])
    vectors.extend(([0., .6, .8], [0., .6, -.8], [1., 0., 0.], [0., 1., 0.], [0., .8, .6]))
    unknown_scores = [.98, .9, .8, .8, .7] + [.5] * 15
    for label, score in enumerate(unknown_scores):
        rows.append(("unknown", f"unknown_{label}", label, f"unknown_{label}/0"))
        vectors.append([score, 0., np.sqrt(1 - score**2)])

    expected_best = np.array([1., 1., .8, *unknown_scores], dtype=np.float32)
    expected_genuine = np.array([1., 1., .8] + [np.nan] * 20, dtype=np.float32)
    expected_ranks = np.array([21, 1, 1] + [0] * 20, dtype=np.int32)
    expected_registered = np.array([True] * 3 + [False] * 20)
    calls = []

    def check_roc(best, genuine, ranks, registered):
        np.testing.assert_array_equal(best, expected_best)
        np.testing.assert_array_equal(genuine, expected_genuine)
        np.testing.assert_array_equal(ranks, expected_ranks)
        np.testing.assert_array_equal(registered, expected_registered)
        result = survface_roc(best, genuine, ranks, registered)
        calls.append(result)
        return result

    monkeypatch.setattr(pilot, "survface_roc", check_roc)
    metrics, hits, ids = pilot.evaluate_development(vectors, rows)
    assert len(calls) == 1 and metrics["roc"] == calls[0]
    assert list(metrics["roc"]) == ["0.20", "0.10", "0.05", "0.01"]
    assert [point["fp"] for point in metrics["roc"].values()] == [4, 2, 1, 0]
    assert [point["tp"] for point in metrics["roc"].values()] == [2, 1, 1, 1]
    primary = metrics["roc"]["0.10"]
    assert primary["threshold"] == np.nextafter(np.float64(np.float32(.8)), np.inf)
    assert primary["realized_fpir"] == .10
    assert primary["tpir_at_20"] == 1 / 3
    assert primary["rank_failures"] == primary["threshold_failures"] == 1
    assert metrics["rank1"] == metrics["top20_rate"] == 2 / 3
    assert hits.tolist() == [False, True, False] and ids.tolist() == ["tied_00", "solo", "solo"]


def test_bootstrap_is_paired_and_resamples_whole_identities():
    ids = np.repeat(np.arange(2), 3)
    control = np.zeros(6, dtype=bool)
    treatment = np.array([True, True, True, False, False, False])
    result = pilot.paired_bootstrap(control, treatment, ids)
    assert result == (.5, [0.0, 1.0])
    assert pilot.paired_bootstrap(control, treatment, ids) == result
    assert pilot.paired_bootstrap(treatment, treatment, ids) == (0, [0.0, 0.0])
    with pytest.raises(ValueError, match="same number"):
        pilot.paired_bootstrap(control[:-1], treatment[:-1], ids[:-1])


@pytest.mark.parametrize("arm,post_lr", list(pilot.ARMS.items()))
def test_optimizer_and_bn_transition(arm, post_lr):
    backbone = nn.Module()
    backbone.conv = nn.Conv2d(3, 4, 1)
    backbone.bn2d = nn.BatchNorm2d(4)
    backbone.bn = nn.BatchNorm1d(4)
    backbone.bn.bias.requires_grad_(False).zero_()
    model = nn.Module()
    model.backbone = backbone
    model.head = nn.Linear(4, 8)
    settings = pilot.arm_recipe(arm, pilot.TRAIN_IMAGES)
    optimizer = optimizer_for(model, "finetune", pilot.settings_at_epoch(settings, 1))

    assert isinstance(optimizer, torch.optim.Adam)
    for epoch in range(1, 5):
        warm = epoch < 4
        configure_epoch(model, optimizer, "finetune", pilot.settings_at_epoch(settings, epoch), epoch)
        assert [group["lr"] for group in optimizer.param_groups] == [2e-4, 1e-4, 1e-4 if warm else post_lr]
        assert all(group["weight_decay"] == 0.0 for group in optimizer.param_groups)
        assert backbone.bn2d.training is warm
        assert all(p.requires_grad is warm for p in backbone.bn2d.parameters())
        assert all(p.requires_grad is not warm for p in backbone.conv.parameters())
        assert backbone.bn.training and backbone.bn.weight.requires_grad
        assert not backbone.bn.bias.requires_grad and torch.count_nonzero(backbone.bn.bias) == 0
        assert all(p.requires_grad for p in model.head.parameters())
    assert pilot.settings_at_epoch(settings, 10)["backbone_lr"] == post_lr


def test_model_state_hash_uses_tensor_bytes_and_includes_bn_buffers():
    model = nn.BatchNorm1d(2)
    state = model.state_dict()
    reordered = {name: tensor.clone() for name, tensor in reversed(list(state.items()))}
    digest = pilot.model_state_sha256(state)
    assert len(digest) == 64
    assert pilot.model_state_sha256(reordered) == digest
    reordered["num_batches_tracked"].add_(1)
    assert pilot.model_state_sha256(reordered) != digest
    reordered["num_batches_tracked"].sub_(1)
    reordered["weight"].add_(.25)
    assert pilot.model_state_sha256(reordered) != digest


def _recorded_development(tp_at_10, tp_at_20):
    registered_scores = [.85] * tp_at_10 + [.75] * (tp_at_20 - tp_at_10) + [.5] * (12 - tp_at_20)
    unknown_scores = [.98, .9, .8, .8, .7] + [.5] * 15
    best = np.array(registered_scores + unknown_scores, dtype=np.float32)
    genuine = np.array(registered_scores + [np.nan] * 20, dtype=np.float32)
    ranks = np.array([1] * 12 + [0] * 20)
    registered = np.array([True] * 12 + [False] * 20)
    return dict(rank1=1., top20_rate=1., roc=survface_roc(best, genuine, ranks, registered))


def test_epoch3_parity_uses_only_state_hash_and_records_metric_differences():
    control = dict(loss=1, development=_recorded_development(6, 6),
                   model_state_sha256="a" * 64)
    experiment = dict(control, loss=1.01, development=_recorded_development(7, 7))
    assert pilot.epoch3_parity(control, experiment)["passed"]
    assert not pilot.epoch3_parity(control, dict(control, model_state_sha256="b" * 64))["passed"]
    experiment["model_state_sha256"] = "b" * 64
    result = pilot.epoch3_parity(control, experiment)
    assert not result["passed"]
    assert result["model_state_sha256"] == dict(blr_1e4="a" * 64, blr_3e4="b" * 64)
    assert result["experimental_minus_control"]["roc"]["0.10"]["tp"] == 1
    assert result["experimental_minus_control"]["loss"] == pytest.approx(.01)


@pytest.fixture
def simulated_runtime(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test GPU")
    monkeypatch.setattr(pilot, "verify_parent_checkpoint", lambda *a, **k: (
        {"backbone_state_dict": {}}, pilot.PARENT_SHA256,
    ))
    monkeypatch.setattr(pilot, "_pixels", lambda path: np.zeros((1, 1, 3), dtype=np.uint8))


def test_pilot_records_opencv_warning_and_persists_parity_failure(
        synthetic_roles, simulated_runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(pilot.cv2, "__version__", "4.11.0")
    expected_hashes = dict(blr_1e4="a" * 64, blr_3e4="b" * 64)

    def simulate_arm(folder, _settings, _plan_hash, stop_epoch, *_inputs):
        assert stop_epoch == 3
        tp = 6 if folder.name == "blr_1e4" else 7
        return [{}, {}, dict(loss=1, development=_recorded_development(tp, tp),
                             model_state_sha256=expected_hashes[folder.name])], None

    monkeypatch.setattr(pilot, "_run_arm", simulate_arm)
    output = tmp_path / "outputs"
    with pytest.raises(RuntimeError, match="Epoch 3 parity failed"):
        pilot.run_pilot(synthetic_roles, tmp_path / "baseline", output, "run")
    folder = output / "run"
    plan = pilot.read_json(folder / "plan.json")
    assert plan["opencv"] == "4.11.0"
    assert plan["prepared_opencv"] == "5.0.0"
    assert plan["opencv_matches_prepared"] is False
    assert "differs" in plan["opencv_warning"]
    assert plan["evaluation"] == dict(protocol="clean_benchmarks.survface_roc", score="cosine",
                                     threshold_source="development_unknown", fpir_targets=[.20, .10, .05, .01])
    assert plan["development_selection"]["source_images_per_identity"]["registered"]["median"] == 11.5
    parity = pilot.read_json(folder / "epoch3_parity.json")
    assert parity["passed"] is False and parity["model_state_sha256"] == expected_hashes
    assert parity["experimental_minus_control"]["roc"]["0.10"]["tp"] == 1
    assert pilot.read_status(folder)["status"] == "rejected"


@pytest.mark.parametrize("primary_gain", [True, False])
def test_expansion_gate_uses_only_epoch10_at_fpir10(
        primary_gain, synthetic_roles, simulated_runtime, tmp_path, monkeypatch):
    phases = []

    def simulate_arm(folder, _settings, _plan_hash, stop_epoch, _loader, _pixels, dev_rows, *_inputs):
        phases.append((folder.name, stop_epoch))
        treatment = folder.name == "blr_3e4"
        primary_hits = treatment and primary_gain
        # Give the opposite outcome at FPIR 20% to test that it has no vote.
        tp_at_20 = 6 if treatment == primary_gain else 12
        final_metrics = _recorded_development(6 if primary_hits else 0, tp_at_20)
        milestones = {3: _recorded_development(0, 0), 5: _recorded_development(0, 0), 10: final_metrics}
        history = [dict(epoch=i, loss=1.) for i in range(1, stop_epoch + 1)]
        for epoch, metrics in milestones.items():
            if epoch <= stop_epoch:
                history[epoch - 1]["development"] = metrics
        history[2]["model_state_sha256"] = "a" * 64
        if stop_epoch == 3:
            return history, None
        ids = np.array([row[1] for row in dev_rows if row[0] == "probe"])
        hits = np.tile([primary_hits] * 3 + [False] * 3, 2)
        return history, (hits, ids)

    monkeypatch.setattr(pilot, "_run_arm", simulate_arm)
    output = tmp_path / "outputs"
    result = pilot.run_pilot(synthetic_roles, tmp_path / "baseline", output, "run")
    assert phases == [("blr_1e4", 3), ("blr_3e4", 3), ("blr_1e4", 10), ("blr_3e4", 10)]
    assert result["epoch3_parity"]["passed"]
    assert result["pass_gate"] is primary_gain
    gate = result["expansion_gate"]
    assert gate["health_gate_passed"] and gate["epoch3_parity_passed"]
    assert (gate["target_fpir"], gate["bootstrap_replicates"], gate["bootstrap_seed"]) == (.10, 10_000, 8972)
    expected_delta = .5 if primary_gain else 0.
    assert gate["delta_tpir"] == expected_delta and gate["ci95"] == [expected_delta, expected_delta]
    assert pilot.read_status(output / "run") == result


def test_resume_checks_epoch_receipt_hash_and_restores_state(tmp_path):
    torch.manual_seed(45)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    weight = model.weight.detach().clone()
    expected_hash = pilot.model_state_sha256(model.state_dict())
    history = [{"epoch": i} for i in range(1, 4)]
    pilot._commit_epoch(tmp_path, model, optimizer, "plan", history, None)
    assert history[-1]["model_state_sha256"] == expected_hash
    next_rng = torch.rand(3)
    with torch.no_grad():
        model.weight.zero_()
    rows, paired = pilot._restore_epoch(tmp_path, model, optimizer, "plan")
    assert rows == history and paired is None
    assert torch.equal(model.weight, weight) and torch.equal(torch.rand(3), next_rng)
    assert optimizer.state[model.weight]["step"] == 1
    with pytest.raises(ValueError, match="Invalid progress"):
        pilot._restore_epoch(tmp_path, model, optimizer, "different-plan")
    progress_path = tmp_path / "progress.json"
    progress = pilot.read_json(progress_path)
    progress["epochs"][-1]["model_state_sha256"] = "0" * 64
    pilot.atomic_json(progress_path, progress)
    with pytest.raises(ValueError, match="Epoch 3 model state hash"):
        pilot._restore_epoch(tmp_path, model, optimizer, "plan")
    with (tmp_path / "epoch_03.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Checkpoint hash mismatch"):
        pilot._restore_epoch(tmp_path, model, optimizer, "plan")


def test_completed_bundle_is_readable_before_pruning_intermediate_files(tmp_path, synthetic_roles):
    _, _, selection = pilot.load_cohort(synthetic_roles, include_selection=True)
    (tmp_path / "plan.json").write_text(
        json.dumps({"development_selection": selection}), encoding="utf-8",
    )
    row = dict(epoch=3, loss=1., ending_lrs=[], development=_recorded_development(6, 9))
    histories = {arm: [dict(row, epoch=e) for e in pilot.MILESTONES] for arm in pilot.ARMS}
    for arm in pilot.ARMS:
        folder = tmp_path / arm
        folder.mkdir()
        for epoch in (3, 10):
            (folder / f"epoch_{epoch:02d}.pt").write_text("checkpoint")
    summary = pilot._publish(tmp_path, pilot.compute_sha256(tmp_path / "plan.json"), histories,
                             {"passed": True}, {"pass_gate": True}, False)
    assert pilot.read_status(tmp_path) == summary
    with (tmp_path / "epoch_comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(summary["epoch_comparison"]) == 24
    assert {(r["arm"], int(r["epoch"]), float(r["target_fpir"])) for r in rows} == {
        (arm, epoch, fpir) for arm in pilot.ARMS for epoch in pilot.MILESTONES for fpir in (.20, .10, .05, .01)
    }
    assert {r["tpir_at_20"] for r in rows if float(r["target_fpir"]) == .10} == {"0.5"}
    assert {"tp", "rank_failures", "threshold_failures", "threshold", "rank1", "top20_rate"} <= rows[0].keys()
    guide = (tmp_path / "HOW_TO_READ.md").read_text(encoding="utf-8")
    assert selection["rule"] in guide and selection["limitation"] in guide
    assert "| registered | 11 | 11.5 | 12 |" in guide
    for report in ("summary.json", "epoch_comparison.csv", "HOW_TO_READ.md"):
        rendered = (tmp_path / report).read_text(encoding="utf-8")
        assert all(term not in rendered for term in ("fit_fpir", "held-out", "12% 이하"))
    pilot._prune_checkpoints(tmp_path, summary)
    for arm in pilot.ARMS:
        assert not (tmp_path / arm / "epoch_03.pt").exists()
        assert (tmp_path / arm / "epoch_10.pt").exists()
    with (tmp_path / "epoch_comparison.csv").open("a") as stream:
        stream.write("changed")
    with pytest.raises(ValueError, match="Invalid pilot summary bundle"):
        pilot.read_status(tmp_path)

