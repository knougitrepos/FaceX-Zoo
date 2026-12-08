"""Contracts for the independent second SurvFace pilot."""

import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules import survface_early_regime_pilot as early
from modules.backbone_factory import build_backbone
from modules.clean_protocols import HEAD_OPTIONS, LOCAL_VARIANTS
from modules.clean_training import head_config
from modules.model_builder import AdaFace, AM_Softmax
from modules.survface_input_pilot import PilotMagFace


@pytest.fixture(scope="module")
def parent_state():
    return build_backbone({"type": "MobileFaceNet", "feat_dim": 1024, "dropout_rate": 0}).state_dict()


@pytest.mark.parametrize(("arm", "head_name", "post_lr", "head_type"), [
    ("magface_blr_0", "magface", 0.0, PilotMagFace),
    ("magface_blr_1e5", "magface", 1e-5, PilotMagFace),
    ("adaface_blr_1e4", "adaface", 1e-4, AdaFace),
    ("cosface_blr_1e4", "cosface", 1e-4, AM_Softmax),
])
def test_arm_recipe_and_actual_head(arm, head_name, post_lr, head_type, parent_state, monkeypatch):
    settings = early.arm_recipe(arm, 166_432)
    assert settings["head"] == head_name and settings["backbone_lr"] == post_lr
    assert settings["local_head_variant"] == LOCAL_VARIANTS.get(head_name)
    option_keys = set().union(*(options.keys() for options in HEAD_OPTIONS.values()))
    assert option_keys & settings.keys() == HEAD_OPTIONS[head_name].keys()
    assert head_config("finetune", settings) == dict(type=head_name, num_class=3487, **HEAD_OPTIONS[head_name])
    assert {k: settings[k] for k in ("batch", "epochs", "optimizer", "warmup_epochs",
                                      "weight_decay", "head_lr", "bn_lr")} == dict(
        batch=64, epochs=10, optimizer="Adam", warmup_epochs=3, weight_decay=0.0, head_lr=2e-4, bn_lr=1e-4,
    )

    prior_settings = early.prior.arm_recipe("blr_1e4", 166_432)
    for epoch in (1, 2, 3):
        warm = early.prior.settings_at_epoch(settings, epoch)
        if head_name == "magface":
            assert {k: v for k, v in warm.items() if k not in ("head", "local_head_variant")} == {
                k: v for k, v in prior_settings.items() if k != "head"
            }
        assert warm["backbone_lr"] == 1e-4
    assert early.prior.settings_at_epoch(settings, 4)["backbone_lr"] == post_lr

    monkeypatch.setattr(nn.Module, "cuda", lambda self: self)
    early.set_seed(early.SEED)
    model = early.make_model("finetune", settings, parent_state)
    assert isinstance(model.head, head_type)
    if head_name == "magface":
        early.set_seed(early.SEED)
        original = early.make_model("finetune", prior_settings, parent_state)
        assert early.model_state_sha256(model.state_dict()) == early.model_state_sha256(original.state_dict())


def _roc_row(tp, known=1536, unknown=4096):
    points = {}
    for target in (.20, .10, .05, .01):
        fp = int(target * unknown)
        points[f"{target:.2f}"] = dict(
            target_fpir=target, threshold=.6, fp=fp, unknown=unknown, realized_fpir=fp / unknown,
            tp=tp, registered=known, tpir_at_20=tp / known, rank_failures=0, threshold_failures=known - tp,
        )
    return dict(rank1=.5, top20_rate=1., roc=points)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 4, 1)
        self.hidden_bn = nn.BatchNorm2d(4)
        self.relu = nn.PReLU(4)
        self.dropout = nn.Dropout(.6)
        self.bn = nn.BatchNorm1d(4)

    def forward(self, inputs):
        features = self.relu(self.hidden_bn(self.conv(inputs))).mean(dim=(2, 3))
        return self.bn(self.dropout(features))


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = TinyBackbone()
        self.backbone.bn.bias.requires_grad_(False)
        self.head = nn.Linear(4, 4, bias=False)
        nn.init.eye_(self.head.weight)

    def forward(self, inputs, labels):
        return self.head(self.backbone(inputs)), None


class TinyLoader:
    def __init__(self):
        self.dataset = torch.randn(8, 2, 2, 2, generator=torch.Generator().manual_seed(42))
        self.batch_sampler = early.EpochBatchSampler(8, 4, early.SEED)

    def __iter__(self):
        for batch in self.batch_sampler:
            indices = torch.tensor([index for index, _ in batch])
            yield self.dataset[indices], indices % 4

    def __len__(self):
        return len(self.batch_sampler)


def test_zero_lr_features_remain_frozen_through_epoch10_after_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, **kwargs: self)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: None)
    models, optimizers = [], []
    optimizer_for = early.optimizer_for

    def make_model(*args):
        model = TinyModel()
        models.append(model)
        return model

    def build_optimizer(model, stage, settings):
        optimizer = optimizer_for(model, stage, settings)
        optimizers.append(optimizer)

        def inspect_forward(_model, _inputs):
            epoch = inputs["loader"].batch_sampler.epoch
            assert all(not p.requires_grad for p in model.backbone.conv.parameters())
            assert not model.backbone.relu.weight.requires_grad
            assert model.backbone.hidden_bn.training is (epoch <= 3)
            assert all(p.requires_grad is (epoch <= 3) for p in model.backbone.hidden_bn.parameters())
            assert model.backbone.bn.training and model.backbone.bn.weight.requires_grad

        model.register_forward_pre_hook(inspect_forward)
        return optimizer

    monkeypatch.setattr(early, "make_model", make_model)
    monkeypatch.setattr(early, "optimizer_for", build_optimizer)
    monkeypatch.setattr(early, "_evaluate_epoch", lambda *_: (
        _roc_row(1, 2, 20), np.array([True, False]), np.array(["a", "b"]), None,
    ))
    folder = tmp_path / early.ANCHOR_ARM
    settings = early.arm_recipe(early.ANCHOR_ARM, 8)
    inputs = dict(plan_hash="test-plan", loader=TinyLoader(), dev_pixels=None, dev_rows=None,
                  parent=None, seed=early.SEED, keep_raw_results=False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        first, saved_pairs = early._run_arm(folder, settings, 3, **inputs)
        original_bn_hash = early.model_state_sha256(models[0].backbone.hidden_bn.state_dict())
        original_head_hash = early.model_state_sha256(models[0].head.state_dict())
        history, restored_pairs = early._run_arm(folder, settings, 10, **inputs)
    finally:
        torch.set_num_threads(threads)

    assert tuple(row["epoch"] for row in history) == early.MILESTONES
    assert all("development" in row for row in history)
    assert history[:3] == first
    assert early._feature_freeze(history[2], history[-1])["passed"]
    assert original_bn_hash == early.model_state_sha256(models[-1].backbone.hidden_bn.state_dict())
    assert original_head_hash != early.model_state_sha256(models[-1].head.state_dict())
    last = optimizers[-1]
    assert last.param_groups[2]["lr"] == 0.0 and len(last.param_groups[2]["params"]) == 3
    assert all(p.grad is None and p not in last.state for p in last.param_groups[2]["params"])
    assert restored_pairs.keys() == {3, 5, 10}
    np.testing.assert_array_equal(restored_pairs[3][0], saved_pairs[3][0])
    assert early.prior.read_json(folder / "progress.json")["checkpoint"] == "epoch_10.pt"


def test_pinned_prior_completed_bundle_and_lineage(tmp_path):
    folder = Path("F:/models/facex/diagnostics/survface_magface_lr_pilot/magface_lr_ctrl_s8972_v2")
    if not (folder / "COMPLETED").is_file():
        pytest.skip("The pinned first-pilot bundle is unavailable")
    lineage, history = early.verify_prior_pilot(folder)
    assert lineage == dict(prior_pilot_dir=str(folder.resolve()), **early.PRIOR_EVIDENCE)
    assert len(history) == 24
    assert (lineage["prior_magface_ep3_tp10"], lineage["prior_blr_1e4_ep10_tp10"],
            lineage["prior_blr_3e4_ep10_tp10"]) == (144, 25, 49)

    for name in ("summary.json", "plan.json", "epoch_comparison.csv", "HOW_TO_READ.md",
                 "bundle.json", "COMPLETED", "epoch3_parity.json"):
        shutil.copyfile(folder / name, tmp_path / name)
    parity_path = tmp_path / "epoch3_parity.json"
    parity = early.prior.read_json(parity_path)
    parity["model_state_sha256"]["blr_1e4"] = "0" * 64
    early.atomic_json(parity_path, parity)
    with pytest.raises(ValueError, match="unexpected epoch 3 parity"):
        early.verify_prior_pilot(tmp_path)


@pytest.mark.parametrize(("first", "second", "passes"), [("a", "a", True), ("a", "b", False), ("b", "b", False)])
def test_lineage_parity_rejects_even_equal_hashes_if_the_prior_differs(first, second, passes):
    histories = {
        arm: [{}, {}, dict(model_state_sha256=value * 64, development=_roc_row(144))]
        for arm, value in zip(early.MAGFACE_ARMS, (first, second))
    }
    result = early.lineage_parity(histories, dict(prior_epoch3_state_sha256="a" * 64, prior_magface_ep3_tp10=144))
    assert result["passed"] is passes
    assert result["model_state_sha256"] == dict(zip(early.MAGFACE_ARMS, (first * 64, second * 64)))
    assert result["anchor_tp10_matches"]


def test_bonferroni_uses_paired_registered_id_draws():
    ids = np.repeat(np.arange(256), 6)
    anchor, candidate = np.zeros((256, 6), dtype=bool), np.zeros((256, 6), dtype=bool)
    anchor[:50, :2] = True
    candidate[20:200, :1] = True
    result = early.compare_with_anchor(anchor.ravel(), candidate.ravel(), ids)
    per_identity_difference = (candidate.sum(axis=1) - anchor.sum(axis=1)) / 6
    draws = np.random.default_rng(8972).integers(0, 256, size=(10_000, 256))
    means = per_identity_difference[draws].mean(axis=1)
    assert result["delta_tpir"] == pytest.approx(per_identity_difference.mean())
    assert result["ci95"] == pytest.approx(np.quantile(means, [.025, .975]))
    assert result["ci_bonferroni"] == pytest.approx(np.quantile(means, [.003125, .996875]))
    assert result["ci_bonferroni"][0] < result["ci95"][0] < result["ci95"][1] < result["ci_bonferroni"][1]


def test_publication_and_pruning_keep_anchor_earliest_best_and_final(tmp_path, monkeypatch):
    data_root, clean_root, output = (tmp_path / name for name in ("data", "clean", "output"))
    prior_dir = tmp_path / "prior" / "magface_lr_ctrl_s8972_v2"
    prior_dir.mkdir(parents=True)
    early.atomic_json(prior_dir / "plan.json", {"preprocessing": "bicubic", "evaluation": {"protocol": "ROC"}})
    lineage = dict(prior_pilot_dir=str(prior_dir), **early.PRIOR_EVIDENCE)
    prior_rows = []
    for arm in ("blr_1e4", "blr_3e4"):
        for epoch in (3, 5, 10):
            dev = _roc_row(144)
            common = dict(arm=arm, epoch=epoch, loss=1., head_direction_norm=.1, output_bn_weight_l2=4.,
                          rank1=dev["rank1"], top20_rate=dev["top20_rate"])
            prior_rows.extend(dict(common, **point) for point in dev["roc"].values())

    cohorts = dict(
        train=[("train", "train", 0, f"train/{i}") for i in range(8)],
        registered=[("probe", "registered", 0, "registered/0")],
        unknown=[("unknown", "unknown", 0, "unknown/0")],
    )
    monkeypatch.setattr(early, "verify_prior_pilot", lambda folder: (lineage, prior_rows))
    monkeypatch.setattr(early, "_checked_cohort", lambda *args: (data_root, cohorts, {"rule": "pinned"}))
    monkeypatch.setattr(early.prior, "_pixels", lambda path: np.zeros((1, 1, 3), dtype=np.uint8))
    monkeypatch.setattr(early, "verify_parent_checkpoint", lambda *a, **k: (
        {"backbone_state_dict": {}}, early.prior.PARENT_SHA256,
    ))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test device")

    counts = {
        "magface_blr_0": [80, 100, 144, 190, 180, 190, 178, 164, 160, 160],
        "magface_blr_1e5": [80, 100, 144, 190, 240, 230, 220, 210, 200, 190],
        "adaface_blr_1e4": [80, 100, 120, 130, 160, 145, 140, 136, 134, 128],
        "cosface_blr_1e4": [80, 100, 130, 300, 140, 150, 148, 145, 144, 144],
    }
    registered_ids = np.repeat(np.arange(256), 6)
    hit_order = np.arange(1536).reshape(6, 256).T.ravel()
    calls = []

    def simulate_arm(folder, _settings, stop_epoch, **runtime):
        calls.append((folder.name, stop_epoch))
        folder.mkdir(exist_ok=True)
        history, paired = [], {}
        for epoch, tp in enumerate(counts[folder.name][:stop_epoch], 1):
            row = dict(epoch=epoch, loss=1., development=_roc_row(tp), head_direction_norm=.1, output_bn_weight_l2=4.)
            if epoch == 3:
                row["model_state_sha256"] = lineage["prior_epoch3_state_sha256"]
            if folder.name == early.ANCHOR_ARM and epoch in (3, 10):
                row["features"] = dict(sha256="f" * 64, adam_state_entries=0)
            if epoch in (3, 5, 10):
                paired[epoch] = (hit_order < tp, registered_ids)
            history.append(row)
            (folder / f"epoch_{epoch:02d}.pt").write_bytes(f"{folder.name}/{epoch}".encode())
        return history, paired

    monkeypatch.setattr(early, "_run_arm", simulate_arm)
    result = early.run_pilot(data_root, clean_root, prior_dir, output, "run")
    assert calls == [(arm, 3) for arm in early.MAGFACE_ARMS] + [(arm, 10) for arm in early.ARMS]
    assert result["anchor"]["tp"] == 144 and result["anchor"]["tpir_at_20"] == .09375
    assert len(result["anchor_comparisons"]) == 8
    assert result["pass_gate"] and result["feature_freeze"]["passed"]
    assert result["qualifying_candidates"] == [
        dict(arm="magface_blr_0", epoch=5), dict(arm="magface_blr_0", epoch=10),
        dict(arm="adaface_blr_1e4", epoch=5),
    ]
    assert result["trajectory_peaks"]["magface_blr_0"]["best_epoch"] == 4
    assert result["trajectory_peaks"]["magface_blr_0"]["ep10_retention"] == pytest.approx(160 / 190)
    assert result["trajectory_peaks"]["cosface_blr_1e4"]["best_epoch"] == 4

    folder = output / "run"
    assert early.read_status(folder) == result
    assert early.prior.read_json(folder / "plan.json")["prior_pilot_lineage"] == lineage
    assert early.prior.read_json(folder / "lineage_parity.json")["passed"]
    with (folder / "epoch_comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert sum(row["source_run"] == "run" for row in rows) == 160
    assert sum(row["source_run"] == prior_dir.name for row in rows) == 24
    assert len({(row["source_run"], row["arm"], row["epoch"], row["target_fpir"]) for row in rows}) == 184
    assert (folder / "COMPLETED").is_file()
    for arm, epochs in {
        "magface_blr_0": (3, 4, 10), "magface_blr_1e5": (5, 10),
        "adaface_blr_1e4": (5, 10), "cosface_blr_1e4": (4, 10),
    }.items():
        expected = [f"epoch_{epoch:02d}.pt" for epoch in epochs]
        assert sorted(path.name for path in (folder / arm).glob("*.pt")) == expected
        assert early._checkpoint_epochs(arm, result["trajectory_peaks"], True) == early.MILESTONES
    with (folder / "magface_blr_0/epoch_03.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Invalid retained checkpoint"):
        early.read_status(folder)

