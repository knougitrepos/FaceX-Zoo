"""CPU regression tests for B3. Synthetic checkpoints and scores only, no inference."""
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from modules import survface_b3_full as supervisor
from modules import survface_b3_full_eval as ev
from modules import survface_b3_full_inputs as src
from modules import survface_b3_full_train as train


def test_frozen_recipe_and_fresh_head(monkeypatch, tmp_path):
    frozen = dict(geometry="resize_only", degradation=train.d.DEGRADATION, head="adaface", arm=train.ARM,
                  implementation=train.d.clean.files_for_protocol(), study_code_sha256=src.sha(train.d.__file__),
                  recipe=train.d.arm_settings("adaface", 3487, 1, train.d.ARMS[train.ARM], 10))
    path = tmp_path / "source.json"
    train.d.write_json(path, frozen)
    monkeypatch.setattr(src, "B3", path)
    r = train.recipe()
    assert r["head_lr"] == .0002 and r["bn_lr"] == r["backbone_lr"] == .0001
    assert (r["classes"], r["images"], r["epochs"], r["batch"]) == (5319, 220888, 40, 64)
    assert train.STEPS == 3452 and src.COUNT % 64 == 24
    assert train.SAVE == (10, 20, 40) and train.EVAL == (10, 40)
    assert train.TARGETS == (.20, .10, .05, .01)
    assert train.REFERENCE == (29.10, 24.15, 19.44, 13.42)
    assert r["weight_decay"] == 0 and r["warmup_epochs"] == 3 and r["dropout"] == .6
    frozen["recipe"]["warmup_epochs"] = 0
    train.d.write_json(path, frozen)
    with pytest.raises(ValueError, match="recipe"):
        train.recipe()


@pytest.mark.parametrize("epoch,scale", [(1,1), (3,1), (4,1), (10,1), (11,.1), (20,.1), (21,.01),
                                          (30,.01), (31,.001), (40,.001)])
def test_lr_and_freeze(epoch, scale):
    r = train.d.arm_settings("adaface", 5319, src.COUNT, train.d.ARMS[train.ARM], 40)
    model = torch.nn.Module()
    model.head = torch.nn.Linear(1, 2, bias=False)
    model.backbone = torch.nn.Module()
    model.backbone.conv = torch.nn.Conv2d(2, 2, 1)
    model.backbone.norm = torch.nn.BatchNorm2d(2)
    model.backbone.bn = torch.nn.BatchNorm1d(2)
    model.backbone.bn.bias.requires_grad_(False)
    opt = train.d.clean.optimizer_for(model, "finetune", r)
    train.d.clean.configure_epoch(model, opt, "finetune", r, epoch)
    assert [g["lr"] for g in opt.param_groups] == train.rates(epoch)
    assert train.rates(epoch) == pytest.approx([.0002 * scale, .0001 * scale, .0001 * scale])
    assert model.backbone.norm.training == model.backbone.norm.weight.requires_grad == (epoch <= 3)
    assert model.backbone.conv.weight.requires_grad == (epoch >= 4)
    assert model.backbone.bn.training and model.backbone.bn.weight.requires_grad
    assert not model.backbone.bn.bias.requires_grad


def dummy_checkpoint(epoch):
    def adam(k):
        return dict(step=k * train.STEPS, exp_avg=torch.zeros(1), exp_avg_sq=torch.ones(1))
    state = {0: adam(epoch), 99: adam(epoch)}
    state.update({n: adam(min(3, epoch)) for n in range(1, 99)})
    if epoch > 3:
        state.update({n: adam(epoch-3) for n in range(100, 183)})
    groups = [dict(lr=lr, weight_decay=0, params=list(params)) for lr, params in
              zip(train.rates(epoch), ([0], range(1, 100), range(100, 183)), strict=True)]
    model = {f"layer{n}.num_batches_tracked": torch.tensor(589104 + min(epoch, 3)*train.STEPS)
             for n in range(49)}
    model["head.kernel"] = torch.zeros(1).expand(1024, 5319)
    model["backbone.bn.num_batches_tracked"] = torch.tensor(589104 + epoch * train.STEPS)
    model["backbone.bn.bias"] = torch.zeros(1024)
    return dict(model=model, epoch=epoch, plan_sha256="same", python_rng=1, torch_rng=1, numpy_rng=1,
                cuda_rng=[1], optimizer=dict(state=state, param_groups=groups))


@pytest.mark.parametrize("epoch", (1, 3, 4, 10, 20, 40))
def test_checkpoint_adam_and_bn(epoch):
    data = dummy_checkpoint(epoch)
    train.check_epoch_state(data, epoch, "same")
    with pytest.raises(ValueError, match="resume"):
        train.check_epoch_state(data, epoch, "other")
    data["optimizer"]["state"][1]["step"] += 1
    with pytest.raises(ValueError, match="Adam update"):
        train.check_epoch_state(data, epoch, "same")
    data["optimizer"]["state"][1]["step"] -= 1
    data["model"]["layer0.num_batches_tracked"] += 1
    with pytest.raises(ValueError, match="BN state"):
        train.check_epoch_state(data, epoch, "same")


def test_corrupt_and_partial_state(tmp_path):
    data = dummy_checkpoint(4)
    data["optimizer"]["state"][100]["exp_avg"][0] = float("inf")
    with pytest.raises(ValueError, match="Invalid values"):
        train.check_epoch_state(data, 4, "same")
    data["model"]["head.kernel"] = torch.zeros((1, 1))
    with pytest.raises(ValueError, match="head shape"):
        train.check_epoch_state(data, 4, "same")
    path = tmp_path / "epoch_01.pt"
    path.write_bytes(b"partial")
    with pytest.raises(ValueError, match="Unverified checkpoint"):
        train.payload(tmp_path, dict(file=path.name, sha256="bad"), 1, "same")
    z = {"epochs": [], "latest": {}, "plan_sha256": "same"}
    train.d.write_json(tmp_path / "progress.json", z)
    with pytest.raises(ValueError, match="progress receipt"):
        train.verified_progress(tmp_path, "same")


def test_no_retraining_or_unapproved_work(tmp_path):
    (tmp_path / "INPUTS_VERIFIED").touch()
    (tmp_path / "B3").mkdir()
    (tmp_path / "B3" / "COMPLETED").touch()
    args = SimpleNamespace(work=tmp_path, output=tmp_path/"report", command="run", keep_raw_results=False)
    with pytest.raises(FileExistsError, match="Existing training"):
        supervisor.run(args)
    args.command = "resume"
    with pytest.raises(ValueError, match="incomplete"):
        supervisor.run(args)
    (tmp_path / "OFFICIAL_COMPLETED.json").touch()
    args.command = "evaluate"
    with pytest.raises(FileExistsError, match="sealed report"):
        supervisor.run(args)
    assert not tmp_path.with_name(tmp_path.name+".lock").exists()
    for epoch in [1, 3, 20, 39, 41]:
        with pytest.raises(ValueError, match="E10 and E40"):
            ev.score_file(tmp_path, epoch)


def test_scan_tracks_role_overlap_and_rejects_changed_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(src, "ROOT", tmp_path)
    monkeypatch.setattr(src, "COUNT", 1)
    (tmp_path / "train").write_bytes(b"x")
    (tmp_path / "unknown").write_bytes(b"x")
    (tmp_path / "registered").write_bytes(b"y")
    train_rows = [("train", "a", 0, "train")]
    expected = [hashlib.sha256(b"x").hexdigest()]
    panel = [("test_registered_probe", "registered"), ("test_unknown_probe", "unknown")]
    checks = src.scan(train_rows, expected, panel)
    assert checks["checked_images"] == 3
    assert checks["duplicate_content"]["train vs test_unknown_probe"] == 1
    assert checks["duplicate_content"]["train vs test_registered_probe"] == 0
    with pytest.raises(ValueError, match="hash changed"):
        src.scan(train_rows, ["bad"], panel)


def test_roc_ties_rank_and_genuine():
    best = np.array([.99, .9, .9, .8, .7, .6, .5, .4, .3, .2], dtype=np.float32)
    genuine = np.array([.9, .92, .95, .99], dtype=np.float32)
    rank = np.array([1, 20, 21, 3])
    row, mask = ev.operating_point(best, genuine, rank, .20)
    assert row["budget"] == 2 and row["fp"] == 1 and row["tp"] == 2
    assert row["threshold_fail"] == row["rank_fail"] == 1
    assert row["threshold"] == np.nextafter(float(best[1]), np.inf)
    assert mask.tolist() == [False, True, False, True]
    assert ev.attainable(best, .20) == {0, 1}
    with pytest.raises(ValueError, match="tie"):
        ev.operating_point(best, genuine, rank, .20, 2)
    with pytest.raises(ValueError, match="Invalid FP"):
        ev.operating_point(best, genuine, rank, .01, 1)
    assert ev.operating_point(best, genuine, rank, .01)[0]["fp"] == 0


def test_conditional_intervals_resample_enrolled_people_together():
    ids = np.array(["first", "first", "first", "second"])
    yes = np.array([True, True, True, False])
    a = ev.interval_columns([yes, yes, ~yes], ids, draws=300)
    assert a.shape == (300, 3)
    assert np.array_equal(a[:, 0], a[:, 1])
    assert set(a[:, 0]) == {0., .75, 1.}
    assert np.all(a[:, 0] + a[:, 2] == 1)
    assert np.array_equal(a, ev.interval_columns([yes, yes, ~yes], ids, draws=300))


def test_receipted_scores_are_reused_without_inference(tmp_path):
    info = {"checkpoints": {"10": {"sha256": "verified"}}}
    path = ev.score_file(tmp_path, 10)
    path.parent.mkdir()
    path.write_bytes(b"a")
    with pytest.raises(FileExistsError, match="unreceipted"):
        ev.infer(tmp_path, None, info, "hash", 10, {})
    receipt = dict(source=dict(checkpoint_sha256="verified", epoch=10, contract_sha256=train.d.digest({})),
                   scores_sha256=src.sha(path))
    train.d.write_json(tmp_path/"evaluation_e10.json", receipt)
    assert ev.infer(tmp_path, None, info, "hash", 10, {}) == receipt
    path.write_bytes(b"b")
    with pytest.raises(ValueError, match="Conflicting"):
        ev.infer(tmp_path, None, info, "hash", 10, {})


def toy_epochs():
    return [dict(epoch=n, loss=10 / n, finite=True, seconds=0.1, images=src.COUNT,
                 batches=train.STEPS, lrs=train.rates(n), feature_frozen=n<=3, bn2d_training=n<=3,
                 bn2d_end_max=589104+min(3,n)*train.STEPS, output_bn_end=589104+n*train.STEPS,
                 output_bias_zero=True, order_sha256=hashlib.sha256(str(n).encode()).hexdigest(),
                 finished_kst="synthetic") for n in range(1, 41)]


@pytest.mark.parametrize("keep", [True, False])
def test_seal_replay_and_raw_retention_with_synthetic_scores(monkeypatch, tmp_path, keep):
    work = tmp_path / "work"
    out = tmp_path / "out"
    (work / "B3").mkdir(parents=True)
    out.mkdir()
    train.d.write_json(work / "input_audit.json", {"status": "synthetic"})
    plan = dict(recipe={}, keep_raw_results=keep, primary_epoch=10, priority_fpir=.01, evaluation_epochs=[10, 40],
                input_audit_sha256=src.sha(work / "input_audit.json"),
                implementation={"clean_benchmarks": src.sha(ev.benchmark.__file__)})
    train.d.write_json(work/"training_plan.json", plan)
    state = dict(epochs=toy_epochs(), checkpoints={str(n): {"sha256": str(n)} for n in train.SAVE})
    train.d.write_json(work / "B3/progress.json", state)
    (work / "B3/COMPLETED").write_text(src.sha(work/"B3/progress.json"), encoding="utf8")
    monkeypatch.setattr(train, "settings", lambda *_: (None, None, plan))
    monkeypatch.setattr(train, "verified_progress", lambda *_: state)
    monkeypatch.setattr(train.d.clean, "make_model", lambda *_: None)
    monkeypatch.setattr(train.d, "set_seed", lambda *_: None)
    monkeypatch.setattr(ev, "NREG", 3000)
    monkeypatch.setattr(ev, "NUNK", 100)
    original = ev.interval_columns
    monkeypatch.setattr(ev, "interval_columns", lambda flags, ids: original(flags, ids, draws=20))
    registered = np.arange(3100) < 3000
    image_ids = np.array([f"q{i}" for i in range(3100)])
    rows = [dict(role="test_registered_probe" if flag else "test_unknown_probe", image_id=image_ids[i],
                 identity_id=str(i)) for i, flag in enumerate(registered)]
    monkeypatch.setattr(ev.benchmark, "evaluation_rows", lambda *_: (None, rows))
    visited = []

    def fake_infer(work, net, checkpoint, key, epoch, contract):
        visited.append(epoch)
        assert net is None and checkpoint == state and key == train.d.digest(plan)
        assert contract["official_epochs"] == [10, 40] and not contract["fixed_calibration"]
        path = ev.score_file(work, epoch)
        path.parent.mkdir(exist_ok=True)
        ranks = np.arange(3100) % 27 + 1
        ranks[~registered] = 0
        best = np.linspace(.99, .01, 100, dtype=np.float32)
        if epoch == 40:
            best[1] = best[0]
        all_best = np.concatenate([np.ones(3000, dtype=np.float32), best])
        genuine = np.linspace(.1, 1., 3100, dtype=np.float32)
        if epoch == 40:
            genuine[:3000] += .01
        genuine[~registered] = np.nan
        np.savez(path, registered=registered, image_ids=image_ids, ranks=ranks, best=all_best, genuine=genuine)
        metrics = ev.benchmark.survface_roc(all_best, genuine, ranks, registered)
        metrics.update(unknown_cos_ge_095=int((best >= np.float32(.95)).sum()))
        return dict(metrics=metrics, seconds=.1, scores_sha256=src.sha(path))

    monkeypatch.setattr(ev, "infer", fake_infer)
    ev.evaluate(work, out, keep)
    assert visited == [10, 40]
    assert all(ev.score_file(work, n).exists() == keep for n in train.EVAL)
    receipt = src.read(work/"OFFICIAL_COMPLETED.json")
    folder = Path(receipt["bundle"])
    assert src.sha(receipt["archive"]) == receipt["archive_sha256"]
    assert ev.archive(folder) == receipt
    assert ev.verify(folder)["counts"] == ev.TABLES
    with (folder/"paired.csv").open(encoding="utf8", newline="") as stream:
        assert [int(r["fp"]) for r in csv.DictReader(stream)] == [20, 10, 5, 0]
    with (folder/"A_origin_roc.csv").open(encoding="utf8", newline="") as stream:
        assert [int(r["fp"]) for r in csv.DictReader(stream) if float(r["target_fpir"]) == .01] == [1, 0]
    with (folder/"B_fixed_status.csv").open(encoding="utf8", newline="") as stream:
        assert all(r["status"] == "unmeasured" and not r["realized_fpir"] for r in csv.DictReader(stream))
    ev.evaluate(work, out, keep)
    assert visited == [10, 40]
    tables = {}
    for name in ev.TABLES:
        with (folder/name).open(encoding="utf8", newline="") as stream:
            tables[name] = list(csv.DictReader(stream))
    tables["paired.csv"][0]["lost_e40"] = "10000"
    with pytest.raises(ValueError, match="paired accounting"):
        ev.check_tables(tables)
    tables["training.csv"][3]["bn2d_training"] = "True"
    with pytest.raises(ValueError, match="training state"):
        ev.check_tables(tables)
    (folder/"summary.md").write_text("modified", encoding="utf8")
    with pytest.raises(ValueError, match="inventory differs"):
        ev.verify(folder)

