"""CPU-only reproduction input, contract, provenance, handoff and recovery checks."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
from zipfile import ZipFile

import pytest
import torch

from modules import reproduce_survface_b3 as r
from modules import reproduction_inputs as inputs
from modules import reproduction_provenance as prov


def prep(root, recorded, *, newline="\r\n", historical_root=None):
    folder = Path(root) / "VGGFace2/processed/demo"
    folder.mkdir(parents=True)
    raw = recorded / "VGGFace2/extracted/official_train_v1"
    destination = recorded / "VGGFace2/processed/demo"
    hist = recorded if historical_root is None else historical_root
    hist_raw = hist / "VGGFace2/extracted/official_train_v1"
    hist_dst = hist / "VGGFace2/processed/demo"
    records, lines = [], []
    hist_records, hist_lines = [], []
    for i in range(2):
        image = folder / f"{i}.png"
        image.write_bytes(bytes([i + 1]))
        digest = r.sha(image)
        row = dict(index=i, source=str(raw / f"{i}.jpg"), label=i, source_sha256="f" * 64,
                   status="prepared", output=str(destination / image.name), output_sha256=digest)
        records.append(json.dumps(row))
        lines.append(f"{(destination / image.name).as_posix()} {i}")
        hrow = dict(row, source=str(hist_raw / f"{i}.jpg"), output=str(hist_dst / image.name))
        hist_records.append(json.dumps(hrow))
        hist_lines.append(f"{(hist_dst / image.name).as_posix()} {i}")
    hashes = {}
    for name, values in (("manifest.jsonl", records), ("train_list.txt", lines)):
        file = folder / name
        file.write_bytes((newline.join(values) + newline).encode("utf-8"))
        hashes[file.stem + "_sha256"] = r.sha(file)
    hist_manifest_hash = hashlib.sha256(("\r\n".join(hist_records) + "\r\n").encode("utf-8")).hexdigest()
    hist_train_hash = hashlib.sha256(("\r\n".join(hist_lines) + "\r\n").encode("utf-8")).hexdigest()
    policy = dict(landmark_archive=str(recorded / "VGGFace2/meta/bb_landmark.tar.gz"), method="test")
    ref_policy = dict(landmark_archive=str(hist / "VGGFace2/meta/bb_landmark.tar.gz"), method="test")
    report = dict(completed=True, failed=0, prepared=2, policy=policy, raw_root=str(raw),
                  source_list_sha256="pin", **hashes)
    (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (folder / "COMPLETED").touch()
    return dict(parent=dict(prepared="VGGFace2/processed/demo", images=2,
                           manifest_hash=hist_manifest_hash, train_hash=hist_train_hash),
                alignment=ref_policy, official_list_sha256="pin", historical_data_root=str(hist))


def _mirror_facex_repo(tmp_path, ref):
    mirror = tmp_path / "facex_repo"
    real_root = Path(__file__).resolve().parents[2]
    files = set(r._repro_tracked_files("parent", ref, real_root)) | set(r._repro_tracked_files("b3", ref, real_root))
    for src in files:
        rel = Path(src).resolve().relative_to(real_root)
        dst = mirror / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return mirror


def _make_sealed_parent_fixture(run_dir, ref, monkeypatch, *, with_provenance=True, keep_raw_results=False,
                                ckpt_tag="abcdef012345"):
    run_dir = Path(run_dir)
    parent_dir = run_dir / "parent"
    parent_dir.mkdir(parents=True, exist_ok=True)
    start = r._start_stage(run_dir, "parent", ref, False, keep_raw_results)
    plan = dict(
        stage="parent",
        seed=8972,
        initial_weights="random",
        recipe=ref["parent"],
        parent_sha256=None,
        keep_raw_results=keep_raw_results,
        implementation=ref["implementation"],
        monitor_inputs=ref["monitor_inputs"],
    )
    (parent_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    plan_sha = r.sha(parent_dir / "plan.json")
    ckpt = parent_dir / f"epoch_24_{ckpt_tag}.pt"
    payload = dict(
        epoch=24,
        completed=True,
        seed=8972,
        backbone_state_dict={"bn.num_batches_tracked": torch.tensor(589104)},
        extra_meta=dict(plan_sha256=plan_sha),
    )
    torch.save(payload, ckpt)
    ckpt_sha = r.sha(ckpt)
    epochs = [dict(epoch=e, **({"zero_shot": {}} if e in (2, 5, 10, 18, 24) else {})) for e in range(1, 25)]
    summary = dict(status="completed", epoch=24, checkpoint=ckpt.name, sha256=ckpt_sha,
                   plan_sha256=plan_sha, parent_sha256=None, keep_raw_results=keep_raw_results, epochs=epochs)
    (parent_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (parent_dir / "COMPLETED").write_text(r.sha(parent_dir / "summary.json"), encoding="utf-8")
    monkeypatch.setattr(r, "verify_parent_checkpoint", lambda p, **kw: (torch.load(p, map_location="cpu", weights_only=False), r.sha(p)))
    if with_provenance:
        prov.write_provenance(
            run_dir / "parent_reproduction_provenance.json",
            r._build_parent_provenance_payload(run_dir, ckpt, ckpt_sha, summary, ref, start),
        )
    return ckpt, ckpt_sha, plan, summary, start


def _make_sealed_b3_fixture(tmp_path, monkeypatch, *, with_provenance=True):
    ref = r.read(r.REFERENCE)
    parent, digest, _, _, _ = _make_sealed_parent_fixture(tmp_path, ref, monkeypatch, with_provenance=True)
    output = tmp_path / "survface_b3_4255"
    train, export = output / "training", output / "export"
    train.mkdir(parents=True)
    export.mkdir()
    monkeypatch.setattr(r.b3, "PARENT_SHA", digest)
    monkeypatch.setattr(r.b3, "train_one", lambda *a, **kw: pytest.fail("unexpected training"))
    monkeypatch.setattr(r.promotion, "export_one", lambda *a, **kw: pytest.fail("unexpected export"))
    plan = dict(
        recipe=ref["b3"],
        seed=8972,
        degradation=ref["degradation"],
        geometry="resize_only",
        parent_sha256=digest,
        cohort_sha256=r.REFERENCE_ROSTER,
        roles_sha256=r.b3.pilot.ROLES_SHA256,
        stage="calibration_study",
        head="adaface",
        arm=r.ARM,
        warmup_source=None,
        implementation=ref["implementation"],
        study_code_sha256=ref["b3_training_code_sha256"],
        keep_raw_results=False,
    )
    (train / "epoch_10.pt").write_bytes(b"e10")
    (export / "backbone.pt").write_bytes(b"export")
    latest = dict(file="epoch_10.pt", sha256=r.sha(train / "epoch_10.pt"))
    state = dict(epochs=[dict(epoch=i) for i in range(1, 11)], latest=latest, checkpoints={"10": latest},
                 plan_sha256=r.b3.digest(plan))
    meta = dict(status="completed", role="calibration_study", head="adaface", arm=r.ARM, epoch=10,
                classes=4255, images=176205, feat_dim=1024, seed=8972, config=list(r.CONFIG),
                parent_sha256=digest, roles_sha256=r.b3.pilot.ROLES_SHA256,
                train_roster_sha256=r.REFERENCE_ROSTER, training_plan_sha256=state["plan_sha256"],
                training_checkpoint_sha256=latest["sha256"], weights_sha256=r.sha(export / "backbone.pt"))
    r.b3.write_json(train / "plan.json", plan)
    for directory, filename, data in ((train, "progress.json", state), (export, "export.json", meta)):
        r.b3.write_json(directory / filename, data)
        (directory / "COMPLETED").write_text(r.sha(directory / filename), encoding="utf-8")
    if with_provenance:
        prov.write_provenance(
            output / "provenance.json",
            dict(
                schema="survface-b3-4255-provenance-v1",
                stage="b3_export",
                run_id=tmp_path.name,
                keep_raw_results=False,
                parent_sha256=digest,
                training_plan_sha256=state["plan_sha256"],
                training_checkpoint_sha256=latest["sha256"],
                weights_sha256=meta["weights_sha256"],
                b3_training_code_sha256=ref["b3_training_code_sha256"],
                export_code_sha256=ref["export_code_sha256"],
                implementation_sha256=r.b3.digest(ref["implementation"]),
            ),
        )
    return output, parent, digest, plan, state, meta


# Regression #1 & #2: Pinned Parent & B3 recipes and implementation hashes
def test_pinned_parent_and_b3_recipes_match_reference():
    ref = r.verify_code_contract(scope="parent")
    assert ref["parent"]["images"] == 3141890
    assert ref["parent"]["classes"] == 8631
    assert ref["parent"]["epochs"] == 24
    assert ref["parent"]["batch"] == 128
    assert ref["parent"]["optimizer"] == "SGD"
    assert ref["parent"]["max_grad_norm"] == 5
    r.verify_code_contract(scope="all")
    assert ref["b3"]["classes"] == 4255
    assert ref["b3"]["images"] == 176205
    assert ref["b3"]["epochs"] == 10
    assert ref["b3"]["batch"] == 64
    assert ref["b3"]["optimizer"] == "Adam"
    assert ref["b3"]["head"] == "adaface"
    assert ref["b3"]["head_lr"] == 0.0002
    assert ref["b3"]["backbone_lr"] == 0.0001
    assert ref["b3"]["bn_lr"] == 0.0001
    assert ref["b3"]["dropout"] == 0.6
    assert ref["b3"]["weight_decay"] == 0


# Regression #3 & #5: New Parent E24 -> B3 linkage and corrupted Parent rejection
def test_new_parent_e24_linkage_and_corrupted_parent_blocked(tmp_path, monkeypatch):
    ref = r.read(r.REFERENCE)
    run_dir = tmp_path / "fresh_run"
    ckpt, ckpt_sha, plan, summary, _ = _make_sealed_parent_fixture(run_dir, ref, monkeypatch, with_provenance=True)
    parent_dir = ckpt.parent
    path, digest, backbone = r.verify_parent_contract(run_dir, ref)
    assert path == ckpt and digest == ckpt_sha and int(backbone["bn.num_batches_tracked"]) == 589104

    # Tamper BN history -> blocked
    bad_payload = dict(
        epoch=24,
        completed=True,
        seed=8972,
        backbone_state_dict={"bn.num_batches_tracked": torch.tensor(12345)},
        extra_meta=dict(plan_sha256=summary["plan_sha256"]),
    )
    torch.save(bad_payload, ckpt)
    summary["sha256"] = r.sha(ckpt)
    (parent_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (parent_dir / "COMPLETED").write_text(r.sha(parent_dir / "summary.json"), encoding="utf-8")
    with pytest.raises(ValueError, match="BN history"):
        r.verify_parent_contract(run_dir, ref)

    # Corrupt checkpoint bytes -> blocked
    ckpt.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        r.verify_parent_contract(run_dir, ref)


# Regression #11: VGGFace2 path relocation, drive move, and Windows 8.3 normalization
def test_path_relocation_and_moved_list(tmp_path):
    root = tmp_path / "moved"
    ref = prep(root, PureWindowsPath("F:/original"))
    listing = inputs.vgg_input(root, ref, run=tmp_path / "run")
    assert listing.read_text(encoding="utf-8").splitlines()[0] == (root.resolve() / "VGGFace2/processed/demo/0.png").as_posix() + " 0"
    other = tmp_path / "regenerated"
    prep(other, PureWindowsPath(other.resolve()), historical_root=PureWindowsPath("F:/original"))
    assert inputs.vgg_input(other, ref, run=tmp_path / "run2").parent == other.resolve() / ref["parent"]["prepared"]
    (other / ref["parent"]["prepared"] / "1.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="image bytes"):
        inputs.vgg_input(other, ref, run=tmp_path / "run2")


# Regression #12: Windows CRLF and simulated POSIX paths + LF + case sensitivity + historical LF
def test_windows_and_simulated_posix_paths_and_newlines(tmp_path):
    hist = PureWindowsPath("F:/original")
    # 1) Simulated POSIX root with LF newlines
    posix_copy = tmp_path / "posix_copy"
    ref = prep(posix_copy, PurePosixPath("/data/face_datasets"), newline="\n", historical_root=hist)
    assert inputs.vgg_input(posix_copy, ref) == posix_copy.resolve() / "VGGFace2/processed/demo/train_list.txt"
    run_dir = tmp_path / "posix_run"
    rewritten = inputs.vgg_input(posix_copy, ref, run=run_dir)
    assert rewritten == run_dir.resolve() / "vgg_train_list.txt"
    assert rewritten.read_text(encoding="utf-8").splitlines()[0] == (posix_copy.resolve() / "VGGFace2/processed/demo/0.png").as_posix() + " 0"

    # 2) POSIX case sensitivity must NOT silently match wrong case
    folder = posix_copy / "VGGFace2/processed/demo"
    entries = [json.loads(ln) for ln in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    entries[0]["source"] = entries[0]["source"].replace("/data/", "/Data/")
    (folder / "manifest.jsonl").write_bytes(("\n".join(json.dumps(e) for e in entries) + "\n").encode("utf-8"))
    report = r.read(folder / "report.json")
    report["manifest_sha256"] = r.sha(folder / "manifest.jsonl")
    (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        inputs.vgg_input(posix_copy, ref)

    # 3) Historical Windows root with LF files still passes via canonical CRLF normalization
    lf_hist = tmp_path / "lf_hist"
    lf_ref = prep(lf_hist, PureWindowsPath(lf_hist.resolve()), newline="\n", historical_root=PureWindowsPath(lf_hist.resolve()))
    assert inputs.vgg_input(lf_hist, lf_ref) == lf_hist.resolve() / "VGGFace2/processed/demo/train_list.txt"


@pytest.mark.parametrize("change", ["label", "path", "policy", "order", "source_hash"])
def test_reject_modified_metadata_even_with_local_report(tmp_path, change):
    ref = prep(tmp_path / "old", PureWindowsPath("F:/original"))
    root = tmp_path / "new"
    prep(root, PureWindowsPath(root.resolve()), historical_root=PureWindowsPath("F:/original"))
    folder = root / ref["parent"]["prepared"]
    report = r.read(folder / "report.json")
    manifest = folder / "manifest.jsonl"
    entries = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    if change == "label":
        entries[0]["label"] = 1
    elif change == "path":
        entries[0]["source"] += ".changed"
    elif change == "policy":
        report["policy"]["method"] = "changed"
    elif change == "order":
        entries.reverse()
    else:
        entries[0]["source_sha256"] = "0" * 64
    manifest.write_text("".join(json.dumps(row) + "\n" for row in entries), encoding="utf-8")
    report["manifest_sha256"] = r.sha(manifest)
    (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        inputs.vgg_input(root, ref)


# Regression #13: Standalone verify-vgg detects missing & corrupted images with summary
def test_verify_vgg_images_pass_missing_and_corrupted(tmp_path):
    root = tmp_path / "vgg"
    ref = prep(root, PureWindowsPath(root.resolve()), historical_root=PureWindowsPath("F:/original"))
    buf = io.StringIO()
    report_out = tmp_path / "verify_report.json"
    ok = inputs.verify_vgg_images(root, ref, progress_every=1, report_path=report_out, stream=buf)
    assert ok["status"] == "passed"
    assert ok["full_verification_completed"] is True
    assert ok["processed_images"] == 2 and ok["verified_images"] == 2 and ok["error_count"] == 0
    assert "[verify-vgg] 2/2" in buf.getvalue()
    assert report_out.is_file()
    with pytest.raises(FileExistsError):
        inputs.verify_vgg_images(root, ref, report_path=report_out)
    with pytest.raises(ValueError, match="nonnegative"):
        inputs.verify_vgg_images(root, ref, progress_every=-1)

    # Missing image + corrupted image
    folder = root / ref["parent"]["prepared"]
    (folder / "0.png").unlink()
    (folder / "1.png").write_bytes(b"tampered")
    bad = inputs.verify_vgg_images(root, ref, progress_every=1, stream=io.StringIO())
    assert bad["status"] == "failed"
    assert bad["full_verification_completed"] is False
    assert bad["error_count"] == 2
    assert bad["errors_by_reason"] == {"missing": 1, "hash_mismatch": 1}
    assert {e["index"] for e in bad["errors"]} == {0, 1}


# Regression #6, #7, #8, #9: 3 consecutive handoff corruption recoveries, idempotency, stale tmp, and tampering rejection
def test_recover_three_times_and_block_tampered_training_or_export(tmp_path, monkeypatch):
    output, _, digest, plan, state, _ = _make_sealed_b3_fixture(tmp_path, monkeypatch)
    # Place a stale interrupted temp file to verify safe handling
    stale_tmp = output / ".handoff.json.aborted.tmp"
    stale_tmp.write_bytes(b"partial")

    handoff = output / "handoff.json"
    for attempt in range(1, 4):
        broken_payload = f'{{"broken": {attempt}'.encode("utf-8")
        handoff.write_bytes(broken_payload)
        # recover must NOT need dataset files (tmp_path has no QMUL-SurvFace)
        r.reproduce(tmp_path, tmp_path, tmp_path, "recover")
        assert r.read(handoff)["parent_sha256"] == digest
        assert r.verify_handoff_contract(handoff)["weights_sha256"] == r.sha(output / "export/backbone.pt")
        assert (output / f"handoff.interrupted.{attempt:03d}.json").read_bytes() == broken_payload

    # All 3 backups preserved and idempotent re-recovery creates no 4th backup
    r.reproduce(tmp_path, tmp_path, tmp_path, "recover")
    assert not (output / "handoff.interrupted.004.json").exists()
    assert stale_tmp.is_file()

    # Regression #6: Tampered backbone rejected
    orig_backbone = (output / "export/backbone.pt").read_bytes()
    (output / "export/backbone.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="backbone"):
        r.reproduce(tmp_path, tmp_path, tmp_path, "recover")
    (output / "export/backbone.pt").write_bytes(orig_backbone)

    # Regression #6: Tampered E10 checkpoint rejected
    orig_e10 = (output / "training/epoch_10.pt").read_bytes()
    (output / "training/epoch_10.pt").write_bytes(b"bad_e10")
    with pytest.raises(ValueError, match="training seal"):
        r.reproduce(tmp_path, tmp_path, tmp_path, "recover")
    (output / "training/epoch_10.pt").write_bytes(orig_e10)

    # Regression #7: Tampered study_code_sha256 in training/plan.json rejected
    bad_plan = dict(plan, study_code_sha256="0" * 64)
    r.b3.write_json(output / "training/plan.json", bad_plan)
    bad_state = dict(state, plan_sha256=r.b3.digest(bad_plan))
    r.b3.write_json(output / "training/progress.json", bad_state)
    (output / "training/COMPLETED").write_text(r.sha(output / "training/progress.json"), encoding="utf-8")
    with pytest.raises(ValueError, match="study_code_sha256"):
        r.reproduce(tmp_path, tmp_path, tmp_path, "recover")
    r.b3.write_json(output / "training/plan.json", plan)
    r.b3.write_json(output / "training/progress.json", state)
    (output / "training/COMPLETED").write_text(r.sha(output / "training/progress.json"), encoding="utf-8")

    # Regression #7: Tampered implementation hash in training/plan.json rejected
    bad_impl_plan = dict(plan, implementation={**plan["implementation"], "clean_training": "0" * 64})
    r.b3.write_json(output / "training/plan.json", bad_impl_plan)
    bad_impl_state = dict(state, plan_sha256=r.b3.digest(bad_impl_plan))
    r.b3.write_json(output / "training/progress.json", bad_impl_state)
    (output / "training/COMPLETED").write_text(r.sha(output / "training/progress.json"), encoding="utf-8")
    with pytest.raises(ValueError, match="implementation"):
        r.reproduce(tmp_path, tmp_path, tmp_path, "recover")
    r.b3.write_json(output / "training/plan.json", plan)
    r.b3.write_json(output / "training/progress.json", state)
    (output / "training/COMPLETED").write_text(r.sha(output / "training/progress.json"), encoding="utf-8")

    # Regression #8: Tampered export_code_sha256 in provenance.json rejected
    bad_prov = r.read(output / "provenance.json")
    bad_prov["export_code_sha256"] = "0" * 64
    prov.write_provenance(output / "provenance.json", bad_prov)
    with pytest.raises(ValueError, match="provenance"):
        r.reproduce(tmp_path, tmp_path, tmp_path, "recover")


# Regression #7 & #8: Live code hash tampering blocked before active execution
def test_live_training_and_export_code_tampering_blocked(monkeypatch):
    ref = r.read(r.REFERENCE)
    bad_train_ref = dict(ref, b3_training_code_sha256="0" * 64)
    with pytest.raises(ValueError, match="training code"):
        r.verify_code_contract(bad_train_ref, scope="b3")
    bad_export_ref = dict(ref, export_code_sha256="0" * 64)
    with pytest.raises(ValueError, match="export code"):
        r.verify_code_contract(bad_export_ref, scope="export")


# Regression #10: Conflicting valid handoff preserved untouched
def test_never_overwrite_valid_conflicting_handoff(tmp_path):
    path = tmp_path / "handoff.json"
    r.publish_handoff(path, {"version": 1})
    with pytest.raises(ValueError, match="Conflicting"):
        r.publish_handoff(path, {"version": 2}, repair=True)
    assert r.read(path) == {"version": 1}
    assert not list(tmp_path.glob("handoff.interrupted.*.json"))


# Regression #14: Retention flag (keep_raw_results) wired into training & provenance
def test_keep_raw_results_flag_and_provenance_capture(tmp_path, monkeypatch):
    seen = {}
    output, parent, digest, plan, state, meta = _make_sealed_b3_fixture(tmp_path, monkeypatch, with_provenance=False)
    monkeypatch.setattr(r, "verify_code_contract", lambda ref=None, scope="all": r.read(r.REFERENCE))
    monkeypatch.setattr(r, "verify_dataset_contract", lambda root, ref=None: (tmp_path, []))

    def fake_train(trained, source, rows, head, arm, cfg, parent_w, **kw):
        seen["keep"] = kw["keep"]
        initial = r.read(output / "source_snapshot/start.json")
        assert initial["scope"] == "resume_only"
        assert initial["keep_raw_results"] is True
        prov.verify_sources(output, initial["git"], "b3")
        updated_plan = dict(plan, keep_raw_results=kw["keep"])
        r.b3.write_json(trained / "plan.json", updated_plan)
        updated_state = dict(state, plan_sha256=r.b3.digest(updated_plan))
        r.b3.write_json(trained / "progress.json", updated_state)
        (trained / "COMPLETED").write_text(r.sha(trained / "progress.json"), encoding="utf-8")
        return updated_state

    def fake_export(exported, trained, st, **kw):
        updated_meta = dict(meta, training_plan_sha256=st["plan_sha256"])
        r.b3.write_json(exported / "export.json", updated_meta)
        (exported / "COMPLETED").write_text(r.sha(exported / "export.json"), encoding="utf-8")
        return updated_meta

    monkeypatch.setattr(r.b3, "train_one", fake_train)
    monkeypatch.setattr(r.promotion, "export_one", fake_export)
    r.reproduce(tmp_path, tmp_path, tmp_path, "b3", resume=True, keep_raw_results=True)
    assert seen["keep"] is True
    handoff = r.read(output / "handoff.json")
    assert handoff["training_keep_raw_results"] is True
    assert handoff["provenance_file"] == "provenance.json"
    recorded_prov = r.read(output / "provenance.json")
    assert recorded_prov["keep_raw_results"] is True
    assert recorded_prov["start_receipt_sha256"] == r.sha(output / "source_snapshot/start.json")
    assert handoff["execution_sources"]["b3"]["scope"] == "resume_only"
    assert "git" in recorded_prov and "runtime" in recorded_prov
    assert recorded_prov["export_code_sha256"] == r.read(r.REFERENCE)["export_code_sha256"]


@pytest.mark.parametrize("file,field", [("train_list.txt", "train_list_sha256"), ("manifest.jsonl", "manifest_sha256")])
def test_standalone_verifier_detects_unpaired_trailing_rows(tmp_path, file, field):
    root = tmp_path / "inputs"
    ref = prep(root, PureWindowsPath(root.resolve()), historical_root=PureWindowsPath("F:/original"))
    folder = root / ref["parent"]["prepared"]
    path = folder / file
    path.write_bytes(path.read_bytes() + path.read_bytes().splitlines(keepends=True)[0])
    report = r.read(folder / "report.json")
    report[field] = r.sha(path)
    (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    result = inputs.verify_vgg_images(root, ref, progress_every=0)
    assert result["status"] == "failed" and result["verified_images"] == 2
    assert result["errors_by_reason"]["length_mismatch"] == 1
    assert result["errors_by_reason"]["count_mismatch"] == 1


def test_snapshot_preserves_first_attempt_and_blocks_drift(tmp_path):
    repo, output = tmp_path / "checkout", tmp_path / "run"
    repo.mkdir()
    source = repo / "training.py"
    source.write_bytes(b"original = 1\n")
    secret = repo / "credential.py"
    secret.write_bytes(b"ignored")
    note = repo / "reproduction/phase.ipynb"
    note.parent.mkdir()
    note.write_text(json.dumps(dict(cells=[dict(cell_type="code", source=["seed = 8972"], outputs=["private"])])))
    info = prov.capture_sources(repo, [source, secret, note], output, "parent")
    assert set(info["tracked_file_sha256"]) == {"training.py", "reproduction/phase.ipynb"}
    path = output / info["snapshot"]["file"]
    from zipfile import ZipFile
    with ZipFile(path) as src:
        assert src.read("training.py") == source.read_bytes()
        assert b"private" not in src.read("reproduction/phase.ipynb")
    source.write_text("original = 2")
    with pytest.raises(ValueError, match="changed since start"):
        prov.verify_sources(output, info, "parent", live_repo=repo)
    with pytest.raises(ValueError, match="contents differ"):
        prov.capture_sources(repo, [source], output, "parent")
    assert r.sha(path) == info["snapshot"]["sha256"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot seal"):
        prov.verify_sources(output, info, "parent")


def test_parent_start_before_work_and_resume_preserves_original_sources(tmp_path):
    ref = r.verify_code_contract()
    initial = r._start_stage(tmp_path, "parent", ref, False, False)
    assert initial["scope"] == "from_start"
    snapshot = tmp_path / "source_snapshot/parent.zip"
    assert r.sha(snapshot) == initial["git"]["snapshot"]["sha256"]
    assert r._start_stage(tmp_path, "parent", ref, True, False) == initial
    with pytest.raises(ValueError, match="resume request"):
        r._start_stage(tmp_path, "parent", ref, True, True)
    path = tmp_path / "source_snapshot/start.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="start receipt"):
        r._finish_stage(tmp_path, "parent", initial)


def test_notebook_verification_and_recovery_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("FACE_MODEL_ROOT", str(tmp_path))
    for name, selection, expected in [
        ("01_clean_v3_parent.ipynb", {"VERIFY_ALL_IMAGES": True}, "verify-vgg"),
        ("01_clean_v3_parent.ipynb", {"RECOVER_PARENT_PROVENANCE": True}, "recover-parent"),
        ("02_survface_adaface_b3.ipynb", {"RECOVER_HANDOFF": True}, "recover"),
    ]:
        cells = r.read(r.REFERENCE.parent / name)["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        calls = []
        namespace = {}
        exec(code[0], namespace)
        namespace.update(selection, cli=lambda phase, *args: calls.append(phase))
        for cell in code[1:]:
            exec(cell, namespace)
        assert calls == [expected]
        calls.clear()
        namespace.update(TRAIN_PARENT=True, TRAIN_B3=True)
        with pytest.raises(ValueError):
            exec(code[1], namespace)
        assert not calls


def _edit_notebook_cell1(nb_path: Path, replacements: dict[str, str]):
    doc = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "".join(doc["cells"][1]["source"])
    for old, new in replacements.items():
        assert old in src, f"Missing expected text in {nb_path.name}: {old}"
        src = src.replace(old, new, 1)
    doc["cells"][1]["source"] = src.splitlines(keepends=True)
    nb_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


def test_notebook_resume_and_finish_allow_notebook_edits_but_block_code_or_recipe_drift(tmp_path, monkeypatch):
    ref = r.verify_code_contract(scope="all")
    mirror = _mirror_facex_repo(tmp_path, ref)
    monkeypatch.setattr(r, "REPO_ROOT", mirror)
    monkeypatch.setattr(r, "REFERENCE", mirror / "fine-tune/notebooks/reproduction/reference_recipe.json")

    nb01 = mirror / "fine-tune/notebooks/reproduction/01_clean_v3_parent.ipynb"
    nb02 = mirror / "fine-tune/notebooks/reproduction/02_survface_adaface_b3.ipynb"
    run_dir = tmp_path / "resume_run"

    # --- 01 Parent: start -> interrupt -> edit & save temp 01 notebook (RESUME_PARENT=True) -> resume -> mid-run save -> finish ---
    from contextlib import nullcontext
    monkeypatch.setattr(r, "verify_code_contract", lambda reference=None, scope="all": ref)
    monkeypatch.setattr(r, "check_panels", lambda root, expected: {"mock": True})
    monkeypatch.setattr(r, "verified_parent_input", lambda root, reference, run: nullcontext())
    monkeypatch.setattr(r.b3.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(r, "verify_parent_checkpoint", lambda p, **kw: (torch.load(p, map_location="cpu", weights_only=False), r.sha(p)))

    def interrupted_parent(root, run, stage, **kw):
        (run / "parent").mkdir(parents=True, exist_ok=True)
        raise KeyboardInterrupt("simulated power loss")

    monkeypatch.setattr(r.clean, "run_stage", interrupted_parent)
    with pytest.raises(KeyboardInterrupt):
        r.reproduce(tmp_path, run_dir, run_dir, "parent", resume=False, keep_raw_results=False)

    start01 = r.read(run_dir / "source_snapshot/start.json")
    assert "fine-tune/notebooks/reproduction/01_clean_v3_parent.ipynb" in start01["git"]["notebook_file_sha256"]
    assert "fine-tune/notebooks/reproduction/01_clean_v3_parent.ipynb" not in start01["git"]["execution_file_sha256"]
    assert start01["git"]["live_integrity_scope"] == "execution_code_and_recipe_only"

    # Actually modify and save temp 01 notebook on disk to enable resume
    _edit_notebook_cell1(nb01, {"TRAIN_PARENT = False": "TRAIN_PARENT = True", "RESUME_PARENT = False": "RESUME_PARENT = True"})
    nb01_code = ["".join(c["source"]) for c in r.read(nb01)["cells"] if c["cell_type"] == "code"]
    calls = []
    ns01 = {}
    exec(nb01_code[0], ns01)
    ns01["cli"] = lambda phase, *extra: calls.append((phase, extra))
    exec(nb01_code[1], ns01)
    exec(nb01_code[2], ns01)
    assert ("parent", ("--resume",)) in calls

    def resumed_parent(root, run, stage, **kw):
        assert kw["resume"] is True
        # Simulate user editing & saving 01 notebook again while training is running
        _edit_notebook_cell1(nb01, {"TRAIN_PARENT = True": "TRAIN_PARENT = False"})
        pdir = run / "parent"
        pdir.mkdir(parents=True, exist_ok=True)
        plan = dict(stage="parent", seed=8972, initial_weights="random", recipe=ref["parent"],
                    parent_sha256=None, keep_raw_results=False, implementation=ref["implementation"],
                    monitor_inputs=ref["monitor_inputs"])
        (pdir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        psha = r.sha(pdir / "plan.json")
        ckpt = pdir / "epoch_24_112233445566.pt"
        torch.save(dict(epoch=24, completed=True, seed=8972,
                        backbone_state_dict={"bn.num_batches_tracked": torch.tensor(589104)},
                        extra_meta=dict(plan_sha256=psha)), ckpt)
        epochs = [dict(epoch=e, **({"zero_shot": {}} if e in (2, 5, 10, 18, 24) else {})) for e in range(1, 25)]
        summary = dict(status="completed", epoch=24, checkpoint=ckpt.name, sha256=r.sha(ckpt),
                       plan_sha256=psha, parent_sha256=None, keep_raw_results=False, epochs=epochs)
        (pdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (pdir / "COMPLETED").write_text(r.sha(pdir / "summary.json"), encoding="utf-8")

    monkeypatch.setattr(r.clean, "run_stage", resumed_parent)
    r.reproduce(tmp_path, run_dir, run_dir, "parent", resume=True, keep_raw_results=False)
    assert (run_dir / "parent_reproduction_provenance.json").is_file()
    _, parent_sha, _ = r.verify_parent_contract(run_dir, ref)
    # Start-time notebook snapshot inside zip still preserves initial RESUME_PARENT = False
    with ZipFile(run_dir / "source_snapshot/parent.zip") as z:
        archived_nb01 = z.read("fine-tune/notebooks/reproduction/01_clean_v3_parent.ipynb").decode("utf-8")
    assert "RESUME_PARENT = False" in archived_nb01

    # --- 02 B3: start -> interrupt -> edit & save temp 02 notebook (RESUME_B3=True) -> resume -> mid-run save -> finish ---
    monkeypatch.setattr(r, "verify_dataset_contract", lambda root, reference=None: (tmp_path, []))
    b3_out = run_dir / "survface_b3_4255"

    def interrupted_b3(*a, **kw):
        (b3_out / "training").mkdir(parents=True, exist_ok=True)
        raise KeyboardInterrupt("simulated b3 interruption")

    monkeypatch.setattr(r.b3, "train_one", interrupted_b3)
    with pytest.raises(KeyboardInterrupt):
        r.reproduce(tmp_path, run_dir, run_dir, "b3", resume=False, keep_raw_results=False)

    # Actually modify and save temp 02 notebook on disk to enable resume
    _edit_notebook_cell1(nb02, {"TRAIN_B3 = False": "TRAIN_B3 = True", "RESUME_B3 = False": "RESUME_B3 = True"})
    nb02_code = ["".join(c["source"]) for c in r.read(nb02)["cells"] if c["cell_type"] == "code"]
    calls02 = []
    ns02 = {}
    exec(nb02_code[0], ns02)
    ns02["cli"] = lambda phase, *extra: calls02.append((phase, extra))
    exec(nb02_code[1], ns02)
    exec(nb02_code[2], ns02)
    assert ("b3", ("--resume",)) in calls02

    def resumed_b3(trained, source, rows, head, arm, cfg, parent_w, **kw):
        # Simulate editing & saving 02 notebook again mid-run
        _edit_notebook_cell1(nb02, {"TRAIN_B3 = True": "TRAIN_B3 = False"})
        trained.mkdir(parents=True, exist_ok=True)
        plan = dict(recipe=ref["b3"], seed=8972, degradation=ref["degradation"], geometry="resize_only",
                    parent_sha256=parent_sha, cohort_sha256=r.REFERENCE_ROSTER, roles_sha256=r.b3.pilot.ROLES_SHA256,
                    stage="calibration_study", head="adaface", arm=r.ARM, warmup_source=None,
                    implementation=ref["implementation"], study_code_sha256=ref["b3_training_code_sha256"],
                    keep_raw_results=kw["keep"])
        (trained / "epoch_10.pt").write_bytes(b"e10-resumed")
        latest = dict(file="epoch_10.pt", sha256=r.sha(trained / "epoch_10.pt"))
        state = dict(epochs=[dict(epoch=i) for i in range(1, 11)], latest=latest, checkpoints={"10": latest},
                     plan_sha256=r.b3.digest(plan))
        r.b3.write_json(trained / "plan.json", plan)
        r.b3.write_json(trained / "progress.json", state)
        (trained / "COMPLETED").write_text(r.sha(trained / "progress.json"), encoding="utf-8")
        return state

    def resumed_export(exported, trained, state, **kw):
        exported.mkdir(parents=True, exist_ok=True)
        (exported / "backbone.pt").write_bytes(b"backbone-resumed")
        meta = dict(status="completed", role="calibration_study", head="adaface", arm=r.ARM, epoch=10,
                    classes=4255, images=176205, feat_dim=1024, seed=8972, config=list(r.CONFIG),
                    parent_sha256=parent_sha, roles_sha256=r.b3.pilot.ROLES_SHA256,
                    train_roster_sha256=r.REFERENCE_ROSTER, training_plan_sha256=state["plan_sha256"],
                    training_checkpoint_sha256=state["latest"]["sha256"], weights_sha256=r.sha(exported / "backbone.pt"))
        r.b3.write_json(exported / "export.json", meta)
        (exported / "COMPLETED").write_text(r.sha(exported / "export.json"), encoding="utf-8")
        return meta

    monkeypatch.setattr(r.b3, "train_one", resumed_b3)
    monkeypatch.setattr(r.promotion, "export_one", resumed_export)
    r.reproduce(tmp_path, run_dir, run_dir, "b3", resume=True, keep_raw_results=False)
    assert r.verify_handoff_contract(b3_out / "handoff.json", ref)["parent_sha256"] == parent_sha
    with ZipFile(b3_out / "source_snapshot/b3.zip") as z:
        archived_nb02 = z.read("fine-tune/notebooks/reproduction/02_survface_adaface_b3.ipynb").decode("utf-8")
    assert "RESUME_B3 = False" in archived_nb02

    # --- Negative checks: changing actual .py module or reference_recipe.json or resume settings MUST block ---
    py_mod = mirror / "fine-tune/modules/reproduce_survface_b3.py"
    orig_py = py_mod.read_bytes()
    py_mod.write_bytes(orig_py + b"\n# drift\n")
    with pytest.raises(ValueError, match="changed since start"):
        r._start_stage(run_dir, "parent", ref, True, False)
    with pytest.raises(ValueError, match="changed since start"):
        r._finish_stage(run_dir, "parent", start01)
    py_mod.write_bytes(orig_py)

    ref_file = mirror / "fine-tune/notebooks/reproduction/reference_recipe.json"
    orig_ref_bytes = ref_file.read_bytes()
    ref_file.write_bytes(orig_ref_bytes + b"\n")
    with pytest.raises(ValueError, match="changed since start"):
        r._start_stage(run_dir, "parent", ref, True, False)
    with pytest.raises(ValueError, match="changed since start"):
        r._finish_stage(run_dir, "parent", start01)
    ref_file.write_bytes(orig_ref_bytes)

    # Mismatched keep_raw_results or parent_sha256 on resume MUST block
    with pytest.raises(ValueError, match="resume request"):
        r._start_stage(b3_out, "b3", ref, True, True, parent_sha=parent_sha)
    with pytest.raises(ValueError, match="resume request"):
        r._start_stage(b3_out, "b3", ref, True, False, parent_sha="0" * 64)


def test_parent_provenance_frontloaded_recovery_live_independence_and_historical_mode(tmp_path, monkeypatch):
    ref = r.verify_code_contract(scope="all")
    mirror = _mirror_facex_repo(tmp_path, ref)
    monkeypatch.setattr(r, "REPO_ROOT", mirror)
    monkeypatch.setattr(r, "REFERENCE", mirror / "fine-tune/notebooks/reproduction/reference_recipe.json")
    monkeypatch.setattr(r, "verify_code_contract", lambda reference=None, scope="all": ref)
    monkeypatch.setattr(r, "verify_dataset_contract", lambda root, reference=None: (tmp_path, []))
    monkeypatch.setattr(r.b3, "train_one", lambda *a, **kw: pytest.fail("B3 training must NOT start on invalid Parent"))
    monkeypatch.setattr(r.clean, "run_stage", lambda *a, **kw: pytest.fail("recover-parent must NOT retrain Parent"))

    # 1) Every missing/corrupted Parent provenance condition blocks verify-parent, plan-b3, AND b3 before training
    def assert_blocked_frontloaded(run_dir):
        for phase in ("verify-parent", "plan-b3", "b3"):
            with pytest.raises((ValueError, FileNotFoundError)):
                r.reproduce(tmp_path, run_dir, run_dir, phase)
        assert not (run_dir / "survface_b3_4255").exists()

    # 1a) Missing parent_reproduction_provenance.json
    r_missing_prov = tmp_path / "missing_prov"
    _make_sealed_parent_fixture(r_missing_prov, ref, monkeypatch, with_provenance=False)
    assert_blocked_frontloaded(r_missing_prov)

    # 1b) Corrupted parent_reproduction_provenance.json
    r_bad_prov = tmp_path / "bad_prov"
    _make_sealed_parent_fixture(r_bad_prov, ref, monkeypatch, with_provenance=True)
    (r_bad_prov / "parent_reproduction_provenance.json").write_bytes(b'{"broken": ')
    assert_blocked_frontloaded(r_bad_prov)

    # 1c) Missing start.json
    r_no_start = tmp_path / "no_start"
    _make_sealed_parent_fixture(r_no_start, ref, monkeypatch, with_provenance=True)
    (r_no_start / "source_snapshot/start.json").unlink()
    assert_blocked_frontloaded(r_no_start)

    # 1d) Corrupted parent.zip (even when provenance is also missing -> exact scenario from P1-2)
    r_bad_zip = tmp_path / "bad_zip"
    _make_sealed_parent_fixture(r_bad_zip, ref, monkeypatch, with_provenance=False)
    (r_bad_zip / "source_snapshot/parent.zip").write_bytes(b"corrupted-zip")
    assert_blocked_frontloaded(r_bad_zip)

    # 1e) Missing parent/COMPLETED
    r_no_done = tmp_path / "no_done"
    _make_sealed_parent_fixture(r_no_done, ref, monkeypatch, with_provenance=True)
    (r_no_done / "parent/COMPLETED").unlink()
    assert_blocked_frontloaded(r_no_done)

    # 2) Explicit recovery succeeds WITHOUT retraining even AFTER live working tree changes
    (mirror / "fine-tune/modules/reproduce_survface_b3.py").write_text("# modified later\n", encoding="utf-8")
    _edit_notebook_cell1(mirror / "fine-tune/notebooks/reproduction/01_clean_v3_parent.ipynb",
                         {"KEEP_RAW_RESULTS = False": "KEEP_RAW_RESULTS = True"})

    # 2a) Recover from missing provenance
    r.reproduce(tmp_path, r_missing_prov, r_missing_prov, "recover-parent")
    assert (r_missing_prov / "parent_reproduction_provenance.json").is_file()
    r.reproduce(tmp_path, r_missing_prov, r_missing_prov, "verify-parent")
    r.reproduce(tmp_path, r_missing_prov, r_missing_prov, "plan-b3")
    # Idempotent 2nd call creates no backup
    _, backup2 = r.recover_parent_provenance(r_missing_prov, ref)
    assert backup2 is None
    assert not list(r_missing_prov.glob("parent_reproduction_provenance.interrupted.*.json"))

    # 2b) Recover from corrupted JSON -> preserves sequential backup
    r.reproduce(tmp_path, r_bad_prov, r_bad_prov, "recover-parent")
    assert (r_bad_prov / "parent_reproduction_provenance.interrupted.001.json").read_bytes() == b'{"broken": '
    r.reproduce(tmp_path, r_bad_prov, r_bad_prov, "verify-parent")

    # 2c) Conflicting valid JSON -> blocked and preserved untouched
    r_conflict = tmp_path / "conflict_prov"
    _make_sealed_parent_fixture(r_conflict, ref, monkeypatch, with_provenance=True)
    bad_valid = r.read(r_conflict / "parent_reproduction_provenance.json")
    bad_valid["parent_checkpoint_sha256"] = "0" * 64
    prov.write_provenance(r_conflict / "parent_reproduction_provenance.json", bad_valid)
    with pytest.raises(ValueError, match="Conflicting"):
        r.recover_parent_provenance(r_conflict, ref)
    assert r.read(r_conflict / "parent_reproduction_provenance.json")["parent_checkpoint_sha256"] == "0" * 64

    # 2d) Corrupted parent.zip or missing start.json -> recover-parent MUST block and NOT write provenance
    with pytest.raises(ValueError):
        r.recover_parent_provenance(r_bad_zip, ref)
    assert not (r_bad_zip / "parent_reproduction_provenance.json").exists()
    with pytest.raises(ValueError):
        r.recover_parent_provenance(r_no_start, ref)

    # 3) Completed normal Parent still passes despite live repo edits above
    r_normal = tmp_path / "normal_completed"
    # Restore mirror briefly to create normal completed parent, then drift mirror again
    shutil.rmtree(mirror)
    mirror = _mirror_facex_repo(tmp_path, ref)
    monkeypatch.setattr(r, "REPO_ROOT", mirror)
    _make_sealed_parent_fixture(r_normal, ref, monkeypatch, with_provenance=True)
    (mirror / "fine-tune/modules/reproduce_survface_b3.py").write_text("# changed post-completion\n", encoding="utf-8")
    r.reproduce(tmp_path, r_normal, r_normal, "verify-parent")
    r.reproduce(tmp_path, r_normal, r_normal, "plan-b3")

    # 4) Historical Parent vs New Parent distinction
    r_hist = tmp_path / "hist_parent"
    pdir = r_hist / "parent"
    pdir.mkdir(parents=True)
    plan = dict(stage="parent", seed=8972, initial_weights="random", recipe=ref["parent"],
                parent_sha256=None, keep_raw_results=False, implementation=ref["implementation"],
                monitor_inputs=ref["monitor_inputs"])
    (pdir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    psha = r.sha(pdir / "plan.json")
    ckpt = pdir / "epoch_24_fedcba000001.pt"
    torch.save(dict(epoch=24, completed=True, seed=8972,
                    backbone_state_dict={"bn.num_batches_tracked": torch.tensor(589104)},
                    extra_meta=dict(plan_sha256=psha)), ckpt)
    hist_digest = r.sha(ckpt)
    epochs = [dict(epoch=e, **({"zero_shot": {}} if e in (2, 5, 10, 18, 24) else {})) for e in range(1, 25)]
    summary = dict(status="completed", epoch=24, checkpoint=ckpt.name, sha256=hist_digest,
                   plan_sha256=psha, parent_sha256=None, keep_raw_results=False, epochs=epochs)
    (pdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (pdir / "COMPLETED").write_text(r.sha(pdir / "summary.json"), encoding="utf-8")
    monkeypatch.setattr(r, "REFERENCE_PARENT", hist_digest)

    # Without explicit --parent-run-id (allow_historical=False) -> BLOCKED
    with pytest.raises(ValueError, match="Historical Parent"):
        r.reproduce(tmp_path, r_hist, r_hist, "verify-parent")
    with pytest.raises(ValueError, match="Historical Parent"):
        r.reproduce(tmp_path, r_hist, r_hist, "plan-b3")
    with pytest.raises(ValueError, match="Historical Parent"):
        r.recover_parent_provenance(r_hist, ref)

    # With explicit separate run_id + --parent-run-id (allow_historical=True) -> PASSES
    fresh_b3_run = tmp_path / "b3_using_hist"
    r.reproduce(tmp_path, fresh_b3_run, r_hist, "verify-parent")
    r.reproduce(tmp_path, fresh_b3_run, r_hist, "plan-b3")

    # Corrupted sidecar inside historical Parent directory -> BLOCKED even with allow_historical=True
    (r_hist / "source_snapshot").mkdir()
    (r_hist / "source_snapshot/parent.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        r.reproduce(tmp_path, fresh_b3_run, r_hist, "verify-parent")
