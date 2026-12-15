"""Notebook entry point for clean_v3 Parent -> AdaFace B3 E10, 4,255 IDs."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from . import clean_training as clean
from . import survface_clean_v3_controls as b3
from . import survface_clean_v3_promotion as promotion
from .alignment_resume import recovery_lock
from .checkpoint_manager import compute_sha256 as sha, verify_parent_checkpoint
from .reproduction_inputs import check_panels, verified_parent_input, verify_vgg_images, vgg_input
from .reproduction_provenance import capture_sources, collect_runtime_info, kst_now_iso, verify_sources, write_provenance
from .shared_storage import artifact_lock

ARM = "B3_lowres_degradation_aug"
CONFIG = ("resize_only", .0001, True)
REFERENCE_PARENT = "d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c"
REFERENCE_ROSTER = "7d71e1168ec718223850c30f47002ca9d22d893510aea98464d400fcbf90a5d8"
REFERENCE_WEIGHTS = "970b7165eb1fdeb42151ccb21fccfe93811722b58647131b473529a887a5f148"
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
REFERENCE = HERE.parent / "notebooks/reproduction/reference_recipe.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_interrupted_backup(path: Path, raw_bytes: bytes) -> Path:
    index = 1
    while True:
        backup = path.with_name(f"{path.stem}.interrupted.{index:03d}{path.suffix}")
        try:
            with backup.open("xb") as stream:
                stream.write(raw_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            return backup
        except FileExistsError:
            index += 1


def publish_handoff(path, value, *, repair=False):
    path = Path(path)
    if path.exists():
        try:
            previous = read(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not repair:
                raise
        else:
            if previous != value:
                raise ValueError("Conflicting handoff; preserve it for inspection")
            return None
    backup_path = None
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if read(temp) != value:
                raise ValueError("Failed to verify handoff")
            if path.exists():
                if not repair:
                    raise FileExistsError(path)
                # Preserve each interrupted receipt with a sequential filename before atomic replacement.
                backup_path = _write_interrupted_backup(path, path.read_bytes())
                temp.replace(path)
            else:
                temp.rename(path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)
    return backup_path


def normalized_b3_recipe(recipe: dict) -> dict:
    """Match the six integer-valued JSON fields in reference_recipe.json.

    Never use this representation for file seals or the full training plan UID.
    """
    if not isinstance(recipe, dict) or not isinstance(recipe.get("augmentation"), dict):
        raise ValueError("Missing B3 training recipe or augmentation")
    result = dict(recipe, augmentation=dict(recipe["augmentation"]))
    for key in ("scale", "l_a", "u_a", "lamda", "weight_decay", "rotation_degrees"):
        section = result["augmentation"] if key == "rotation_degrees" else result
        value = section.get(key)
        if type(value) is float and value.is_integer():
            section[key] = int(value)
        elif type(value) is not int:
            raise ValueError(f"Expected an integer-valued B3 recipe field: {key}")
    return result


def verify_code_contract(reference=None, *, scope="all"):
    ref = read(REFERENCE) if reference is None else reference
    if scope in ("all", "parent"):
        if clean.recipe("parent") != ref["parent"] or clean.files_for_protocol() != ref["implementation"]:
            raise ValueError("Parent recipe or training implementation differs from the pinned contract")
    if scope in ("all", "b3"):
        if b3.ARMS[ARM] != CONFIG or b3.DEGRADATION != ref["degradation"]:
            raise ValueError("B3 geometry or degradation drift")
        if sha(b3.__file__) != ref["b3_training_code_sha256"]:
            raise ValueError("Pinned B3 training code changed")
        recipe = b3.arm_settings("adaface", 4255, 176205, CONFIG, 10)
        if b3.digest(normalized_b3_recipe(recipe)) != b3.digest(ref["b3"]):
            raise ValueError("B3 optimizer, schedule or other recipe drift")
    if scope in ("all", "b3", "export"):
        if sha(promotion.__file__) != ref["export_code_sha256"]:
            raise ValueError("Pinned B3 export code changed")
    return ref


def verify_dataset_contract(root, reference=None):
    b3.DATA = Path(root).resolve()
    source, rows = b3.full_cohort()
    if b3.digest(rows) != REFERENCE_ROSTER:
        raise ValueError("B3 image order, labels or roster differ")
    return source, rows


def contracts(root):
    ref = verify_code_contract(scope="all")
    return verify_dataset_contract(root, ref)


def prepare_vggface2(root):
    """Build official landmark crops only when the prepared directory is absent."""
    from .alignment import ProvidedLandmarkAligner
    from .alignment_resume import resume_alignment

    root = Path(root).resolve()
    reference = read(REFERENCE)
    source = root / "VGGFace2/protocols/official_train_v1/train_list.txt"
    raw = root / "VGGFace2/extracted/official_train_v1"
    archive = root / "VGGFace2/meta/bb_landmark.tar.gz"
    out = root / reference["parent"]["prepared"]
    if out.exists():
        raise FileExistsError(f"Existing prepared directory is never overwritten: {out}")
    policy = dict(reference["alignment"], landmark_archive=str(archive))
    if sha(source) != reference["official_list_sha256"] or sha(archive) != policy["landmark_archive_sha256"]:
        raise ValueError("Official VGGFace2 roster or landmark archive differs")
    import cv2
    import skimage
    if (cv2.__version__, skimage.__version__) != (policy["opencv"], policy["skimage"]):
        raise ValueError("Use the pinned preprocessing versions")
    if not raw.is_dir():
        raise FileNotFoundError(f"Extract the licensed official train archive first: {raw}")
    if sha(HERE / "alignment.py") != policy["adapter_sha256"] or any(
        sha(REPO_ROOT / "face_sdk" / name) != digest for name, digest in policy["source_hashes"].items()
    ):
        raise ValueError("Alignment source drift")
    aligner = ProvidedLandmarkAligner(REPO_ROOT, raw, policy, out.parent / ".repro_landmark_cache")
    try:
        resume_alignment(source, raw, out, aligner)
    finally:
        aligner.close()
    return vgg_input(root, reference)


def _verify_parent_training_artifacts(run, ref, *, allow_historical=False):
    run = Path(run)
    checkpoint, summary = clean.final_artifact(run / "parent", expected_recipe=ref["parent"])
    plan = read(checkpoint.parent / "plan.json")
    digest = sha(checkpoint)
    is_historical = digest == REFERENCE_PARENT
    valid_impls = (
        (ref["implementation"], ref.get("parent_historical_implementation", ref["implementation"]))
        if is_historical else (ref["implementation"],)
    )
    if (plan["seed"] != b3.SEED or plan["initial_weights"] != "random" or summary["epoch"] != 24
            or plan.get("parent_sha256") is not None
            or plan["stage"] != "parent" or plan["implementation"] not in valid_impls
            or plan["monitor_inputs"] != ref["monitor_inputs"]):
        raise ValueError("Expected clean_v3 E24 trained from random initialization with seed 8972")
    payload, _ = verify_parent_checkpoint(str(checkpoint), expected_hash=digest,
                                          expected_seed=b3.SEED, target_epoch=24, require_completed=True)
    if payload.get("epoch") != 24 or payload["extra_meta"]["plan_sha256"] != summary["plan_sha256"]:
        raise ValueError("Parent checkpoint training plan mismatch")
    backbone = payload["backbone_state_dict"]
    if int(backbone["bn.num_batches_tracked"]) != 589104:
        raise ValueError("Unexpected Parent optimizer/BN history")
    return checkpoint, digest, backbone, plan, summary, is_historical


def _verify_parent_start_evidence(run, plan, summary, ref):
    run = Path(run)
    start_path = run / "source_snapshot/start.json"
    zip_path = run / "source_snapshot/parent.zip"
    if not start_path.is_file() or not zip_path.is_file():
        raise ValueError("Missing Parent execution source snapshot (start.json or parent.zip)")
    start = read(start_path)
    keep = start.get("keep_raw_results")
    exec_cfg = start.get("runtime", {}).get("execution", {})
    exec_settings = exec_cfg.get("settings", {})
    if (start.get("stage") != "parent" or start.get("parent_sha256") is not None
            or start.get("scope") not in ("from_start", "resume_only")
            or type(keep) is not bool
            or ("keep_raw_results" in plan and plan["keep_raw_results"] is not keep)
            or ("keep_raw_results" in summary and summary["keep_raw_results"] is not keep)
            or exec_cfg.get("seed") != b3.SEED
            or exec_cfg.get("batch_size") != ref["parent"]["batch"]
            or exec_settings.get("phase") != "parent"
            or exec_settings.get("keep_raw_results") is not keep):
        raise ValueError("Parent execution start receipt does not match clean_v3 E24 contract")
    verify_sources(run, start["git"], "parent", live_repo=None)
    tracked = start["git"]["tracked_file_sha256"]
    for key, expected_sha in ref["implementation"].items():
        rel = key if "/" in key else f"fine-tune/modules/{key}.py"
        if tracked.get(rel) != expected_sha:
            raise ValueError(f"Archived Parent implementation mismatch: {rel}")
    required_repro = (
        "fine-tune/modules/reproduce_survface_b3.py",
        "fine-tune/modules/reproduction_inputs.py",
        "fine-tune/modules/reproduction_provenance.py",
        "fine-tune/notebooks/reproduction/reference_recipe.json",
        "fine-tune/notebooks/reproduction/01_clean_v3_parent.ipynb",
    )
    if any(rel not in tracked for rel in required_repro):
        raise ValueError("Archived Parent source snapshot is missing required reproduction files")
    with ZipFile(zip_path) as archive:
        archived_ref = json.loads(archive.read("fine-tune/notebooks/reproduction/reference_recipe.json").decode("utf-8"))
    if (archived_ref.get("parent") != ref["parent"]
            or archived_ref.get("implementation") != ref["implementation"]
            or archived_ref.get("monitor_inputs") != ref["monitor_inputs"]):
        raise ValueError("Archived Parent reference_recipe.json differs from pinned contract")
    return start


def _verify_parent_provenance(run, checkpoint, digest, plan, summary, ref):
    run = Path(run)
    start = _verify_parent_start_evidence(run, plan, summary, ref)
    prov_path = run / "parent_reproduction_provenance.json"
    if not prov_path.is_file():
        raise ValueError("Missing parent_reproduction_provenance.json; run recover-parent to rebuild it from verified evidence")
    prov = read(prov_path)
    _verify_start(run, "parent", prov)
    if (prov.get("parent_checkpoint_sha256") != digest
            or prov.get("parent_plan_sha256") != summary["plan_sha256"]
            or prov.get("parent_summary_sha256") != sha(checkpoint.parent / "summary.json")
            or prov.get("keep_raw_results") is not start["keep_raw_results"]
            or ("schema" in prov and prov["schema"] != "clean-v3-parent-provenance-v1")
            or ("stage" in prov and prov["stage"] != "parent")
            or ("parent_checkpoint" in prov and prov["parent_checkpoint"] != checkpoint.name)
            or ("implementation_sha256" in prov and prov["implementation_sha256"] != b3.digest(ref["implementation"]))):
        raise ValueError("Parent provenance differs from E24 artifacts")
    return prov


def _build_parent_provenance_payload(run, checkpoint, digest, summary, ref, start, *, finished=None, recovered=False):
    run = Path(run)
    parent_dir = checkpoint.parent
    start_info = finished if finished is not None else dict(
        git=start["git"],
        runtime=start["runtime"],
        source_scope=start["scope"],
        start_receipt_sha256=sha(run / "source_snapshot/start.json"),
    )
    payload = dict(
        schema="clean-v3-parent-provenance-v1",
        stage="parent",
        run_id=run.name,
        keep_raw_results=bool(start["keep_raw_results"]),
        parent_checkpoint=checkpoint.name,
        parent_checkpoint_sha256=digest,
        parent_plan_sha256=summary["plan_sha256"],
        parent_summary_sha256=sha(parent_dir / "summary.json"),
        implementation_sha256=b3.digest(ref["implementation"]),
        **start_info,
    )
    if recovered:
        payload["provenance_recovery"] = dict(
            recovered_from="source_snapshot_and_parent_seal",
            recovered_at_kst=kst_now_iso(),
        )
    return payload


def verify_parent_contract(run, reference=None, *, allow_historical=False, require_provenance=True):
    ref = read(REFERENCE) if reference is None else reference
    run = Path(run)
    checkpoint, digest, backbone, plan, summary, is_historical = _verify_parent_training_artifacts(
        run, ref, allow_historical=allow_historical
    )
    has_sidecars = any(
        (run / rel).exists()
        for rel in ("parent_reproduction_provenance.json", "source_snapshot/start.json", "source_snapshot/parent.zip")
    )
    if is_historical:
        if not allow_historical:
            raise ValueError("Historical Parent requires explicit --parent-run-id; cannot be used as a new Parent reproduction")
        if has_sidecars:
            if require_provenance:
                _verify_parent_provenance(run, checkpoint, digest, plan, summary, ref)
            else:
                _verify_parent_start_evidence(run, plan, summary, ref)
    else:
        if require_provenance:
            _verify_parent_provenance(run, checkpoint, digest, plan, summary, ref)
        else:
            _verify_parent_start_evidence(run, plan, summary, ref)
    return checkpoint, digest, backbone


def recover_parent_provenance(run, reference=None):
    ref = read(REFERENCE) if reference is None else reference
    run = Path(run)
    with recovery_lock(run / "parent_reproduction_provenance"):
        checkpoint, digest, _, plan, summary, is_historical = _verify_parent_training_artifacts(
            run, ref, allow_historical=False
        )
        if is_historical:
            raise ValueError("Historical Parent does not support provenance recovery")
        start = _verify_parent_start_evidence(run, plan, summary, ref)
        prov_path = run / "parent_reproduction_provenance.json"
        backup = None
        if prov_path.exists():
            try:
                read(prov_path)
            except (json.JSONDecodeError, UnicodeDecodeError):
                backup = _write_interrupted_backup(prov_path, prov_path.read_bytes())
            else:
                try:
                    _verify_parent_provenance(run, checkpoint, digest, plan, summary, ref)
                except ValueError as exc:
                    raise ValueError("Conflicting parent provenance; preserve it for inspection") from exc
                return prov_path, None
        payload = _build_parent_provenance_payload(run, checkpoint, digest, summary, ref, start, recovered=True)
        write_provenance(prov_path, payload)
        verify_parent_contract(run, ref, allow_historical=False, require_provenance=True)
        return prov_path, backup


def parent_artifact(run, *, allow_historical=False):
    return verify_parent_contract(run, allow_historical=allow_historical)


def verify_training_contract(output, parent_hash, reference=None):
    ref = read(REFERENCE) if reference is None else reference
    trained = Path(output) / "training"
    plan = read(trained / "plan.json")
    state = read(trained / "progress.json")
    if (sha(trained / "progress.json") != (trained / "COMPLETED").read_text(encoding="utf-8").strip()
            or [e["epoch"] for e in state["epochs"]] != list(range(1, 11))
            or state["latest"] != state["checkpoints"]["10"]
            or state["latest"]["file"] != "epoch_10.pt"
            or state["latest"]["sha256"] != sha(trained / "epoch_10.pt")
            or b3.digest(plan) != state["plan_sha256"]
            or b3.digest(normalized_b3_recipe(plan["recipe"])) != b3.digest(ref["b3"])
            or plan["seed"] != b3.SEED
            or plan["degradation"] != ref["degradation"] or plan["geometry"] != CONFIG[0]
            or plan["parent_sha256"] != parent_hash or plan["cohort_sha256"] != REFERENCE_ROSTER
            or plan["roles_sha256"] != b3.pilot.ROLES_SHA256
            or plan["stage"] != "calibration_study" or plan["arm"] != ARM
            or plan["head"] != "adaface" or plan["warmup_source"] is not None):
        raise ValueError("B3 training seal mismatch")
    if plan.get("implementation") != ref["implementation"]:
        raise ValueError("B3 training implementation hashes differ from the pinned contract")
    if plan.get("study_code_sha256") != ref["b3_training_code_sha256"]:
        raise ValueError("B3 training study_code_sha256 differs from the pinned contract")
    return plan, state


def verify_export_contract(output, parent_hash, state, reference=None, *, verify_live_export_code=False):
    ref = read(REFERENCE) if reference is None else reference
    output = Path(output)
    trained, exported = output / "training", output / "export"
    meta = read(exported / "export.json")
    if sha(exported / "export.json") != (exported / "COMPLETED").read_text(encoding="utf-8").strip():
        raise ValueError("B3 export seal mismatch")
    expected = dict(status="completed", role="calibration_study", head="adaface", arm=ARM,
                    epoch=10, classes=4255, images=176205, feat_dim=1024, seed=b3.SEED,
                    config=list(CONFIG), parent_sha256=parent_hash, roles_sha256=b3.pilot.ROLES_SHA256,
                    train_roster_sha256=REFERENCE_ROSTER, training_plan_sha256=state["plan_sha256"],
                    training_checkpoint_sha256=sha(trained / "epoch_10.pt"),
                    weights_sha256=sha(exported / "backbone.pt"))
    if meta != expected or state["latest"]["sha256"] != meta["training_checkpoint_sha256"]:
        raise ValueError("E10 checkpoint or exported backbone differs")
    prov_path = output / "provenance.json"
    if prov_path.is_file():
        prov = read(prov_path)
        _verify_start(output, "b3", prov)
        if (prov.get("parent_sha256") != parent_hash
                or prov.get("training_checkpoint_sha256") != meta["training_checkpoint_sha256"]
                or prov.get("export_code_sha256") != ref["export_code_sha256"]
                or prov.get("b3_training_code_sha256") != ref["b3_training_code_sha256"]
                or prov.get("training_plan_sha256") != state["plan_sha256"]
                or prov.get("weights_sha256") != meta["weights_sha256"]):
            raise ValueError("B3 export provenance record differs from the pinned contract")
    if verify_live_export_code or not prov_path.is_file():
        if sha(promotion.__file__) != ref["export_code_sha256"]:
            raise ValueError("Pinned B3 export code changed")
    return meta


def sealed_b3(output, parent_hash, *, verify_live_export_code=False):
    ref = read(REFERENCE)
    _, state = verify_training_contract(output, parent_hash, ref)
    return verify_export_contract(output, parent_hash, state, ref, verify_live_export_code=verify_live_export_code)


def verify_handoff_contract(handoff_path, reference=None):
    ref = read(REFERENCE) if reference is None else reference
    handoff_path = Path(handoff_path).resolve()
    output = handoff_path.parent
    handoff = read(handoff_path)
    if handoff.get("schema") != "survface-b3-4255-handoff-v1":
        raise ValueError("Unrecognized FaceX-Zoo handoff schema")
    parent_ckpt = (output / handoff["parent_checkpoint"]).resolve()
    if not parent_ckpt.is_file() or sha(parent_ckpt) != handoff["parent_sha256"]:
        raise ValueError("Handoff parent checkpoint hash mismatch")
    expected_mode = "historical" if handoff["parent_sha256"] == REFERENCE_PARENT else "new"
    if handoff.get("parent_mode") != expected_mode:
        raise ValueError("Handoff parent_mode disagrees with Parent checkpoint digest")
    actual_parent, _, _ = (
        parent_artifact(parent_ckpt.parent.parent, allow_historical=True)
        if expected_mode == "historical" else parent_artifact(parent_ckpt.parent.parent)
    )
    if actual_parent.resolve() != parent_ckpt:
        raise ValueError("Handoff refers to another Parent checkpoint")
    meta = sealed_b3(output, handoff["parent_sha256"], verify_live_export_code=False)
    if any(handoff.get(k) != v for k, v in meta.items()):
        raise ValueError("Handoff metadata does not match sealed export")
    if (handoff.get("export_code_sha256") != ref["export_code_sha256"]
            or handoff.get("b3_training_code_sha256") != ref["b3_training_code_sha256"]
            or handoff.get("implementation_sha256") != b3.digest(ref["implementation"])):
        raise ValueError("Handoff code provenance hashes differ from the pinned contract")
    if (handoff.get("export_manifest_sha256") != sha(output / "export/export.json")
            or handoff.get("training_plan_file_sha256") != sha(output / "training/plan.json")
            or handoff.get("training_progress_sha256") != sha(output / "training/progress.json")):
        raise ValueError("Handoff manifest or training file digest mismatch")
    prov_file = handoff.get("provenance_file")
    if prov_file is not None:
        prov_path = output / prov_file
        if not prov_path.is_file() or sha(prov_path) != handoff.get("provenance_file_sha256"):
            raise ValueError("Handoff provenance file digest mismatch")
    expected = _build_handoff_payload(output, parent_ckpt, handoff["parent_sha256"], meta, ref)
    if any(handoff.get(key) != value for key, value in expected.items()):
        raise ValueError("Handoff paths, Parent seals or provenance fields differ")
    return handoff


def _repro_tracked_files(stage, ref, repo_root=None):
    root = REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    fine_tune = root / "fine-tune"
    mod_dir = fine_tune / "modules"
    implementation = [root / key if "/" in key else mod_dir / (key + ".py")
                      for key in ref["implementation"]]
    notebook = "01_clean_v3_parent.ipynb" if stage == "parent" else "02_survface_adaface_b3.ipynb"
    return [
        mod_dir / "reproduce_survface_b3.py",
        mod_dir / "reproduction_inputs.py",
        mod_dir / "reproduction_provenance.py",
        mod_dir / "shared_storage.py",
        mod_dir / "survface_clean_v3_controls.py",
        mod_dir / "survface_input_pilot.py",
        mod_dir / "survface_clean_v3_promotion.py",
        fine_tune / "notebooks/reproduction/reference_recipe.json",
        fine_tune / "notebooks/reproduction" / notebook,
        *implementation,
    ]


def _start_stage(folder, stage, ref, resume, keep, *, parent_sha=None):
    """Record execution inputs before expensive work, without changing a prior attempt."""
    start = folder / "source_snapshot/start.json"
    archive = folder / "source_snapshot" / f"{stage}.zip"
    if not start.exists() and archive.exists():
        raise ValueError(f"Incomplete execution source snapshot without start receipt: {stage}")
    if start.exists():
        recorded = read(start)
        verify_sources(folder, recorded["git"], stage, live_repo=REPO_ROOT)
        exec_cfg = recorded.get("runtime", {}).get("execution", {})
        exec_settings = exec_cfg.get("settings", {})
        b3_mismatch = stage == "b3" and (
            exec_settings.get("arm") != ARM or exec_settings.get("config") != list(CONFIG)
        )
        if (not resume or recorded.get("stage") != stage
                or recorded.get("keep_raw_results") is not bool(keep)
                or recorded.get("parent_sha256") != parent_sha
                or recorded.get("scope") not in ("from_start", "resume_only")
                or exec_cfg.get("seed") != b3.SEED
                or exec_cfg.get("batch_size") != ref[stage]["batch"]
                or exec_settings.get("phase") != stage
                or exec_settings.get("keep_raw_results") is not bool(keep)
                or b3_mismatch):
            raise ValueError("Existing reproduction source receipt differs from resume request")
        return recorded
    settings = dict(phase=stage, resume=bool(resume), keep_raw_results=bool(keep))
    if stage == "b3":
        settings.update(arm=ARM, config=list(CONFIG))
    recorded = dict(
        stage=stage, keep_raw_results=bool(keep), parent_sha256=parent_sha,
        scope="resume_only" if resume else "from_start",
        git=capture_sources(REPO_ROOT, _repro_tracked_files(stage, ref), folder, stage),
        runtime=collect_runtime_info(seed=b3.SEED, batch_size=ref[stage]["batch"], settings=settings),
    )
    write_provenance(start, recorded)
    return recorded


def _finish_stage(folder, stage, start):
    path = folder / "source_snapshot/start.json"
    if read(path) != start:
        raise ValueError("Execution start receipt changed")
    verify_sources(folder, start["git"], stage, live_repo=REPO_ROOT)
    return dict(git=start["git"], runtime=start["runtime"], source_scope=start["scope"],
                start_receipt_sha256=sha(path))


def _verify_start(folder, stage, provenance):
    if "start_receipt_sha256" not in provenance:
        if "snapshot" in provenance.get("git", {}) or (folder / "source_snapshot/start.json").exists():
            raise ValueError("Missing execution start seal")
        return
    path = folder / "source_snapshot/start.json"
    if sha(path) != provenance["start_receipt_sha256"]:
        raise ValueError("Execution start seal mismatch")
    start = read(path)
    if (start["stage"] != stage or start["scope"] != provenance["source_scope"]
            or any(start[key] != provenance[key] for key in ("git", "runtime", "keep_raw_results"))
            or start["parent_sha256"] != provenance.get("parent_sha256")):
        raise ValueError("Execution provenance differs from start receipt")
    verify_sources(folder, start["git"], stage)


def _build_handoff_payload(output: Path, checkpoint: Path, digest: str, meta: dict, ref: dict) -> dict:
    trained = output / "training"
    exported = output / "export"
    plan = read(trained / "plan.json")
    parent_dir = checkpoint.parent
    parent_plan = parent_dir / "plan.json"
    parent_summary = parent_dir / "summary.json"
    prov_path = output / "provenance.json"
    sources = {}
    for stage, folder, provenance in (
        ("parent", parent_dir.parent, parent_dir.parent / "parent_reproduction_provenance.json"),
        ("b3", output, prov_path),
    ):
        receipt = folder / "source_snapshot/start.json"
        if stage == "parent" and digest != REFERENCE_PARENT:
            if not receipt.exists() or not provenance.exists():
                raise ValueError("New Parent requires complete execution source receipt and parent_reproduction_provenance.json")
        if not receipt.exists():
            if (folder / "source_snapshot" / f"{stage}.zip").exists():
                raise ValueError("Missing execution start receipt")
            continue
        start = read(receipt)
        # An interruption after export may have left only the start receipt.
        # Validate its sources even when recreating just handoff.json.
        if start["stage"] != stage or start["parent_sha256"] != (digest if stage == "b3" else None):
            raise ValueError("Execution start receipt does not identify the expected stage")
        live_check = None if (stage == "parent" or provenance.exists()) else REPO_ROOT
        verify_sources(folder, start["git"], stage, live_repo=live_check)
        if provenance.exists():
            _verify_start(folder, stage, read(provenance))
        sources[stage] = dict(start_sha256=sha(receipt), scope=start["scope"],
                              provenance_sha256=sha(provenance) if provenance.exists() else None)
    return dict(
        **(dict(execution_sources=sources, run_id=output.parent.name) if sources else {}),
        schema="survface-b3-4255-handoff-v1",
        **meta,
        parent_checkpoint=Path(os.path.relpath(checkpoint, output)).as_posix(),
        parent_mode="historical" if digest == REFERENCE_PARENT else "new",
        parent_plan_sha256=sha(parent_plan) if parent_plan.is_file() else None,
        parent_summary_sha256=sha(parent_summary) if parent_summary.is_file() else None,
        export_manifest="export/export.json",
        backbone="export/backbone.pt",
        training_plan="training/plan.json",
        training_progress="training/progress.json",
        training_checkpoint="training/epoch_10.pt",
        export_manifest_sha256=sha(exported / "export.json"),
        training_plan_file_sha256=sha(trained / "plan.json"),
        training_progress_sha256=sha(trained / "progress.json"),
        training_keep_raw_results=bool(plan.get("keep_raw_results", False)),
        b3_training_code_sha256=ref["b3_training_code_sha256"],
        export_code_sha256=ref["export_code_sha256"],
        implementation_sha256=b3.digest(ref["implementation"]),
        provenance_file="provenance.json" if prov_path.is_file() else None,
        provenance_file_sha256=sha(prov_path) if prov_path.is_file() else None,
        reference_weights_sha256=REFERENCE_WEIGHTS,
    )


def reproduce(root, run, parent_run, phase, *, resume=False, keep_raw_results=False):
    root = Path(root).resolve()
    ref = read(REFERENCE)
    if phase not in {"plan", "parent", "recover-parent", "plan-b3", "b3", "recover", "verify-parent", "verify-handoff"}:
        raise ValueError(f"Unsupported phase: {phase}")
    if resume and phase not in ("parent", "b3"):
        raise ValueError("Resume is only valid for training")
    if phase in ("plan", "parent"):
        verify_code_contract(ref, scope="parent")
        print("Parent diagnostics", check_panels(root, ref["monitor_inputs"]))
        if phase == "plan":
            print("Verified VGGFace2 metadata", vgg_input(root, ref))
            return
        if not b3.torch.cuda.is_available():
            raise RuntimeError("Parent requires CUDA")
        if ((run / "parent/COMPLETED").exists() or (run / "parent_reproduction_provenance.json").exists()
                or ((run / "parent").exists() and not resume)):
            raise FileExistsError(f"Existing Parent stage: {run / 'parent'}")
        start = _start_stage(run, "parent", ref, resume, keep_raw_results)
        with verified_parent_input(root, ref, run):
            clean.run_stage(root, run, "parent", seed=b3.SEED, keep_raw_results=keep_raw_results, resume=resume)
        checkpoint, digest, _ = verify_parent_contract(run, ref, allow_historical=False, require_provenance=False)
        summary = read(checkpoint.parent / "summary.json")
        finished = _finish_stage(run, "parent", start)
        write_provenance(
            run / "parent_reproduction_provenance.json",
            _build_parent_provenance_payload(run, checkpoint, digest, summary, ref, start, finished=finished),
        )
        verify_parent_contract(run, ref, allow_historical=False, require_provenance=True)
        print(f"Parent E24: {checkpoint} SHA256={digest}")
        return
    if phase == "recover-parent":
        if Path(parent_run).resolve() != Path(run).resolve():
            raise ValueError("recover-parent operates only on --run-id; omit --parent-run-id")
        prov_path, backup = recover_parent_provenance(run, ref)
        note = f" (backup: {backup.name})" if backup else ""
        print(f"Recovered Parent provenance: {prov_path}{note}")
        return
    if phase == "verify-parent":
        allow_historical = Path(parent_run).resolve() != Path(run).resolve()
        checkpoint, digest, _ = verify_parent_contract(parent_run, ref, allow_historical=allow_historical)
        mode = "historical" if digest == REFERENCE_PARENT else "new"
        print(f"Verified Parent E24 ({mode}) {checkpoint} SHA256={digest}")
        return
    if phase == "verify-handoff":
        handoff_path = run / "survface_b3_4255/handoff.json"
        verified = verify_handoff_contract(handoff_path, ref)
        print(f"Verified handoff: {handoff_path} weights={verified['weights_sha256']}")
        return
    if phase != "recover":
        verify_code_contract(ref, scope="all")
        source, rows = verify_dataset_contract(root, ref)
    has_any_parent = any(
        (Path(parent_run) / rel).exists()
        for rel in ("parent", "source_snapshot", "parent_reproduction_provenance.json")
    )
    if phase == "plan-b3" and not has_any_parent:
        print("BLOCKED: complete Parent E24 first:", parent_run / "parent")
        return
    allow_historical = Path(parent_run).resolve() != Path(run).resolve()
    checkpoint, digest, parent = (
        parent_artifact(parent_run, allow_historical=True) if allow_historical else parent_artifact(parent_run)
    )
    if phase == "plan-b3":
        mode = "historical" if digest == REFERENCE_PARENT else "new"
        print(f"Verified Parent E24 ({mode}) {checkpoint} SHA256={digest}, B3 {len(rows)} images")
        return
    b3.PARENT_SHA = digest
    b3.cv2.setNumThreads(1)
    b3.torch.set_num_threads(2)
    output = run / "survface_b3_4255"
    lock = recovery_lock if resume or phase == "recover" else artifact_lock
    with lock(output):
        trained = output / "training"
        exported = output / "export"
        if phase != "recover":
            if ((output / "handoff.json").exists() or (output / "provenance.json").exists()
                    or (output.exists() and not resume)):
                raise FileExistsError(f"Existing output: {output}")
            start = _start_stage(output, "b3", ref, resume, keep_raw_results, parent_sha=digest)
            state = b3.train_one(trained, source, rows, "adaface", ARM, CONFIG, parent,
                                 end=10, keep=keep_raw_results, stage="calibration_study", pixels=None, warmup=None)
            export_meta = promotion.export_one(exported, trained, state, head="adaface", arm=ARM, config=CONFIG,
                                               epoch=10, kept_roster_hash=REFERENCE_ROSTER)
            write_provenance(
                output / "provenance.json",
                dict(
                    schema="survface-b3-4255-provenance-v1",
                    stage="b3_export",
                    run_id=run.name,
                    keep_raw_results=bool(keep_raw_results),
                    parent_sha256=digest,
                    training_plan_sha256=state["plan_sha256"],
                    training_checkpoint_sha256=export_meta["training_checkpoint_sha256"],
                    weights_sha256=export_meta["weights_sha256"],
                    b3_training_code_sha256=sha(b3.__file__),
                    export_code_sha256=sha(promotion.__file__),
                    implementation_sha256=b3.digest(ref["implementation"]),
                    **_finish_stage(output, "b3", start),
                ),
            )
        meta = sealed_b3(output, digest, verify_live_export_code=not (output / "provenance.json").is_file())
        payload = _build_handoff_payload(output, checkpoint, digest, meta, ref)
        publish_handoff(output / "handoff.json", payload, repair=phase == "recover")
        print(f"B3 E10 export: {output / 'handoff.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase",
        choices=("plan", "prepare-vgg", "verify-vgg", "parent", "recover-parent", "plan-b3", "b3", "recover", "verify-parent", "verify-handoff"),
    )
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("FACE_DATASET_ROOT", "F:/face_datasets")))
    parser.add_argument("--model-root", type=Path, default=Path(os.getenv("FACE_MODEL_ROOT", "F:/models")))
    parser.add_argument("--run-id")
    parser.add_argument("--parent-run-id", help="Omit to require the newly generated Parent in this run")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-raw-results", action="store_true")
    parser.add_argument("--progress-every", type=int, default=5000)
    parser.add_argument("--max-errors", type=int, default=100)
    parser.add_argument("--report-out", type=Path)
    parser.add_argument("--check-decode", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare-vgg":
        print(prepare_vggface2(args.data_root))
        return
    if args.phase == "verify-vgg":
        summary = verify_vgg_images(
            args.data_root,
            read(REFERENCE),
            progress_every=args.progress_every,
            max_errors=args.max_errors,
            report_path=args.report_out,
            check_decode=args.check_decode,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary["status"] != "passed":
            raise SystemExit(1)
        return
    if not args.run_id:
        parser.error("--run-id is required for this phase")
    if args.run_id.casefold() == "clean_mfn1024_s8972_v3":
        parser.error("Use a fresh run ID, never the historical Parent directory as output")
    run = clean.run_directory(args.model_root, args.run_id)
    parent_run = clean.run_directory(args.model_root, args.parent_run_id) if args.parent_run_id else run
    reproduce(args.data_root, run, parent_run, args.phase, resume=args.resume, keep_raw_results=args.keep_raw_results)


if __name__ == "__main__":
    main()
