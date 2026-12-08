"""Second SurvFace development pilot, using the completed LR pilot's pinned cohort."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from . import survface_magface_lr_pilot as prior
from .alignment_resume import atomic_json, recovery_lock
from .checkpoint_manager import compute_sha256, verify_parent_checkpoint
from .clean_benchmarks import embed
from .clean_protocols import HEAD_OPTIONS, LOCAL_VARIANTS
from .clean_training import files_for_protocol, finetune_health_issue, make_model, optimizer_for, train_epoch
from .input_pipeline import EpochBatchSampler, initialize_worker
from .survface_magface_lr_pilot import evaluate_development, load_cohort, model_state_sha256, paired_bootstrap
from .trainer import set_seed


SEED = 8972
ARMS = {
    "magface_blr_0": ("magface", 0.0),
    "magface_blr_1e5": ("magface", 1e-5),
    "adaface_blr_1e4": ("adaface", 1e-4),
    "cosface_blr_1e4": ("cosface", 1e-4),
}
MILESTONES = tuple(range(1, 11))
ANCHOR_ARM = "magface_blr_0"
MAGFACE_ARMS = (ANCHOR_ARM, "magface_blr_1e5")
ANCHOR_EPOCH = 3
COMPARISON_EPOCHS = (5, 10)
PRIMARY_ROC = "0.10"
BOOTSTRAP_REPLICATES = 10_000
FAMILY_ALPHA = 0.05
RETENTION_MIN = 0.8
PLAN_SCHEMA = "survface-early-regime-pilot-v1"
COHORT_SHA256 = "0d3213aecf0f6220337282fa75e2d1a87c923fd3ceaed1f496525f7fc107985d"
PRIOR_MODULE_SHA256 = "bd98f01fd7e6d892d3d05d9d3a5e1be957a9c14d301abdc20a9f67fad789f652"
PRIOR_EVIDENCE = dict(
    prior_summary_sha256="f98840762778b2e179ffa22f399d1fb4bf8c492cbe0ef3efd2f3541e3a83ab76",
    prior_plan_sha256="566f2b05488715e7795b4be6cfc2c0c1a0b9a9a93ed7dba6b4854474811cdc3a",
    prior_epoch3_state_sha256="a592a5755610d8b9f5b2bcbd6c461c9e550321873745b1f03a7d1b8000e03de0",
    prior_magface_ep3_tp10=144,
    prior_blr_1e4_ep10_tp10=25,
    prior_blr_3e4_ep10_tp10=49,
)
REPORT_FILES = ("summary.json", "epoch_comparison.csv", "HOW_TO_READ.md", "plan.json", "lineage_parity.json")

GUIDE = """# SurvFace 2차 파일럿 결과 읽기

같은 VGGFace2 Parent와 개발 코호트에서 MagFace 동결·저학습률 조건과
AdaFace·CosFace 기준 조건의 10 epoch 궤적을 비교했다. 첫 세 epoch는 같은
학습률 일정을 사용한다. 4 epoch부터 모든 조건의 BN2d를 평가 모드로 고정한다.
MagFace 동결 조건에서는 백본 feature 파라미터도 동결하며, head와 출력 BN은
계속 학습한다. summary.json의 feature_freeze에서 MagFace 동결 조건의 epoch
3·10 feature SHA-256과 해당 Adam 상태 엔트리 개수를 확인할 수 있다.

1차와 2차는 학습 3,487명·166,432장, 등록 개발 256명(갤러리 512장, 질의
1,536장), 미등록 개발 512명(질의 4,096장)을 공유한다. 표본은 이미지가
적은 신원 쪽으로 치우쳐 있다. 모델별 임계값은 동일한 미등록 개발 질의의
최고 코사인 점수에서 공식 SurvFace ROC 정의로 산출했다. 이 파일럿의
갤러리 규모와 질의 구성은 UCFace Table I의 공식 시험과 다르다.

먼저 summary.json의 lineage_parity와 prior_pilot_lineage를 확인한다. 두
MagFace 조건의 epoch 3 모델 SHA-256은 1차 파일럿의 epoch 3 해시와 일치해야
한다. epoch_comparison.csv는 source_run으로 두 실행을 구분한다. 1차는
두 조건의 epoch 3·5·10, 2차는 네 조건의 epoch 1~10을 담는다. 각 시점은
목표 FPIR 20·10·5·1%의 네 행으로 구성된다. 비율은 0~1 단위다. tp는
정답 신원이 Top-20에 들고 임계값을 통과한 등록 질의 수다. rank_failures와
threshold_failures는 순위 탈락과 순위 진입 후 점수 탈락을 각각 센다.
rank1과 top20_rate는 점수 임계값을 적용하기 전의 순위 진입률이다.

확장 판정의 Anchor는 MagFace 동결 조건의 epoch 3 FPIR 10% TPIR@20이다
(144/1,536건, 9.375%). 각 조건의 epoch 5·10을 이 고정 Anchor와 비교했다.
등록 신원 단위로 두 조건의 성공 여부를 짝지어 10,000회 다시 뽑았으며
시드는 8972다. 갤러리, 미등록 집단, 각 모델에서 산출한 임계값은 이 과정에서
고정했다. anchor_comparisons에는 TPIR 차이와 비보정 95% 구간, 사전 지정
8개 비교를 보정한 Bonferroni 99.375% 구간을 함께 기록한다.

pass_gate는 전 조건의 수치 및 계보 검사를 통과하고, 사전 지정 비교 중
보정 구간 하한이 0보다 크며 해당 조건의 epoch 10 TP가 epoch 5 TP의
80% 이상인 경우 참이다. qualifying_candidates에서 통과한 조건과 시점을
확인한다. trajectory_peaks의 각 조건 최고 epoch는 탐색적 관측치다.
여러 epoch 중 최고값을 선택하면 성능이 낙관적으로 보일 수 있어 이 최고값은
확장 판정에 사용하지 않는다.

progress.json은 각 조건의 마지막 확정 epoch와 재개용 체크포인트를
가리킨다. 같은 설정에서 RESUME=True로 재개할 수 있다. 수치 검사 실패는
해당 조건의 health_gate_failure.json, 계보 불일치는 lineage_parity.json에서
확인한다. 완료 후 KEEP_RAW_RESULTS=False이면 각 조건의 최고 epoch와
최종 epoch 10, MagFace 동결 조건의 Anchor epoch 3 체크포인트를 보존한다.
최고점 동률은 먼저 도달한 epoch를 택한다. True이면 전 epoch 체크포인트
및 개발 임베딩을 보존한다. False 모드의 세부 질의별 점수 분석에는 보존한
체크포인트로 다시 추론해야 한다.
"""


def _fpir10(row):
    return row["development"]["roc"][PRIMARY_ROC]


def verify_prior_pilot(prior_pilot_dir):
    """Verify the read-only prior bundle and extract its exact lineage."""
    folder = Path(prior_pilot_dir).resolve()
    if compute_sha256(prior.__file__) != PRIOR_MODULE_SHA256:
        raise ValueError("The pinned first-pilot implementation has changed")
    summary = prior.read_status(folder)
    if summary["status"] != "completed":
        raise ValueError("The first pilot must have a verified completion marker")

    plan_hash = compute_sha256(folder / "plan.json")
    summary_hash = compute_sha256(folder / "summary.json")
    if (plan_hash, summary_hash) != (PRIOR_EVIDENCE["prior_plan_sha256"], PRIOR_EVIDENCE["prior_summary_sha256"]):
        raise ValueError("The first-pilot plan or summary differs from the pinned run")
    plan = prior.read_json(folder / "plan.json")
    if plan["cohort_sha256"] != COHORT_SHA256 or plan["seed"] != SEED or plan["parent_sha256"] != prior.PARENT_SHA256:
        raise ValueError("The first pilot has an unexpected cohort, seed or Parent")

    parity = summary["epoch3_parity"]
    state_hash = PRIOR_EVIDENCE["prior_epoch3_state_sha256"]
    if (not parity["passed"] or parity != prior.read_json(folder / "epoch3_parity.json")
            or parity["model_state_sha256"] != dict(blr_1e4=state_hash, blr_3e4=state_hash)):
        raise ValueError("The first pilot has an unexpected epoch 3 parity record")
    rows = summary["epoch_comparison"]
    primary_counts = {(row["arm"], row["epoch"]): row["tp"] for row in rows if row["target_fpir"] == .10}
    expected_counts = {
        ("blr_1e4", 3): PRIOR_EVIDENCE["prior_magface_ep3_tp10"],
        ("blr_3e4", 3): PRIOR_EVIDENCE["prior_magface_ep3_tp10"],
        ("blr_1e4", 10): PRIOR_EVIDENCE["prior_blr_1e4_ep10_tp10"],
        ("blr_3e4", 10): PRIOR_EVIDENCE["prior_blr_3e4_ep10_tp10"],
    }
    if any(primary_counts.get(key) != value for key, value in expected_counts.items()):
        raise ValueError("The first pilot has unexpected FPIR 10% counts")
    return dict(prior_pilot_dir=str(folder), **PRIOR_EVIDENCE), rows


def _checked_cohort(data_root, seed):
    source, cohorts, selection = load_cohort(data_root, seed, include_selection=True)
    digest = hashlib.sha256(json.dumps(cohorts, sort_keys=True).encode()).hexdigest()
    if digest != COHORT_SHA256:
        raise ValueError("The development and training cohort differs from the first pilot")
    return source, cohorts, selection


def arm_recipe(arm, image_count):
    head, backbone_lr = ARMS[arm]
    settings = prior.arm_recipe("blr_1e4", image_count)
    for key in HEAD_OPTIONS["magface"]:
        if key != "scale":
            settings.pop(key)
    return dict(settings, **HEAD_OPTIONS[head], head=head, backbone_lr=backbone_lr,
                local_head_variant=LOCAL_VARIANTS.get(head))


def train_arm_epoch(model, optimizer, settings, loader, epoch):
    """Run the clean training loop, with features held frozen in the zero-LR regime."""
    effective = prior.settings_at_epoch(settings, epoch)
    if effective["backbone_lr"] != 0.0:
        return train_epoch(model, optimizer, "finetune", effective, loader, epoch)

    group = optimizer.param_groups[2]
    parameters = group["params"]
    for parameter in parameters:
        parameter.requires_grad_(False)
        parameter.grad = None
    # The clean epoch setup unfreezes every entry in this group after warmup.
    # Keep those tensors out of that setup and Adam's step, and restore the
    # original parameter roster before saving or restoring optimizer state.
    group["params"] = []
    try:
        return train_epoch(model, optimizer, "finetune", effective, loader, epoch)
    finally:
        group["params"] = parameters


def _feature_state(model, optimizer):
    parameters = optimizer.param_groups[2]["params"]
    ids = {id(parameter) for parameter in parameters}
    named = {name: p for name, p in model.named_parameters() if id(p) in ids}
    if len(named) != len(parameters) or not named:
        raise ValueError("The feature optimizer group does not match the model")
    return dict(sha256=model_state_sha256(named),
                adam_state_entries=sum(p in optimizer.state for p in parameters))


def _feature_freeze(epoch3, epoch10):
    before, after = epoch3["features"], epoch10["features"]
    passed = before["sha256"] == after["sha256"] and before["adam_state_entries"] == after["adam_state_entries"] == 0
    return dict(passed=passed, epoch3=before, epoch10=after)


def lineage_parity(histories, lineage):
    rows = {arm: histories[arm][ANCHOR_EPOCH - 1] for arm in MAGFACE_ARMS}
    hashes = {arm: row["model_state_sha256"] for arm, row in rows.items()}
    prior_hash = lineage["prior_epoch3_state_sha256"]
    tp = {arm: _fpir10(row)["tp"] for arm, row in rows.items()}
    anchor_matches = all(value == lineage["prior_magface_ep3_tp10"] for value in tp.values())
    return dict(passed=all(value == prior_hash for value in hashes.values()),
                prior_epoch3_state_sha256=prior_hash, model_state_sha256=hashes,
                anchor_tp10_matches=anchor_matches, epoch3_tp10=tp)


def compare_with_anchor(anchor_hits, candidate_hits, registered_ids):
    delta, ci95 = paired_bootstrap(anchor_hits, candidate_hits, registered_ids, SEED)
    # The first pilot's helper returns only the 95% interval. Recreate its
    # seeded identity draws for the wider, multiplicity-adjusted interval.
    _, index, counts = np.unique(registered_ids, return_inverse=True, return_counts=True)
    differences = np.asarray(candidate_hits, dtype=float) - np.asarray(anchor_hits, dtype=float)
    per_identity = np.bincount(index, weights=differences) / counts
    means = np.random.default_rng(SEED).choice(
        per_identity, (BOOTSTRAP_REPLICATES, len(per_identity)),
    ).mean(axis=1)
    adjusted_alpha = FAMILY_ALPHA / (len(ARMS) * len(COMPARISON_EPOCHS))
    ci_bonferroni = np.quantile(means, [adjusted_alpha / 2, 1 - adjusted_alpha / 2]).tolist()
    return dict(delta_tpir=delta, ci95=ci95, ci_bonferroni=ci_bonferroni)


def _summarize(histories, paired, parity, lineage):
    if set(histories) != set(ARMS) or any(
            tuple(row["epoch"] for row in history) != MILESTONES for history in histories.values()):
        raise ValueError("A completed pilot requires all four epoch trajectories")
    anchor = _fpir10(histories[ANCHOR_ARM][ANCHOR_EPOCH - 1])
    anchor_hits, registered_ids = paired[ANCHOR_ARM][ANCHOR_EPOCH]
    if (len(np.unique(registered_ids)) != prior.DEV_GROUP_SIZES["registered"]
            or len(anchor_hits) != anchor["registered"]
            or int(np.count_nonzero(anchor_hits)) != anchor["tp"]
            or anchor["tp"] != lineage["prior_magface_ep3_tp10"]):
        raise ValueError("The Anchor hits do not match the pinned registered cohort and TP count")

    peaks, comparisons = {}, []
    for arm, history in histories.items():
        peak = max(history, key=lambda row: (_fpir10(row)["tpir_at_20"], -row["epoch"]))
        point = _fpir10(peak)
        ep5_tp, ep10_tp = (_fpir10(history[epoch - 1])["tp"] for epoch in COMPARISON_EPOCHS)
        peaks[arm] = dict(best_epoch=peak["epoch"], tpir_at_20=point["tpir_at_20"], tp=point["tp"],
                          threshold=point["threshold"], ep10_tp=ep10_tp, ep10_retention=ep10_tp / max(1, point["tp"]))
        stable = ep10_tp >= RETENTION_MIN * ep5_tp
        for epoch in COMPARISON_EPOCHS:
            candidate_hits, ids = paired[arm][epoch]
            trial = _fpir10(history[epoch - 1])
            if (not np.array_equal(ids, registered_ids) or len(candidate_hits) != trial["registered"]
                    or int(np.count_nonzero(candidate_hits)) != trial["tp"]):
                raise ValueError(f"The stored hits for {arm} epoch {epoch} do not match the paired ROC")
            comparison = compare_with_anchor(anchor_hits, candidate_hits, ids)
            comparisons.append(dict(arm=arm, epoch=epoch, tp=trial["tp"], tpir_at_20=trial["tpir_at_20"],
                                    tp_ep5=ep5_tp, tp_ep10=ep10_tp, stability_passed=stable,
                                    qualifies=stable and comparison["ci_bonferroni"][0] > 0, **comparison))
    qualifying = [{key: row[key] for key in ("arm", "epoch")} for row in comparisons if row["qualifies"]]
    frozen = histories[ANCHOR_ARM]
    freeze = _feature_freeze(frozen[ANCHOR_EPOCH - 1], frozen[-1])
    return dict(
        anchor=dict(arm=ANCHOR_ARM, epoch=ANCHOR_EPOCH, **anchor),
        anchor_comparisons=comparisons, trajectory_peaks=peaks, feature_freeze=freeze,
        health_gates_passed=True, lineage_parity=parity, qualifying_candidates=qualifying,
        pass_gate=bool(parity["passed"] and parity["anchor_tp10_matches"] and freeze["passed"] and qualifying),
    )


@torch.inference_mode()
def _evaluate_epoch(backbone, pixels, rows):
    backbone.eval()
    vectors = np.concatenate([embed(backbone, pixels[i:i + 128]) for i in range(0, len(pixels), 128)])
    metrics, hits, ids = evaluate_development(vectors, rows)
    return metrics, hits, ids, vectors


def _run_arm(folder, settings, stop_epoch, *, plan_hash, loader, dev_pixels, dev_rows, parent, seed,
             keep_raw_results):
    folder.mkdir(exist_ok=True)
    failure = folder / "health_gate_failure.json"
    if failure.exists():
        raise RuntimeError(f"Previous health gate failed: {failure}")
    set_seed(seed)
    model = make_model("finetune", settings, parent)
    optimizer = optimizer_for(model, "finetune", prior.settings_at_epoch(settings, 1))
    history, paired = prior._restore_epoch(folder, model, optimizer, plan_hash)
    if paired is None:
        paired = {}
    for epoch in range(len(history) + 1, stop_epoch + 1):
        try:
            loss = train_arm_epoch(model, optimizer, settings, loader, epoch)
        except FloatingPointError as error:
            atomic_json(failure, dict(epoch=epoch, detail=str(error), pass_gate=False))
            raise
        with torch.no_grad():
            directions = torch.nn.functional.normalize(model.head.weight, dim=0)
            row = dict(epoch=epoch, loss=loss, head_direction_norm=float(directions.mean(1).norm()),
                       output_bn_weight_l2=float(model.backbone.bn.weight.norm()),
                       ending_lrs=[group["lr"] for group in optimizer.param_groups])
        issue = finetune_health_issue(row, history, settings["warmup_epochs"])
        if issue:
            atomic_json(failure, dict(epoch=epoch, detail=issue, metrics=row, pass_gate=False))
            raise RuntimeError(f"{folder.name} epoch {epoch} health gate: {issue}")

        if folder.name == ANCHOR_ARM and epoch in (ANCHOR_EPOCH, MILESTONES[-1]):
            row["features"] = _feature_state(model, optimizer)
            if epoch == MILESTONES[-1]:
                freeze = _feature_freeze(history[ANCHOR_EPOCH - 1], row)
                if not freeze["passed"]:
                    atomic_json(failure, dict(epoch=epoch, detail="Feature freeze failed", feature_freeze=freeze,
                                              pass_gate=False))
                    raise RuntimeError("Frozen MagFace features changed after epoch 3")

        row["development"], hits, ids, vectors = _evaluate_epoch(model.backbone, dev_pixels, dev_rows)
        if epoch in (ANCHOR_EPOCH, *COMPARISON_EPOCHS):
            paired[epoch] = (hits, ids)
        if keep_raw_results:
            np.savez(folder / f"dev_epoch_{epoch:02d}.npz", embeddings=vectors, rows=dev_rows)
        history.append(row)
        prior._commit_epoch(folder, model, optimizer, plan_hash, history, paired)
        print(f"{folder.name} epoch {epoch}: loss {loss:.5f}, TPIR@20 at FPIR 10% "
              f"{_fpir10(row)['tpir_at_20']:.4%}", flush=True)
    return history, paired


def _checkpoint_epochs(arm, peaks, keep_raw_results):
    if keep_raw_results:
        return MILESTONES
    epochs = {peaks[arm]["best_epoch"], MILESTONES[-1]}
    if arm == ANCHOR_ARM:
        epochs.add(ANCHOR_EPOCH)
    return tuple(sorted(epochs))


def _checkpoint_path(folder, arm, epoch):
    path = folder / arm / f"epoch_{epoch:02d}.pt"
    if path.resolve().parent != folder / arm:
        raise ValueError(f"Checkpoint outside the pilot arm: {path}")
    return path


def _verify_summary(folder, summary):
    bundle = prior.read_json(folder / "bundle.json")
    if set(bundle["sha256"]) != set(REPORT_FILES) or any(
            compute_sha256(folder / name) != digest for name, digest in bundle["sha256"].items()):
        raise ValueError("Invalid early-regime summary bundle")
    if (summary["status"] != "completed" or summary["plan_sha256"] != bundle["sha256"]["plan.json"]
            or summary["epoch_comparison_sha256"] != bundle["sha256"]["epoch_comparison.csv"]):
        raise ValueError("Invalid early-regime summary or plan")
    expected = {
        _checkpoint_path(folder, arm, epoch).relative_to(folder).as_posix()
        for arm in ARMS
        for epoch in _checkpoint_epochs(arm, summary["trajectory_peaks"], summary["keep_raw_results"])
    }
    if set(summary["checkpoint_sha256"]) != expected or any(
            compute_sha256(folder / name) != digest for name, digest in summary["checkpoint_sha256"].items()):
        raise ValueError("Invalid retained checkpoint receipt")


def _publish(folder, plan_hash, histories, analysis, lineage, prior_rows, keep_raw_results):
    rows = []
    for arm, history in histories.items():
        for row in history:
            development = row["development"]
            common = dict(source_run=folder.name, arm=arm, epoch=row["epoch"], loss=row["loss"],
                          head_direction_norm=row["head_direction_norm"], output_bn_weight_l2=row["output_bn_weight_l2"],
                          rank1=development["rank1"], top20_rate=development["top20_rate"])
            rows.extend(dict(common, **point) for point in development["roc"].values())
    rows.extend(dict(source_run=Path(lineage["prior_pilot_dir"]).name, **row) for row in prior_rows)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    prior._write_text(folder / "epoch_comparison.csv", output.getvalue())
    prior._write_text(folder / "HOW_TO_READ.md", GUIDE)

    checkpoints = {}
    for arm in ARMS:
        for epoch in _checkpoint_epochs(arm, analysis["trajectory_peaks"], keep_raw_results):
            path = _checkpoint_path(folder, arm, epoch)
            checkpoints[path.relative_to(folder).as_posix()] = compute_sha256(path)
    summary = dict(status="completed", plan_sha256=plan_hash, prior_pilot_lineage=lineage,
                   keep_raw_results=keep_raw_results, checkpoint_sha256=checkpoints,
                   epoch_comparison_sha256=compute_sha256(folder / "epoch_comparison.csv"), **analysis)
    atomic_json(folder / "summary.json", summary)
    sizes = {name: (folder / name).stat().st_size for name in REPORT_FILES}
    atomic_json(folder / "bundle.json", dict(
        recommended_order=list(REPORT_FILES), bytes_by_file=sizes, total_bytes=sum(sizes.values()),
        estimated_tokens=sum(len((folder / name).read_text(encoding="utf-8")) for name in REPORT_FILES),
        estimate_basis="one token per character for upload planning",
        sha256={name: compute_sha256(folder / name) for name in REPORT_FILES},
    ))
    _verify_summary(folder, summary)
    prior._write_text(folder / "COMPLETED", compute_sha256(folder / "summary.json") + "\n")
    return summary


def _prune_checkpoints(folder, summary):
    if summary["keep_raw_results"]:
        return
    for arm in ARMS:
        kept = _checkpoint_epochs(arm, summary["trajectory_peaks"], False)
        for epoch in MILESTONES:
            if epoch not in kept:
                _checkpoint_path(folder, arm, epoch).unlink(missing_ok=True)


def read_status(folder):
    folder = Path(folder).resolve()
    marker = folder / "COMPLETED"
    if marker.exists():
        summary = prior.read_json(folder / "summary.json")
        if marker.read_text().strip() != compute_sha256(folder / "summary.json"):
            raise ValueError("Invalid early-regime completion marker")
        _verify_summary(folder, summary)
        return summary
    arms = {}
    for arm in ARMS:
        progress = folder / arm / "progress.json"
        failure = folder / arm / "health_gate_failure.json"
        arms[arm] = dict(epoch=len(prior.read_json(progress)["epochs"]) if progress.exists() else 0,
                         health_gate_failure=prior.read_json(failure) if failure.exists() else None)
    parity_path = folder / "lineage_parity.json"
    parity = prior.read_json(parity_path) if parity_path.exists() else None
    rejected = (parity is not None and (not parity["passed"] or not parity["anchor_tp10_matches"])) or any(
        arm["health_gate_failure"] for arm in arms.values())
    status = "rejected" if rejected else "incomplete" if folder.exists() else "not_started"
    return dict(status=status, arms=arms, lineage_parity=parity, pass_gate=False if rejected else None)


def run_pilot(data_root, clean_run_dir, prior_pilot_dir, output_root, run_id, *, seed=SEED,
              resume=False, keep_raw_results=False):
    folder = prior.output_directory(output_root, run_id)
    data_root, clean_dir, prior_dir = (
        Path(path).resolve() for path in (data_root, clean_run_dir, prior_pilot_dir)
    )
    for protected in (data_root, clean_dir, prior_dir.parent):
        if folder.is_relative_to(protected) or protected.is_relative_to(folder):
            raise ValueError("Early-regime output must be separate from data, clean models and the first pilot")
    if seed != SEED:
        raise ValueError(f"This comparison is pinned to seed {SEED}")
    lineage, prior_rows = verify_prior_pilot(prior_dir)
    source, cohorts, selection = _checked_cohort(data_root, seed)
    parent_path = clean_dir / prior.PARENT_FILE

    with recovery_lock(folder):
        if (folder / "COMPLETED").exists():
            summary = read_status(folder)
            saved = prior.read_json(folder / "plan.json")
            if (saved["schema"], saved["data_root"], saved["parent"], saved["prior_pilot_lineage"],
                    saved["keep_raw_results"]) != (PLAN_SCHEMA, str(data_root), str(parent_path), lineage,
                                                  keep_raw_results):
                raise ValueError("Completed early-regime settings differ; use a new RUN_ID")
            _prune_checkpoints(folder, summary)
            return summary
        if folder.exists() and not resume:
            raise FileExistsError(f"Set RESUME=True to continue {folder}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the early-regime pilot")

        counts = prior.cohort_counts(cohorts)
        image_count = counts["train"]["images"]
        settings = {arm: arm_recipe(arm, image_count) for arm in ARMS}
        batch_size = settings[ANCHOR_ARM]["batch"]
        if image_count % batch_size == 1:
            raise ValueError("A final singleton batch is incompatible with BatchNorm training")
        payload, parent_hash = verify_parent_checkpoint(
            str(parent_path), expected_hash=prior.PARENT_SHA256, require_completed=True,
            expected_seed=seed, target_epoch=24,
        )
        prior_plan = prior.read_json(prior_dir / "plan.json")
        plan = dict(
            schema=PLAN_SCHEMA, data_root=str(data_root), seed=seed, parent=str(parent_path), parent_sha256=parent_hash,
            roles_sha256=prior.ROLES_SHA256, cohort_sha256=COHORT_SHA256, cohorts=counts, development_selection=selection,
            prior_pilot_lineage=lineage, evaluation=prior_plan["evaluation"], preprocessing=prior_plan["preprocessing"],
            arms=settings, milestones=list(MILESTONES), anchor=dict(arm=ANCHOR_ARM, epoch=ANCHOR_EPOCH, target_fpir=.10),
            comparison_epochs=list(COMPARISON_EPOCHS), bootstrap_replicates=BOOTSTRAP_REPLICATES,
            bootstrap_seed=SEED, family_alpha=FAMILY_ALPHA, comparisons=len(ARMS) * len(COMPARISON_EPOCHS),
            minimum_ep10_over_ep5=RETENTION_MIN, keep_raw_results=keep_raw_results,
            implementation=files_for_protocol(), prior_pilot_module_sha256=PRIOR_MODULE_SHA256,
            pilot_sha256=compute_sha256(__file__), torch=str(torch.__version__), cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(), numpy=np.__version__, **prior._opencv_provenance(),
        )
        folder.mkdir(exist_ok=True)
        plan_file = folder / "plan.json"
        if plan_file.exists() and prior.read_json(plan_file) != plan:
            raise ValueError("Early-regime plan differs from the last checkpoint; use a new RUN_ID")
        atomic_json(plan_file, plan)
        plan_hash = compute_sha256(plan_file)

        loader = torch.utils.data.DataLoader(
            prior.TrainingImages(source, cohorts["train"], seed),
            batch_sampler=EpochBatchSampler(image_count, batch_size, seed),
            num_workers=4, prefetch_factor=4, pin_memory=True, persistent_workers=True,
            multiprocessing_context="spawn", worker_init_fn=initialize_worker,
            generator=torch.Generator().manual_seed(seed),
        )
        dev_rows = [row for group in prior.DEV_GROUP_SIZES for row in cohorts[group]]
        dev_pixels = np.stack([prior._pixels(source / row[3]) for row in dev_rows])
        runtime = dict(plan_hash=plan_hash, loader=loader, dev_pixels=dev_pixels, dev_rows=dev_rows,
                       parent=payload["backbone_state_dict"], seed=seed, keep_raw_results=keep_raw_results)
        histories, paired = {}, {}
        for arm in MAGFACE_ARMS:
            histories[arm], paired[arm] = _run_arm(folder / arm, settings[arm], ANCHOR_EPOCH, **runtime)
        parity = lineage_parity(histories, lineage)
        atomic_json(folder / "lineage_parity.json", parity)
        if not parity["passed"] or not parity["anchor_tp10_matches"]:
            raise RuntimeError("Epoch 3 lineage or Anchor count differs; inspect lineage_parity.json")

        for arm in ARMS:
            histories[arm], paired[arm] = _run_arm(folder / arm, settings[arm], MILESTONES[-1], **runtime)
        analysis = _summarize(histories, paired, parity, lineage)
        summary = _publish(folder, plan_hash, histories, analysis, lineage, prior_rows, keep_raw_results)
        _prune_checkpoints(folder, summary)
        return summary


def verify_existing(data_root, clean_run_dir, prior_pilot_dir):
    verified = prior.verify_existing(data_root, clean_run_dir)
    lineage, _ = verify_prior_pilot(prior_pilot_dir)
    _, cohorts, _ = _checked_cohort(data_root, SEED)
    return dict(**verified, prior_pilot_code_sha256=PRIOR_MODULE_SHA256, prior_pilot_lineage=lineage,
                prior_pilot_status="completed", cohort_sha256=COHORT_SHA256,
                development_rows=dict(gallery=sum(row[0] == "gallery" for row in cohorts["registered"]),
                                      probe=sum(row[0] == "probe" for row in cohorts["registered"]),
                                      unknown=len(cohorts["unknown"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify the clean models, prior pilot and cohort without training")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--clean-run-dir", required=True)
    parser.add_argument("--prior-pilot-dir", required=True)
    args = parser.parse_args()
    print(json.dumps(verify_existing(args.data_root, args.clean_run_dir, args.prior_pilot_dir), indent=2))

