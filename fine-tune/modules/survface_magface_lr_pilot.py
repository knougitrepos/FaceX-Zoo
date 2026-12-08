"""Identity-disjoint SurvFace development comparison of two MagFace backbone LRs."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import torch

from .alignment_resume import atomic_json, recovery_lock
from .baseline_policy import DEFAULT_AUGMENTATION
from .checkpoint_manager import compute_sha256, load_checkpoint, verify_parent_checkpoint
from .clean_benchmarks import embed, survface_roc
from .clean_campaign import verified_model
from .clean_training import (
    files_for_protocol, final_artifact, finetune_health_issue, make_model,
    optimizer_for, recipe, train_epoch,
)
from .dataset import apply_face_augmentation
from .input_pipeline import EpochBatchSampler, initialize_worker
from .trainer import set_seed


SEED = 8972
ARMS = {"blr_1e4": 1e-4, "blr_3e4": 3e-4}
MILESTONES = (3, 5, 10)
DEV_GROUP_SIZES = {"registered": 256, "unknown": 512}
DEV_IMAGES = 8
GALLERY_IMAGES = 2
FR_IDENTITIES = 4255
TRAIN_IDENTITIES = 3487
TRAIN_IMAGES = 166_432
ROLE_FILE = "protocols/shared_v1/9aeb13b96df3ae0e1912/roles.csv"
ROLES_SHA256 = "be171ed212db0c8115230a91d80df9db3a93cd5ea017218626cbc37dcd8dce4c"
PARENT_FILE = "parent/epoch_24_b12c419fc0a7.pt"
PARENT_SHA256 = "d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c"
PLAN_SCHEMA = "survface-magface-lr-pilot-v3"
PREPARED_OPENCV = "5.0.0"
GATE = dict(target_fpir=0.10, bootstrap_replicates=10_000,
            bootstrap_seed=SEED, ci_level=0.95, minimum_delta_ci_lower=0.0)
GUIDE = """# SurvFace MagFace 백본 학습률 대조

UCFace Table I 비압축 성능 재현을 위한 학습 레시피를 비교한다. 같은 VGGFace2
Parent에서 MagFace를 10 epoch 학습했다. Epoch 1~3은 head와 BN을 예열한다.
Epoch 4부터 BN2d의 통계와 파라미터를 고정하고 백본 기본 학습률을
0.0001과 0.0003으로 달리한다.

학습은 shared_v1의 FR 허용 신원 중 개발 신원 768명을 제외한 3,487명의
전체 166,432장을 사용한다. 공식 시험 이미지와 보정 전용 신원은 제외했다.

{selection_rule}
{selection_limitation} 특히 이미지가 많은 신원에 대해서는 이 개발 결과의
대표성이 제한된다. 아래는 개발 신원당 8장을 뽑기 전의 원본 이미지 수 분포다.

{cohort_distribution}

등록 신원 256명에서 신원당 gallery 2장과 probe 6장을 사용한다.
미등록 신원 512명에서 신원당 probe 8장을 사용한다. 두 학습률에 같은
등록·미등록 질의를 사용한다. 공식 ROC 함수인 clean_benchmarks.survface_roc는
각 모델의 미등록 최고 점수 4,096개로 FPIR별 임계값을 산출한다. 순위에서
정답과 점수가 같은 다른 신원은 정답보다 앞선 것으로 센다.

먼저 summary.json의 status, epoch3_parity, expansion_gate를 읽는다.
epoch3_parity.json은 epoch 3 모델 상태의 SHA-256 두 개와 loss·개발 지표의
차이를 담는다. 텐서 바이트 기준 SHA-256이 같으면 패리티를 통과한다.
epoch_comparison.csv에는 두 조건의 epoch 3·5·10과 각 목표 FPIR별로 한 행이
있다. 비율 열의 단위는 0~1이다. TPIR@20은 정답 신원이 20위 안에 들고
정답 점수가 임계값을 통과한 등록 질의의 비율이다. tp는 그 성공 건수다.
rank_failures와 threshold_failures는 순위 탈락과 순위 진입 후 점수 탈락
건수다. rank1과 top20_rate는 점수 임계값 적용 전의 순위 진입률이다.

확장 gate는 두 조건이 수치 gate와 epoch 3 패리티를 통과하고, epoch 10의
FPIR 10% TPIR@20 차이(0.0003 − 0.0001)의 95% 신뢰구간 하한이 0보다
커야 통과한다. 같은 등록 신원을 쌍으로 10,000회 복원 추출한다(seed 8972).
구간은 고정된 gallery·미등록 개발 집단과 공식 ROC 임계값 산정 방식을
조건으로 한다. 복원 추출 중에는 각 모델에서 산출한 임계값을 유지한다.
FPIR 20·5·1% 결과는 참고값이다. 공식 시험과 개발 평가는 갤러리 규모와
표본 구성이 다르므로 TPIR 절대값을 직접 비교하기 어렵다.

각 arm의 progress.json은 마지막 확정 epoch와 재개 체크포인트를 가리킨다.
COMPLETED는 검증된 최종 summary.json의 해시다. 수치 gate 실패는 arm의
health_gate_failure.json에 남는다. 중단 후에는 같은 설정에서 RESUME=True로
마지막 확정 epoch 다음부터 재개한다. KEEP_RAW_RESULTS=True는 epoch 체크포인트와
개발 임베딩을 보존한다. False는 완료 검증 후 체크포인트를 정리하고 집계와 출처를
남긴다. 각 arm의 최종 epoch 10 체크포인트는 보존한다. False 모드에서 개별 질의의
실패나 다른 임계값을 재분석하려면 재추론이 필요하다.
"""


def read_json(path):
    return json.loads(path.read_bytes())


def _ordered(values, seed):
    return sorted(values, key=lambda value: (hashlib.sha256(f"{seed}/{value}".encode()).digest(), value))


def load_cohort(data_root, seed=SEED, *, include_selection=False):
    """Return disjoint cohorts and, on request, their source image counts."""
    if seed != SEED:
        raise ValueError(f"This comparison is pinned to seed {SEED}")
    folder = Path(data_root) / "QMUL-SurvFace"
    roles_file = folder / ROLE_FILE
    if compute_sha256(roles_file) != ROLES_SHA256:
        raise ValueError("Unexpected SurvFace roles.csv hash")
    eligible = defaultdict(set)
    excluded, excluded_paths = set(), set()
    with roles_file.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            identity, path = row["source_identity_id"], Path(row["image_path"])
            if row["role"].startswith("test_") or row["fr_train"] == "0":
                excluded.add(identity)
                excluded_paths.add(path.as_posix())
                continue
            if (row["fr_train"] != "1" or not identity or path.is_absolute()
                    or len(path.parts) != 3 or path.parts[:2] != ("training_set", identity)
                    or ".." in path.parts):
                raise ValueError("Unexpected path or role in the SurvFace training set")
            value = path.as_posix()
            if value in eligible[identity]:
                raise ValueError(f"Repeated training path: {value}")
            eligible[identity].add(value)
    if len(eligible) != FR_IDENTITIES or eligible.keys() & excluded:
        raise ValueError("Unexpected FR identity count or overlap with excluded identities")
    pool = _ordered((identity for identity, paths in eligible.items() if len(paths) >= DEV_IMAGES), seed)
    pool.sort(key=lambda identity: len(eligible[identity]))  # Stable sort retains SHA-256 order on ties.
    development_count = sum(DEV_GROUP_SIZES.values())
    if len(pool) < development_count:
        raise ValueError(f"Insufficient development identities with {DEV_IMAGES} distinct images")
    development_ids = _ordered(pool[:development_count], seed)
    cohorts = {}
    start = 0
    for group, size in DEV_GROUP_SIZES.items():
        identities = development_ids[start:start + size]
        cohorts[group] = [
            ("gallery" if i < GALLERY_IMAGES else "probe", identity, label, path)
            if group == "registered" else (group, identity, label, path)
            for label, identity in enumerate(identities)
            for i, path in enumerate(_ordered(eligible[identity], seed)[:DEV_IMAGES])
        ]
        start += size
    training_ids = sorted(eligible.keys() - set(development_ids))
    cohorts["train"] = [
        ("train", identity, label, path)
        for label, identity in enumerate(training_ids) for path in sorted(eligible[identity])
    ]
    identities = {key: {row[1] for row in rows} for key, rows in cohorts.items()}
    paths = {key: {row[3] for row in rows} for key, rows in cohorts.items()}
    for key, rows in cohorts.items():
        if len(rows) != len(paths[key]) or paths[key] & excluded_paths:
            raise ValueError(f"Repeated or excluded image path in {key}")
    for a, b in combinations(cohorts, 2):
        if identities[a] & identities[b] or paths[a] & paths[b]:
            raise ValueError(f"Cohort overlap: {a}, {b}")
    if len(identities["train"]) != TRAIN_IDENTITIES:
        raise ValueError(f"Expected {TRAIN_IDENTITIES} training identities")
    assert len(cohorts["train"]) == TRAIN_IMAGES, (
        f"Expected {TRAIN_IMAGES:,} training images, got {len(cohorts['train']):,}"
    )
    if not include_selection:
        return folder, cohorts
    distribution = {}
    for group, group_ids in identities.items():
        counts = [len(eligible[identity]) for identity in group_ids]
        distribution[group] = dict(min=min(counts), median=median(counts), max=max(counts))
    selection = dict(
        rule=(
            f'fr_train == "1"이고 고유 이미지가 {DEV_IMAGES}장 이상인 신원을 이미지 수와 '
            'sha256(f"{seed}/{id}")의 오름차순으로 정렬한다. '
            f'앞의 {development_count}명을 같은 시드의 해시 순으로 다시 섞은 뒤 '
            f'registered {DEV_GROUP_SIZES["registered"]}명과 '
            f'unknown {DEV_GROUP_SIZES["unknown"]}명으로 나눈다.'
        ),
        eligible_identities=len(pool),
        source_images_per_identity=distribution,
        limitation="개발 신원은 이미지가 적은 신원 쪽으로 치우쳐 있다.",
    )
    return folder, cohorts, selection


def cohort_counts(cohorts):
    return {key: dict(identities=len({row[1] for row in rows}), images=len(rows))
            for key, rows in cohorts.items()}


def _opencv_provenance():
    current = cv2.__version__
    matches = current == PREPARED_OPENCV
    return dict(
        opencv=current,
        prepared_opencv=PREPARED_OPENCV,
        opencv_matches_prepared=matches,
        opencv_warning=None if matches else (
            f"Current OpenCV {current} differs from the prepared data's OpenCV {PREPARED_OPENCV}."
        ),
    )


def _pixels(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return cv2.resize(image, (112, 112), interpolation=cv2.INTER_CUBIC)


class TrainingImages(torch.utils.data.Dataset):
    def __init__(self, folder, rows, seed):
        self.folder, self.rows, self.seed = folder, rows, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        index, epoch = key
        _, _, label, path = self.rows[index]
        rng = random.Random((self.seed << 40) ^ (epoch << 32) ^ index)
        image = apply_face_augmentation(_pixels(self.folder / path), rng=rng, options=DEFAULT_AUGMENTATION)
        normalized = (image.transpose(2, 0, 1).astype(np.float32) - 127.5) / 128.0
        return torch.from_numpy(normalized), label


def arm_recipe(arm, image_count):
    settings = recipe("finetune")
    settings.pop("prepared")
    settings.pop("train_hash")
    settings.pop("manifest_hash")
    return dict(settings, classes=TRAIN_IDENTITIES, epochs=10, images=image_count, backbone_lr=ARMS[arm])


def settings_at_epoch(settings, epoch):
    if epoch <= settings["warmup_epochs"]:
        return dict(settings, backbone_lr=ARMS["blr_1e4"])
    return settings


def evaluate_development(vectors, rows):
    """Score the development cohort with the official cosine ROC definition."""
    vectors = np.asarray(vectors, dtype=np.float32)
    roles = np.array([row[0] for row in rows])
    identities = np.array([row[1] for row in rows])
    if (vectors.ndim != 2 or len(vectors) != len(rows) or not np.isfinite(vectors).all()
            or not np.isin(roles, ("gallery", "probe", "unknown")).all()):
        raise ValueError("Invalid development embeddings or roles")

    gallery = roles == "gallery"
    keys, template_indices = np.unique(identities[gallery], return_inverse=True)
    if not len(keys):
        raise ValueError("Missing development gallery")
    templates = np.zeros((len(keys), vectors.shape[1]), dtype=np.float32)
    np.add.at(templates, template_indices, vectors[gallery])
    norms = np.linalg.norm(templates, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Zero development gallery template")
    templates /= norms

    registered = roles[~gallery] == "probe"
    probe_ids = identities[~gallery]
    lookup = {identity: index for index, identity in enumerate(keys)}
    if any((identity in lookup) != has_mate for identity, has_mate in zip(probe_ids, registered)):
        raise ValueError("Invalid development probe identity roles")
    scores = vectors[~gallery] @ templates.T
    best = scores.max(axis=1)
    registered_ids = probe_ids[registered]
    labels = [lookup[identity] for identity in registered_ids]
    registered_scores = scores[registered]
    genuine = np.full(len(best), np.nan, dtype=np.float32)
    genuine[registered] = registered_scores[np.arange(len(labels)), np.asarray(labels, dtype=np.intp)]
    ranks = np.zeros(len(best), dtype=np.int32)
    # Same conservative tie rule as the official evaluator.
    ranks[registered] = np.count_nonzero(registered_scores >= genuine[registered, None], axis=1)

    roc = survface_roc(best, genuine, ranks, registered)
    primary = roc[f"{GATE['target_fpir']:.2f}"]
    registered_ranks = ranks[registered]
    # Keep the float64 cutoff above the tied float32 score, as survface_roc does.
    hits = (registered_ranks <= 20) & (genuine[registered].astype(np.float64) >= primary["threshold"])
    metrics = dict(
        rank1=float((registered_ranks == 1).mean()),
        top20_rate=float((registered_ranks <= 20).mean()),
        roc=roc,
    )
    return metrics, hits, registered_ids


def paired_bootstrap(control, experimental, registered_ids, seed=SEED):
    control, experimental, registered_ids = map(np.asarray, (control, experimental, registered_ids))
    if (registered_ids.ndim != 1 or not len(registered_ids)
            or control.shape != registered_ids.shape or experimental.shape != registered_ids.shape):
        raise ValueError("Expected paired probe outcomes and registered identity labels")
    diff = experimental.astype(float) - control.astype(float)
    _, index, counts = np.unique(registered_ids, return_inverse=True, return_counts=True)
    if len(set(counts)) != 1:
        raise ValueError("Each registered identity must have the same number of probes")
    per_id = np.bincount(index, weights=diff) / counts
    sampled = np.random.default_rng(seed).choice(per_id, (GATE["bootstrap_replicates"], len(per_id)))
    return float(diff.mean()), np.quantile(sampled.mean(1), [0.025, 0.975]).tolist()


def model_state_sha256(state_dict):
    """Hash the named tensors, independent of checkpoint serialization and device."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        tensor = tensor.detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)])
        digest.update((header + "\n").encode("utf-8"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def epoch3_parity(control, experimental):
    a, b = control["development"], experimental["development"]
    differences = dict(
        loss=experimental["loss"] - control["loss"],
        rank1=b["rank1"] - a["rank1"],
        top20_rate=b["top20_rate"] - a["top20_rate"],
        roc={target: {field: b["roc"][target][field] - value for field, value in point.items()}
             for target, point in a["roc"].items()},
    )
    hashes = dict(blr_1e4=control["model_state_sha256"], blr_3e4=experimental["model_state_sha256"])
    return dict(passed=hashes["blr_1e4"] == hashes["blr_3e4"], model_state_sha256=hashes,
                experimental_minus_control=differences)


@torch.inference_mode()
def _evaluate_epoch(backbone, pixels, rows):
    backbone.eval()
    vectors = np.concatenate([embed(backbone, pixels[i:i + 128]) for i in range(0, len(pixels), 128)])
    metrics, hits, ids = evaluate_development(vectors, rows)
    return metrics, hits, ids, vectors


def _commit_epoch(folder, model, optimizer, plan_hash, rows, paired):
    epoch = rows[-1]["epoch"]
    path = folder / f"epoch_{epoch:02d}.pt"
    temp = path.with_suffix(".tmp")
    model_state = model.state_dict()
    if epoch == MILESTONES[0]:
        rows[-1]["model_state_sha256"] = model_state_sha256(model_state)
    torch.save(dict(epoch=epoch, plan_sha256=plan_hash, model=model_state,
                    optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all(), python_rng=random.getstate(),
                    numpy_rng=np.random.get_state(), paired=paired), temp)
    temp.replace(path)
    atomic_json(folder / "progress.json", dict(plan_sha256=plan_hash, epochs=rows, checkpoint=path.name,
                                               checkpoint_sha256=compute_sha256(path)))


def _restore_epoch(folder, model, optimizer, plan_hash):
    progress_path = folder / "progress.json"
    if not progress_path.exists():
        return [], None
    progress = read_json(progress_path)
    rows = progress["epochs"]
    epoch = len(rows)
    filename = f"epoch_{epoch:02d}.pt"
    if (progress["plan_sha256"] != plan_hash or not 1 <= epoch <= 10
            or progress["checkpoint"] != filename
            or [row["epoch"] for row in rows] != list(range(1, epoch + 1))):
        raise ValueError(f"Invalid progress or settings in {folder}")
    checkpoint = folder / filename
    if compute_sha256(checkpoint) != progress["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch in {folder}")
    state = load_checkpoint(str(checkpoint))
    if (state["epoch"], state["plan_sha256"]) != (epoch, plan_hash):
        raise ValueError(f"Checkpoint does not match progress in {folder}")
    if epoch == MILESTONES[0] and rows[-1]["model_state_sha256"] != model_state_sha256(state["model"]):
        raise ValueError(f"Epoch 3 model state hash does not match progress in {folder}")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    return rows, state["paired"]


def _run_arm(folder, settings, plan_hash, stop_epoch, train_loader, dev_pixels, dev_rows,
             parent, seed, keep_raw_results):
    folder.mkdir(exist_ok=True)
    failure = folder / "health_gate_failure.json"
    if failure.exists():
        raise RuntimeError(f"Previous health gate failed: {failure}")
    set_seed(seed)
    model = make_model("finetune", settings, parent)
    optimizer = optimizer_for(model, "finetune", settings_at_epoch(settings, 1))
    rows, paired = _restore_epoch(folder, model, optimizer, plan_hash)
    for epoch in range(len(rows) + 1, stop_epoch + 1):
        try:
            loss = train_epoch(model, optimizer, "finetune", settings_at_epoch(settings, epoch),
                               train_loader, epoch)
        except FloatingPointError as error:
            atomic_json(failure, dict(epoch=epoch, detail=str(error), pass_gate=False))
            raise
        with torch.no_grad():
            directions = torch.nn.functional.normalize(model.head.weight, dim=0)
            row = dict(epoch=epoch, loss=loss, head_direction_norm=float(directions.mean(1).norm()),
                       output_bn_weight_l2=float(model.backbone.bn.weight.norm()),
                       ending_lrs=[group["lr"] for group in optimizer.param_groups])
        issue = finetune_health_issue(row, rows, settings["warmup_epochs"])
        if issue:
            atomic_json(failure, dict(epoch=epoch, detail=issue, metrics=row, pass_gate=False))
            raise RuntimeError(f"{folder.name} epoch {epoch} health gate: {issue}")
        if epoch in MILESTONES:
            row["development"], hits, ids, vectors = _evaluate_epoch(model.backbone, dev_pixels, dev_rows)
            if epoch == MILESTONES[-1]:
                paired = hits, ids
            if keep_raw_results:
                np.savez(folder / f"dev_epoch_{epoch:02d}.npz", embeddings=vectors, rows=dev_rows)
        rows.append(row)
        _commit_epoch(folder, model, optimizer, plan_hash, rows, paired)
        print(f"{folder.name} epoch {epoch}: loss {loss:.5f}, health gate passed", flush=True)
        if "development" in row:
            print(json.dumps(row["development"]), flush=True)
    return rows, paired


def _write_text(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def _verified_summary(folder):
    summary = read_json(folder / "summary.json")
    bundle = read_json(folder / "bundle.json")
    required = {"summary.json", "epoch_comparison.csv", "HOW_TO_READ.md", "plan.json"}
    if set(bundle["sha256"]) != required or any(
            compute_sha256(folder / name) != digest for name, digest in bundle["sha256"].items()):
        raise ValueError("Invalid pilot summary bundle")
    if (summary["status"] != "completed" or summary["plan_sha256"] != bundle["sha256"]["plan.json"]
            or bundle["sha256"]["epoch_comparison.csv"] != summary["epoch_comparison_sha256"]):
        raise ValueError("Invalid pilot summary or plan")
    return summary


def _publish(folder, plan_hash, histories, parity, expansion, keep_raw_results):
    output = io.StringIO(newline="")
    private_fields = {"development", "ending_lrs", "model_state_sha256"}
    rows = []
    for arm, history in histories.items():
        for row in history:
            if "development" not in row:
                continue
            development = row["development"]
            common = dict(arm=arm, **{key: value for key, value in row.items() if key not in private_fields},
                          rank1=development["rank1"], top20_rate=development["top20_rate"])
            rows.extend(dict(common, **point) for point in development["roc"].values())
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _write_text(folder / "epoch_comparison.csv", output.getvalue())
    selection = read_json(folder / "plan.json")["development_selection"]
    distribution = ["| 집단 | 최소 | 중앙값 | 최대 |", "|---|---:|---:|---:|"]
    for group, counts in selection["source_images_per_identity"].items():
        distribution.append(f"| {group} | {counts['min']} | {counts['median']:g} | {counts['max']} |")
    _write_text(folder / "HOW_TO_READ.md", GUIDE.format(
        selection_rule=selection["rule"], selection_limitation=selection["limitation"],
        cohort_distribution="\n".join(distribution),
    ))
    summary = dict(status="completed", plan_sha256=plan_hash, epoch3_parity=parity,
                   pass_gate=expansion["pass_gate"], expansion_gate=expansion,
                   keep_raw_results=keep_raw_results, epoch_comparison_sha256=compute_sha256(
                       folder / "epoch_comparison.csv"), epoch_comparison=rows)
    atomic_json(folder / "summary.json", summary)
    names = ["summary.json", "epoch_comparison.csv", "HOW_TO_READ.md", "plan.json"]
    sizes = {name: (folder / name).stat().st_size for name in names}
    atomic_json(folder / "bundle.json", dict(recommended_order=names, bytes_by_file=sizes,
                total_bytes=sum(sizes.values()),
                estimated_tokens=sum(len((folder / name).read_text(encoding="utf-8")) for name in names),
                estimate_basis="one token per character for upload planning",
                sha256={name: compute_sha256(folder / name) for name in names}))
    verified = _verified_summary(folder)
    _write_text(folder / "COMPLETED", compute_sha256(folder / "summary.json") + "\n")
    return verified


def _prune_checkpoints(folder, summary):
    if not summary["keep_raw_results"]:
        for arm in ARMS:
            for epoch in range(1, MILESTONES[-1]):
                checkpoint = folder / arm / f"epoch_{epoch:02d}.pt"
                if checkpoint.resolve().parent != folder / arm:
                    raise ValueError(f"Checkpoint outside the pilot arm: {checkpoint}")
                checkpoint.unlink(missing_ok=True)


def read_status(folder):
    folder = Path(folder)
    marker = folder / "COMPLETED"
    if marker.exists():
        summary = _verified_summary(folder)
        if marker.read_text().strip() != compute_sha256(folder / "summary.json"):
            raise ValueError("Invalid pilot completion marker")
        return summary
    arms = {}
    for arm in ARMS:
        progress = folder / arm / "progress.json"
        failure = folder / arm / "health_gate_failure.json"
        arms[arm] = dict(epoch=len(read_json(progress)["epochs"]) if progress.exists() else 0,
                         health_gate_failure=read_json(failure) if failure.exists() else None)
    parity_path = folder / "epoch3_parity.json"
    parity = read_json(parity_path) if parity_path.exists() else None
    rejected = (parity is not None and not parity["passed"]) or any(
        arm["health_gate_failure"] for arm in arms.values())
    status = "rejected" if rejected else "incomplete" if folder.exists() else "not_started"
    return dict(status=status, arms=arms, epoch3_parity=parity, pass_gate=False if rejected else None)


def output_directory(output_root, run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Use letters, digits, hyphen or underscore in RUN_ID")
    return (Path(output_root).resolve() / run_id).resolve()


def run_pilot(data_root, clean_run_dir, output_root, run_id, *, seed=SEED, resume=False,
              keep_raw_results=False):
    folder = output_directory(output_root, run_id)
    clean_dir, data_root = Path(clean_run_dir).resolve(), Path(data_root).resolve()
    for protected in (clean_dir, data_root):
        if folder.is_relative_to(protected) or protected.is_relative_to(folder):
            raise ValueError("Pilot output must be separate from the clean run and source data")
    if seed != SEED:
        raise ValueError(f"This comparison is pinned to seed {SEED}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the development comparison")
    with recovery_lock(folder):
        if (folder / "COMPLETED").exists():
            summary = read_status(folder)
            saved = read_json(folder / "plan.json")
            if (saved["schema"], saved["data_root"], saved["parent"], saved["keep_raw_results"]) != (
                    PLAN_SCHEMA, str(data_root), str(clean_dir / PARENT_FILE), keep_raw_results):
                raise ValueError("Completed pilot settings differ; use a new RUN_ID")
            _prune_checkpoints(folder, summary)
            return summary
        if folder.exists() and not resume:
            raise FileExistsError(f"Set RESUME=True to continue {folder}")
        source, cohorts, selection = load_cohort(data_root, seed, include_selection=True)
        counts = cohort_counts(cohorts)
        image_count = counts["train"]["images"]
        settings = {arm: arm_recipe(arm, image_count) for arm in ARMS}
        batch_size = settings["blr_1e4"]["batch"]
        if image_count % batch_size == 1:
            raise ValueError("A final singleton batch is incompatible with all-image BatchNorm training")
        parent_path = clean_dir / PARENT_FILE
        payload, parent_hash = verify_parent_checkpoint(str(parent_path), expected_hash=PARENT_SHA256,
                                                        require_completed=True, expected_seed=seed,
                                                        target_epoch=24)
        folder.mkdir(exist_ok=True)
        plan = dict(schema=PLAN_SCHEMA, data_root=str(data_root), seed=seed,
                    parent=str(parent_path), parent_sha256=parent_hash, roles_sha256=ROLES_SHA256,
                    cohort_sha256=hashlib.sha256(json.dumps(cohorts, sort_keys=True).encode()).hexdigest(),
                    cohorts=counts, development_selection=selection,
                    evaluation=dict(protocol="clean_benchmarks.survface_roc", score="cosine",
                                    threshold_source="development_unknown", fpir_targets=[.20, .10, .05, .01]),
                    arms=settings, milestones=list(MILESTONES), gate=GATE,
                    keep_raw_results=keep_raw_results, implementation=files_for_protocol(),
                    pilot_sha256=compute_sha256(__file__), torch=str(torch.__version__),
                    cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                    numpy=np.__version__, preprocessing="BGR bicubic 112x112, (x - 127.5) / 128",
                    **_opencv_provenance())
        plan_file = folder / "plan.json"
        if plan_file.exists() and read_json(plan_file) != plan:
            raise ValueError("Pilot plan changed since the last checkpoint; use a new RUN_ID")
        atomic_json(plan_file, plan)
        plan_hash = compute_sha256(plan_file)

        train_loader = torch.utils.data.DataLoader(
            TrainingImages(source, cohorts["train"], seed),
            batch_sampler=EpochBatchSampler(image_count, batch_size, seed),
            num_workers=4, prefetch_factor=4, pin_memory=True, persistent_workers=True,
            multiprocessing_context="spawn", worker_init_fn=initialize_worker,
            generator=torch.Generator().manual_seed(seed),
        )
        dev_rows = [row for group in DEV_GROUP_SIZES for row in cohorts[group]]
        dev_pixels = np.stack([_pixels(source / row[3]) for row in dev_rows])
        results = {}
        for stop_epoch in (3, 10):
            for arm, arm_settings in settings.items():
                results[arm] = _run_arm(folder / arm, arm_settings, plan_hash, stop_epoch, train_loader,
                                        dev_pixels, dev_rows, payload["backbone_state_dict"], seed,
                                        keep_raw_results)
            if stop_epoch == 3:
                parity = epoch3_parity(results["blr_1e4"][0][2], results["blr_3e4"][0][2])
                atomic_json(folder / "epoch3_parity.json", parity)
                if not parity["passed"]:
                    raise RuntimeError("Epoch 3 parity failed; inspect epoch3_parity.json")
        histories = {arm: result[0] for arm, result in results.items()}
        control, ids = results["blr_1e4"][1]
        experimental, experimental_ids = results["blr_3e4"][1]
        if not np.array_equal(ids, experimental_ids) or len(np.unique(ids)) != DEV_GROUP_SIZES["registered"]:
            raise ValueError("Final development probes differ between arms")
        delta, ci = paired_bootstrap(control, experimental, ids, GATE["bootstrap_seed"])
        expansion = dict(delta_tpir=delta, ci95=ci, health_gate_passed=True, epoch3_parity_passed=parity["passed"],
                         pass_gate=ci[0] > GATE["minimum_delta_ci_lower"], **GATE)
        summary = _publish(folder, plan_hash, histories, parity, expansion, keep_raw_results)
        _prune_checkpoints(folder, summary)
        return summary


def verify_existing(data_root, clean_run_dir):
    """Read-only CLI checks for the protected implementation, artifacts and cohort."""
    root, run = Path(data_root).resolve(), Path(clean_run_dir).resolve()
    recorded = read_json(run / "parent" / "plan.json")["implementation"]
    current = files_for_protocol()
    if len(current) != 28 or current != recorded:
        raise ValueError("Current implementation differs from the clean Parent's 28 file hashes")
    checkpoint, receipt = final_artifact(run / "parent")
    if checkpoint != run / PARENT_FILE or receipt["sha256"] != PARENT_SHA256:
        raise ValueError("Unexpected clean Parent")
    verify_parent_checkpoint(str(checkpoint), expected_hash=PARENT_SHA256, require_completed=True,
                             expected_seed=SEED, target_epoch=24)
    checks = []
    for ds in ("tinyface", "scface", "survface"):
        for head in ("cosface", "adaface", "magface", "arcface"):
            verified_model(root, run, "paper_table1", "clean_parent", ds, head, SEED)
            checks.append(f"{ds}/{head}")
    _, cohorts, selection = load_cohort(root, include_selection=True)
    return dict(implementation_hashes=len(current), verified_parent=receipt["sha256"],
                verified_models=checks, cohort=cohort_counts(cohorts),
                development_selection=selection, overlap_check="passed",
                excluded_roles="test_* and fr_train=0", **_opencv_provenance())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read-only verification of the clean Parent, models and pilot cohort")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--clean-run-dir", required=True)
    args = parser.parse_args()
    print(json.dumps(verify_existing(args.data_root, args.clean_run_dir), indent=2))

