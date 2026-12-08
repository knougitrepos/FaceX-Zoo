"""Evaluate completed SurvFace backbones under the official QMUL MATLAB protocol."""

import argparse
import csv
import io
import json
import logging
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .alignment_resume import atomic_json, recovery_lock
from .backbone_factory import build_backbone
from .checkpoint_manager import compute_sha256, load_checkpoint, verify_parent_checkpoint
from .clean_benchmarks import DATA, checked, evaluation_rows, survface_roc
from .clean_campaign import verified_model
from .clean_protocols import TABLE_I, TABLE_XIII
from .clean_training import files_for_protocol, final_artifact
from .control_geometry import read_bgr

logger = logging.getLogger("fine_tune.survface_matlab_eval")

SEED = 8972
PLAN_SCHEMA = "survface-matlab-protocol-eval-v1"
PARENT_FILE = "parent/epoch_24_b12c419fc0a7.pt"
PARENT_SHA256 = "d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c"
PRIOR_PILOT1_SHA256 = "bd98f01fd7e6d892d3d05d9d3a5e1be957a9c14d301abdc20a9f67fad789f652"
PRIOR_PILOT2_SHA256 = "2285727ab642a0bf08c583edf2706c4a943e50e894d1c9be99b250a78d6f3aad"
CONSTRUCT_TEMPLATE_SHA256 = "02b92266253c7c0d7d84e902d73ef93c7e47cd28a21cf421172a9020ce75ff83"
MODELS = ("clean_parent", "cosface", "adaface", "magface", "arcface")
PROTOCOLS = (
    "unit_mean_renorm_cosine",
    "matlab_unit_unnorm_euclid",
    "matlab_raw_unnorm_euclid",
    "raw_mean_norm_cosine",
)
FPIR_TARGETS = (0.30, 0.20, 0.10, 0.05, 0.01)
OFFICIAL_COUNTS = (60_294, 3_000, 60_423, 121_736)

GUIDE = """# SurvFace 원저자 공식 MATLAB 평가 프로토콜 비교 안내

## 1. 실험 목적과 비교 조건
동일한 완료 백본 가중치(`clean_mfn1024_s8972_v3`의 `clean_parent` 및 `paper_table1` 40-epoch
`cosface`, `adaface`, `magface`, `arcface` 총 5종)를 재학습 없이 그대로 고정하고, QMUL-SurvFace 공식
시험셋(갤러리 3,000명 60,294장, 등록 질의 60,423장, 미등록 질의 121,736장)에서 갤러리 템플릿 구성 및
유사도/거리 계산 수식에 따른 `TPIR@20 @ FPIR` 변화를 비교한다.

비교하는 4가지 프로토콜(`protocol` 열)은 다음과 같다:
1. `unit_mean_renorm_cosine`: 현행 로컬 기준선(`clean_benchmarks.evaluate_survface`). 개별 이미지를
   먼저 L2 정규화한 뒤 신원별 평균을 내고, 그 평균 벡터를 다시 길이 1로 재정규화하여 코사인 유사도로 검색한다.
   이 결과는 기존 `04_origin_and_export.ipynb` 및 `parent_validation`의 기록된 수치와 정확히 일치해야 한다.
2. `matlab_unit_unnorm_euclid`: QMUL 원저자 공식 MATLAB 스크립트(`construct_template.m` +
   `test_open_set_face_identification.m`)에 단위 정규화 특징(`||x|| = 1`)을 입력한 조건. 신원별 평균 후
   재정규화를 하지 않으며(`||template|| <= 1`), 질의와 템플릿 사이의 유클리드 거리(`pdist2(..., 'euclidean')`)가
   작을수록 유사한 것으로 판정한다.
3. `matlab_raw_unnorm_euclid`: 원저자 공식 MATLAB 스크립트에 정규화 전 백본 출력(`raw feats`)을 그대로
   입력한 조건. 신원별 산술 평균 후 재정규화 없이 유클리드 거리로 검색한다.
4. `raw_mean_norm_cosine`: 정규화 전 백본 출력(`raw feats`)을 먼저 신원별로 평균(특징 norm이 큰 고화질
   이미지가 더 큰 비중을 가짐)낸 뒤, 최종 템플릿과 질의를 L2 정규화하여 코사인 유사도로 검색한다.

## 2. 임계값 산정 방식 구분 (`threshold_mode` 열)
- `exact_roc`: `clean_benchmarks.survface_roc`와 동일한 순서통계 정의다. 미등록 질의 121,736건의 최단 거리
  (또는 최고 유사도) 분포에서 실제 오수용률이 목표 FPIR(`0.20, 0.10, 0.05, 0.01`) 이하가 되도록 보수적 임계값을
  정하고, 동점 템플릿은 정답보다 앞선 순위로 센다. 서로 다른 프로토콜을 동일 FPIR 예산에서 엄밀히 비교할 때 우선 사용한다.
- `matlab_grid`: 원저자 `test_open_set_face_identification.m`의 1,001개 등간격 임계값 격자(`min:step:max`,
  `strict <` 비교, MATLAB stable sort Top-20)에서 `|FPIR - target|`이 가장 작은 격자점을 고르는 방식이다.
  격자 간격 때문에 `realized_fpir`가 목표치보다 약간 크거나 작을 수 있으므로 반드시 `realized_fpir`와 `fp` 건수를
  함께 확인해야 한다. 원저자 스크립트가 출력하는 `FPIR = 0.30`과 전체 곡선 면적(`matlab_auc`)도 함께 기록한다.

## 3. 주요 파일과 읽기 순서
1. `summary.json`: 실행 완료 상태(`status`), 기존 `04` 결과와의 일치 검증(`baseline_parity_passed`), 모델·프로토콜별
   템플릿 norm 통계(`template_norms`), Closed-set 순위(`rank1`, `top20_rate`), 운영점별 지표 요약.
2. `protocol_comparison.csv`: 모델 × 프로토콜 × 임계값 모드 × 목표 FPIR 단위의 전체 비교표(비율 단위는 0~1).
3. `HOW_TO_READ.md`: 본 해석 안내 문서.
4. `plan.json`: 입력 체크포인트 해시, MATLAB 스크립트 해시, 하드웨어 및 보존 옵션 기록.

## 4. 원본 보존 옵션과 해석 한계
- `KEEP_RAW_RESULTS=False`(기본값)는 요약 검증 후 질의별 상세 배열을 남기지 않고 경량 요약본만 보존한다.
  질의별 점수 분포나 카메라별 세부 분해가 필요하면 `KEEP_RAW_RESULTS=True`로 별도 `RUN_ID`에서 실행해야 한다.
- 본 평가는 이미 완료된 고정 모델들의 채점 프로토콜 민감도를 확인하는 진단이며, 공식 시험셋 결과를 근거로 학습
  하이퍼파라미터나 체크포인트를 역선택하는 데 사용하지 않는다.
"""


def read_json(path):
    return json.loads(Path(path).read_bytes())


def output_directory(output_root, run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Use letters, digits, hyphen or underscore in RUN_ID")
    return (Path(output_root).resolve() / run_id).resolve()


def _trapz(y, x):
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def matlab_grid_roc(min_dist_unknown, min_dist_mated_top20, targets=FPIR_TARGETS):
    """Replicate QMUL test_open_set_face_identification.m 1,001-point threshold search."""
    scores1 = np.asarray(min_dist_unknown, dtype=np.float64)
    gt_scores = np.asarray(min_dist_mated_top20, dtype=np.float64)
    if not len(scores1) or not len(gt_scores) or not np.isfinite(scores1).all():
        raise ValueError("Invalid distance populations for MATLAB ROC")
    low, high = float(scores1.min()), float(scores1.max())
    if high == low:
        thresholds = np.array([low], dtype=np.float64)
    else:
        step = (high - low) / 1000.0
        count = int(np.floor((high - low) / step)) + 1
        thresholds = low + np.arange(count, dtype=np.float64) * step
        thresholds = thresholds[thresholds <= high + 1e-12 * max(1.0, abs(high))]

    # Vectorized form of sum(scores1 < threshold) and sum(gt_scores < threshold) via sorted search.
    sorted_neg = np.sort(scores1)
    finite_gt = np.sort(gt_scores[np.isfinite(gt_scores)])
    fp_counts = np.searchsorted(sorted_neg, thresholds, side="left")
    tp_counts = np.searchsorted(finite_gt, thresholds, side="left")
    fpirs = fp_counts / len(scores1)
    fnirs = 1.0 - (tp_counts / len(gt_scores))

    order = np.argsort(fpirs, kind="stable")
    fpirs = fpirs[order]
    fnirs = fnirs[order]
    thresholds = thresholds[order]
    fp_counts = fp_counts[order]
    tp_counts = tp_counts[order]
    tpirs = 1.0 - fnirs
    auc = _trapz(tpirs, fpirs) if len(fpirs) > 1 else 0.0

    rank_ok_count = int(len(finite_gt))
    rank_failures = int(len(gt_scores) - rank_ok_count)
    points = {}
    for target in targets:
        idx = int(np.argsort(np.abs(fpirs - target), kind="stable")[0])
        tp = int(tp_counts[idx])
        fp = int(fp_counts[idx])
        points[f"{target:.2f}"] = dict(
            target_fpir=target,
            threshold=float(thresholds[idx]),
            fp=fp,
            unknown=int(len(scores1)),
            realized_fpir=float(fpirs[idx]),
            tp=tp,
            registered=int(len(gt_scores)),
            tpir_at_20=float(tpirs[idx]),
            rank_failures=rank_failures,
            threshold_failures=rank_ok_count - tp,
        )
    return points, auc


def build_gallery_templates(gallery_raw, gallery_unit, template_indices, num_templates):
    """Construct gallery templates for all four protocols from raw and unit gallery embeddings."""
    counts = np.bincount(template_indices, minlength=num_templates).astype(np.float64)
    if (counts <= 0).any():
        raise ValueError("Every gallery identity must have at least one image")

    # 1) Exact local baseline: float32 sum of float32 unit vectors, then L2 normalize in float32.
    unit_sum_f32 = np.zeros((num_templates, gallery_unit.shape[1]), dtype=np.float32)
    np.add.at(unit_sum_f32, template_indices, gallery_unit)
    unit_norms_f32 = np.linalg.norm(unit_sum_f32, axis=1, keepdims=True)
    if (unit_norms_f32 == 0).any():
        raise ValueError("Zero unit-sum gallery template")
    t_unit_renorm = unit_sum_f32 / unit_norms_f32

    # 2) QMUL MATLAB on unit embeddings: float64 arithmetic mean without re-normalization.
    unit_sum_f64 = np.zeros((num_templates, gallery_unit.shape[1]), dtype=np.float64)
    np.add.at(unit_sum_f64, template_indices, gallery_unit.astype(np.float64))
    t_matlab_unit = unit_sum_f64 / counts[:, None]

    # 3) QMUL MATLAB on raw unnormalized embeddings: float64 arithmetic mean without re-normalization.
    raw_sum_f64 = np.zeros((num_templates, gallery_raw.shape[1]), dtype=np.float64)
    np.add.at(raw_sum_f64, template_indices, gallery_raw.astype(np.float64))
    t_matlab_raw = raw_sum_f64 / counts[:, None]

    # 4) Quality/norm-weighted cosine: float32 sum of raw embeddings, then L2 normalize in float32.
    raw_sum_f32 = np.zeros((num_templates, gallery_raw.shape[1]), dtype=np.float32)
    np.add.at(raw_sum_f32, template_indices, gallery_raw)
    raw_norms_f32 = np.linalg.norm(raw_sum_f32, axis=1, keepdims=True)
    if (raw_norms_f32 == 0).any():
        raise ValueError("Zero raw-sum gallery template")
    t_raw_norm = raw_sum_f32 / raw_norms_f32

    def _norm_stats(matrix):
        norms = np.linalg.norm(matrix, axis=1)
        return dict(
            min=float(norms.min()),
            p10=float(np.quantile(norms, 0.10)),
            median=float(np.median(norms)),
            p90=float(np.quantile(norms, 0.90)),
            max=float(norms.max()),
        )

    return dict(
        unit_mean_renorm_cosine=t_unit_renorm,
        matlab_unit_unnorm_euclid=t_matlab_unit,
        matlab_raw_unnorm_euclid=t_matlab_raw,
        raw_mean_norm_cosine=t_raw_norm,
        norm_stats=dict(
            unit_mean_before_renorm=_norm_stats(unit_sum_f64 / counts[:, None]),
            raw_mean_before_renorm=_norm_stats(t_matlab_raw),
        ),
    )


class _ProtocolAccumulator:
    """Accumulates per-probe summary scalars across batches for all four protocols."""

    def __init__(self, num_probes, registered_mask, templates, device):
        self.registered = np.asarray(registered_mask, dtype=bool)
        self.device = device
        self.t_unit_renorm = templates["unit_mean_renorm_cosine"]
        self.t_raw_norm = templates["raw_mean_norm_cosine"]
        self.t_matlab_unit_gpu = torch.as_tensor(
            templates["matlab_unit_unnorm_euclid"], dtype=torch.float64, device=device
        )
        self.t_matlab_unit_sq = (self.t_matlab_unit_gpu * self.t_matlab_unit_gpu).sum(dim=1)
        self.t_matlab_raw_gpu = torch.as_tensor(
            templates["matlab_raw_unnorm_euclid"], dtype=torch.float64, device=device
        )
        self.t_matlab_raw_sq = (self.t_matlab_raw_gpu * self.t_matlab_raw_gpu).sum(dim=1)

        self.cos_state = {
            name: dict(
                best=np.empty(num_probes, dtype=np.float32),
                genuine=np.full(num_probes, np.nan, dtype=np.float32),
                ranks=np.zeros(num_probes, dtype=np.int32),
            )
            for name in ("unit_mean_renorm_cosine", "raw_mean_norm_cosine")
        }
        self.euc_state = {
            name: dict(
                min_dist=np.empty(num_probes, dtype=np.float64),
                genuine_dist=np.full(num_probes, np.nan, dtype=np.float64),
                conservative_ranks=np.zeros(num_probes, dtype=np.int32),
                matlab_ranks=np.zeros(num_probes, dtype=np.int32),
            )
            for name in ("matlab_unit_unnorm_euclid", "matlab_raw_unnorm_euclid")
        }

    def update(self, start, raw_batch, unit_batch, reg_local_indices, reg_labels):
        end = start + len(unit_batch)
        reg_global = start + reg_local_indices

        # Cosine protocols (preserve exact CPU float32 matrix multiplication for baseline parity).
        for name, tmpl in (
            ("unit_mean_renorm_cosine", self.t_unit_renorm),
            ("raw_mean_norm_cosine", self.t_raw_norm),
        ):
            scores = unit_batch @ tmpl.T
            state = self.cos_state[name]
            state["best"][start:end] = scores.max(axis=1)
            if len(reg_local_indices):
                reg_scores = scores[reg_local_indices]
                gen = reg_scores[np.arange(len(reg_labels)), reg_labels]
                state["genuine"][reg_global] = gen
                state["ranks"][reg_global] = np.count_nonzero(reg_scores >= gen[:, None], axis=1)

        # Euclidean MATLAB protocols in float64 on GPU (or CPU if device is CPU in unit tests).
        for name, q_np, t_gpu, t_sq in (
            ("matlab_unit_unnorm_euclid", unit_batch, self.t_matlab_unit_gpu, self.t_matlab_unit_sq),
            ("matlab_raw_unnorm_euclid", raw_batch, self.t_matlab_raw_gpu, self.t_matlab_raw_sq),
        ):
            q_gpu = torch.as_tensor(q_np, dtype=torch.float64, device=self.device)
            q_sq = (q_gpu * q_gpu).sum(dim=1, keepdim=True)
            dist_sq = (q_sq + t_sq.unsqueeze(0) - 2.0 * (q_gpu @ t_gpu.T)).clamp_min_(0.0)
            dists = torch.sqrt(dist_sq).cpu().numpy()
            state = self.euc_state[name]
            state["min_dist"][start:end] = dists.min(axis=1)
            if len(reg_local_indices):
                reg_dists = dists[reg_local_indices]
                gen_d = reg_dists[np.arange(len(reg_labels)), reg_labels]
                state["genuine_dist"][reg_global] = gen_d
                state["conservative_ranks"][reg_global] = np.count_nonzero(
                    reg_dists <= gen_d[:, None], axis=1
                )
                # MATLAB sort(score, 'ascend') uses stable index order on exact ties:
                # templates with strictly smaller distance OR equal distance with smaller gallery index rank ahead.
                idx_grid = np.arange(reg_dists.shape[1])[None, :]
                ahead = (reg_dists < gen_d[:, None]) | (
                    (reg_dists == gen_d[:, None]) & (idx_grid <= reg_labels[:, None])
                )
                state["matlab_ranks"][reg_global] = np.count_nonzero(ahead, axis=1)

    def finalize(self):
        reg = self.registered
        results = {}
        raw_payload = {}
        for name, state in self.cos_state.items():
            reg_ranks = state["ranks"][reg]
            roc = survface_roc(state["best"], state["genuine"], state["ranks"], reg)
            results[name] = dict(
                rank1=float((reg_ranks == 1).mean()),
                top20_rate=float((reg_ranks <= 20).mean()),
                unknown_cos_ge_095=int(np.count_nonzero(state["best"][~reg] >= np.float32(0.95))),
                exact_roc=roc,
                matlab_grid=None,
                matlab_auc=None,
            )
            raw_payload[name] = state

        for name, state in self.euc_state.items():
            cons_ranks = state["conservative_ranks"][reg]
            mat_ranks = state["matlab_ranks"][reg]
            # Exact quantile ROC via negated distances (-dist: higher means closer).
            exact = survface_roc(
                -state["min_dist"], -state["genuine_dist"], state["conservative_ranks"], reg
            )
            # Convert negated distance thresholds back to positive Euclidean distance cutoffs for clarity.
            for point in exact.values():
                point["distance_cutoff"] = float(-point["threshold"])
            gt_top20 = np.where(mat_ranks <= 20, state["genuine_dist"][reg], np.inf)
            grid, auc = matlab_grid_roc(state["min_dist"][~reg], gt_top20, targets=FPIR_TARGETS)
            results[name] = dict(
                rank1=float((cons_ranks == 1).mean()),
                top20_rate=float((cons_ranks <= 20).mean()),
                matlab_rank1=float((mat_ranks == 1).mean()),
                matlab_top20_rate=float((mat_ranks <= 20).mean()),
                exact_roc=exact,
                matlab_grid=grid,
                matlab_auc=auc,
            )
            raw_payload[name] = state
        return results, raw_payload


def score_embeddings_all_protocols(
    gallery_raw, gallery_ids, probe_raw, probe_ids, registered_mask, *, device="cpu", batch_size=256
):
    """Pure in-memory evaluation entry point (used directly by unit tests)."""
    gallery_raw = np.asarray(gallery_raw, dtype=np.float32)
    probe_raw = np.asarray(probe_raw, dtype=np.float32)
    gallery_norms = np.linalg.norm(gallery_raw, axis=1, keepdims=True)
    probe_norms = np.linalg.norm(probe_raw, axis=1, keepdims=True)
    if (gallery_norms == 0).any() or (probe_norms == 0).any():
        raise ValueError("Zero embedding norm encountered")
    gallery_unit = gallery_raw / gallery_norms
    probe_unit = probe_raw / probe_norms

    keys = sorted(set(gallery_ids))
    lookup = {k: i for i, k in enumerate(keys)}
    template_indices = np.asarray([lookup[k] for k in gallery_ids], dtype=np.intp)
    templates = build_gallery_templates(gallery_raw, gallery_unit, template_indices, len(keys))

    registered_mask = np.asarray(registered_mask, dtype=bool)
    acc = _ProtocolAccumulator(len(probe_raw), registered_mask, templates, torch.device(device))
    for start in range(0, len(probe_raw), batch_size):
        end = min(len(probe_raw), start + batch_size)
        local_reg = np.flatnonzero(registered_mask[start:end])
        labels = np.asarray([lookup[probe_ids[start + int(i)]] for i in local_reg], dtype=np.intp)
        acc.update(start, probe_raw[start:end], probe_unit[start:end], local_reg, labels)
    metrics, raw_payload = acc.finalize()
    return metrics, templates["norm_stats"], raw_payload


def _load_verified_backbones(data_root, clean_run_dir, target_models=MODELS):
    root, run = Path(data_root).resolve(), Path(clean_run_dir).resolve()
    recorded = read_json(run / "parent" / "plan.json")["implementation"]
    current = files_for_protocol()
    if len(current) != 28 or current != recorded:
        raise ValueError("Protected 28 implementation file hashes differ from clean_parent")

    parent_ckpt, parent_receipt = final_artifact(run / "parent")
    if parent_ckpt != run / PARENT_FILE or parent_receipt["sha256"] != PARENT_SHA256:
        raise ValueError("Unexpected clean Parent artifact")
    parent_payload, _ = verify_parent_checkpoint(
        str(parent_ckpt),
        expected_hash=PARENT_SHA256,
        require_completed=True,
        expected_seed=SEED,
        target_epoch=24,
    )
    parent_val = read_json(run / "parent_validation" / "summary.json")

    loaded = {}
    lineage = {}
    for name in target_models:
        if name == "clean_parent":
            bb = build_backbone(dict(type="MobileFaceNet", feat_dim=1024, dropout_rate=0.0))
            bb.load_state_dict(parent_payload["backbone_state_dict"], strict=True)
            expected_roc = parent_val["clean_roc"]
            lineage[name] = dict(
                checkpoint=str(parent_ckpt),
                checkpoint_sha256=PARENT_SHA256,
                origin_summary=str(run / "parent_validation" / "summary.json"),
                origin_summary_sha256=compute_sha256(run / "parent_validation" / "summary.json"),
                expected_tp_fpir10=expected_roc["0.10"]["tp"],
                expected_roc=expected_roc,
            )
        else:
            ckpt, receipt, _, _ = verified_model(
                root, run, "paper_table1", "clean_parent", "survface", name, SEED
            )
            state = load_checkpoint(str(ckpt))
            bb = build_backbone(dict(type="MobileFaceNet", feat_dim=1024, dropout_rate=0.6))
            bb.load_state_dict(state["backbone_state_dict"], strict=True)
            del state
            origin_summary_path = ckpt.parent / "origin" / "summary.json"
            origin_summary = read_json(origin_summary_path)
            expected_roc = origin_summary["metrics"]
            lineage[name] = dict(
                checkpoint=str(ckpt),
                checkpoint_sha256=receipt["sha256"],
                origin_summary=str(origin_summary_path),
                origin_summary_sha256=compute_sha256(origin_summary_path),
                expected_tp_fpir10=expected_roc["0.10"]["tp"],
                expected_roc=expected_roc,
            )
        loaded[name] = bb.cuda().eval()
    del parent_payload
    return loaded, lineage, current


@torch.inference_mode()
def _infer_raw_and_unit(backbone, pixels):
    device = next(backbone.parameters()).device
    batch = torch.from_numpy(np.asarray(pixels)).to(device, non_blocking=True)
    x = batch.permute(0, 3, 1, 2).contiguous().float().sub_(127.5).div_(128.0)
    feats = backbone(x)
    if not feats.isfinite().all() or (feats.norm(dim=1) == 0).any():
        raise ValueError("Invalid recognition embeddings")
    unit = F.normalize(feats).cpu().numpy()
    raw = feats.cpu().numpy()
    return raw, unit


def _verify_baseline_parity(model_name, observed_unit_cosine, expected_roc):
    diffs = {}
    passed = True
    for target in ("0.20", "0.10", "0.05", "0.01"):
        obs = observed_unit_cosine["exact_roc"][target]
        exp = expected_roc[target]
        tp_diff = obs["tp"] - exp["tp"]
        fp_diff = obs["fp"] - exp["fp"]
        rf_diff = obs["rank_failures"] - exp["rank_failures"]
        tf_diff = obs["threshold_failures"] - exp["threshold_failures"]
        thr_diff = abs(obs["threshold"] - exp["threshold"])
        if (tp_diff, fp_diff, rf_diff, tf_diff) != (0, 0, 0, 0) or thr_diff > 1e-6:
            passed = False
        diffs[target] = dict(
            tp_diff=tp_diff,
            fp_diff=fp_diff,
            rank_failures_diff=rf_diff,
            threshold_failures_diff=tf_diff,
            abs_threshold_diff=thr_diff,
        )
    unk_diff = observed_unit_cosine["unknown_cos_ge_095"] - expected_roc["unknown_cos_ge_095"]
    if unk_diff != 0:
        passed = False
    return dict(model=model_name, passed=passed, unknown_cos_ge_095_diff=unk_diff, by_fpir=diffs)


def _paper_reference(model_name, target_str):
    if model_name == "clean_parent":
        return TABLE_XIII["survface"].get(target_str)
    idx = {"0.20": 0, "0.10": 1, "0.05": 2, "0.01": 3}.get(target_str)
    if idx is None:
        return None
    return TABLE_I[model_name][2][idx]


def _write_text(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def _verified_summary(folder):
    summary = read_json(folder / "summary.json")
    bundle = read_json(folder / "bundle.json")
    required = {"summary.json", "protocol_comparison.csv", "HOW_TO_READ.md", "plan.json"}
    if set(bundle["sha256"]) != required or any(
        compute_sha256(folder / name) != digest for name, digest in bundle["sha256"].items()
    ):
        raise ValueError("Invalid MATLAB evaluation summary bundle")
    if (
        summary["status"] != "completed"
        or summary["plan_sha256"] != bundle["sha256"]["plan.json"]
        or bundle["sha256"]["protocol_comparison.csv"] != summary["protocol_comparison_sha256"]
    ):
        raise ValueError("Invalid MATLAB evaluation summary or plan linkage")
    return summary


def read_status(folder):
    folder = Path(folder)
    marker = folder / "COMPLETED"
    if marker.exists():
        summary = _verified_summary(folder)
        if marker.read_text().strip() != compute_sha256(folder / "summary.json"):
            raise ValueError("Completion marker hash mismatch")
        return summary
    progress = folder / "progress.json"
    if progress.exists():
        data = read_json(progress)
        return dict(status="incomplete", completed_models=list(data.get("models", {})))
    return dict(status="not_started", completed_models=[])


def _build_csv_rows(models_dict):
    rows = []
    for model_name in MODELS:
        if model_name not in models_dict:
            continue
        m_entry = models_dict[model_name]
        for proto in PROTOCOLS:
            p_entry = m_entry["protocols"][proto]
            for mode_key in ("exact_roc", "matlab_grid"):
                roc = p_entry.get(mode_key)
                if roc is None:
                    continue
                rank1 = (
                    p_entry.get("matlab_rank1", p_entry["rank1"])
                    if mode_key == "matlab_grid"
                    else p_entry["rank1"]
                )
                top20 = (
                    p_entry.get("matlab_top20_rate", p_entry["top20_rate"])
                    if mode_key == "matlab_grid"
                    else p_entry["top20_rate"]
                )
                for target_str, point in roc.items():
                    paper_pct = _paper_reference(model_name, target_str)
                    obs_pct = 100.0 * point["tpir_at_20"]
                    rows.append(
                        dict(
                            model=model_name,
                            protocol=proto,
                            threshold_mode=mode_key,
                            target_fpir=point["target_fpir"],
                            realized_fpir=point["realized_fpir"],
                            tpir_at_20=point["tpir_at_20"],
                            tpir_pct=round(obs_pct, 4),
                            paper_pct="" if paper_pct is None else paper_pct,
                            gap_to_paper_pp="" if paper_pct is None else round(obs_pct - paper_pct, 4),
                            tp=point["tp"],
                            registered=point["registered"],
                            fp=point["fp"],
                            unknown=point["unknown"],
                            rank_failures=point["rank_failures"],
                            threshold_failures=point["threshold_failures"],
                            rank1=rank1,
                            top20_rate=top20,
                            threshold=point.get("distance_cutoff", point["threshold"]),
                            matlab_auc="" if p_entry["matlab_auc"] is None else p_entry["matlab_auc"],
                        )
                    )
    return rows


def run_matlab_protocol_eval(
    data_root,
    clean_run_dir,
    output_root,
    run_id,
    *,
    resume=False,
    keep_raw_results=False,
):
    folder = output_directory(output_root, run_id)
    data_root = Path(data_root).resolve()
    clean_dir = Path(clean_run_dir).resolve()
    for protected in (data_root, clean_dir):
        if folder.is_relative_to(protected) or protected.is_relative_to(folder):
            raise ValueError("Evaluation output directory must be isolated from source data and clean_run_dir")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full SurvFace official evaluation")
    if shutil.disk_usage(folder.parent if folder.parent.exists() else folder.anchor).free < 2 * 2**30:
        raise OSError("At least 2 GiB of free disk space is required")

    matlab_dir = data_root / "QMUL-SurvFace/Face_Identification_Evaluation"
    matlab_hashes = dict(
        construct_template_m=compute_sha256(matlab_dir / "construct_template.m"),
        test_open_set_face_identification_m=compute_sha256(
            matlab_dir / "test_open_set_face_identification.m"
        ),
    )

    folder.parent.mkdir(parents=True, exist_ok=True)
    with recovery_lock(folder):
        if (folder / "COMPLETED").exists():
            summary = read_status(folder)
            saved_plan = read_json(folder / "plan.json")
            if (
                saved_plan["schema"],
                saved_plan["data_root"],
                saved_plan["clean_run_dir"],
                saved_plan["keep_raw_results"],
            ) != (PLAN_SCHEMA, str(data_root), str(clean_dir), keep_raw_results):
                raise ValueError("Completed run settings differ; specify a new RUN_ID")
            return summary
        if folder.exists() and not resume:
            raise FileExistsError(f"Set RESUME=True to continue partial evaluation: {folder}")

        t0 = time.perf_counter()
        backbones, lineage, impl_hashes = _load_verified_backbones(data_root, clean_dir, MODELS)
        base, rows = evaluation_rows(data_root, "survface")
        gallery = [r for r in rows if r["role"] == "test_gallery"]
        probes = [r for r in rows if r["role"] != "test_gallery"]
        keys = sorted({r["identity_id"] for r in gallery})
        lookup = {k: i for i, k in enumerate(keys)}
        registered = np.array([r["role"] == "test_registered_probe" for r in probes], dtype=bool)
        if (len(gallery), len(keys), int(registered.sum()), int((~registered).sum())) != OFFICIAL_COUNTS:
            raise ValueError("Unexpected official SurvFace test population counts")
        if any((r["identity_id"] in lookup) != bool(m) for r, m in zip(probes, registered)):
            raise ValueError("Invalid SurvFace probe identity role mapping")

        folder.mkdir(exist_ok=True)
        plan = dict(
            schema=PLAN_SCHEMA,
            seed=SEED,
            data_root=str(data_root),
            clean_run_dir=str(clean_dir),
            roles_sha256=DATA["survface"][2],
            matlab_reference_scripts=matlab_hashes,
            models=list(MODELS),
            protocols=list(PROTOCOLS),
            fpir_targets=list(FPIR_TARGETS),
            official_counts=dict(
                gallery_images=len(gallery),
                gallery_identities=len(keys),
                registered_probes=int(registered.sum()),
                unknown_probes=int((~registered).sum()),
            ),
            lineage=lineage,
            keep_raw_results=keep_raw_results,
            implementation=impl_hashes,
            module_sha256=compute_sha256(__file__),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0),
            numpy=np.__version__,
            opencv=cv2.__version__,
        )
        plan_file = folder / "plan.json"
        if plan_file.exists() and read_json(plan_file) != plan:
            raise ValueError("Plan changed since partial run; choose a new RUN_ID")
        atomic_json(plan_file, plan)
        plan_hash = compute_sha256(plan_file)

        progress_file = folder / "progress.json"
        completed_models = {}
        if resume and progress_file.exists():
            saved_prog = read_json(progress_file)
            if saved_prog.get("plan_sha256") != plan_hash:
                raise ValueError("Progress plan hash mismatch")
            completed_models = saved_prog.get("models", {})

        pending = [m for m in MODELS if m not in completed_models]
        logger.info("Models pending evaluation: %s", pending)
        if pending:
            cv2.setNumThreads(1)
            device = torch.device("cuda")
            gallery_template_indices = np.asarray(
                [lookup[r["identity_id"]] for r in gallery], dtype=np.intp
            )
            counts_f64 = np.bincount(gallery_template_indices, minlength=len(keys)).astype(np.float64)

            def decode(row):
                image, _ = read_bgr(base / row["image_path"])
                return cv2.resize(image, (112, 112), interpolation=cv2.INTER_CUBIC)

            # Single-pass gallery streaming across all pending backbones.
            g_sums = {
                m: dict(
                    unit_f32=np.zeros((len(keys), 1024), dtype=np.float32),
                    unit_f64=np.zeros((len(keys), 1024), dtype=np.float64),
                    raw_f64=np.zeros((len(keys), 1024), dtype=np.float64),
                    raw_f32=np.zeros((len(keys), 1024), dtype=np.float32),
                )
                for m in pending
            }

            with ThreadPoolExecutor(8) as pool:
                for start in range(0, len(gallery), 128):
                    part = gallery[start : start + 128]
                    pixels = np.stack(list(pool.map(decode, part)))
                    idx = gallery_template_indices[start : start + len(part)]
                    for m in pending:
                        raw_b, unit_b = _infer_raw_and_unit(backbones[m], pixels)
                        np.add.at(g_sums[m]["unit_f32"], idx, unit_b)
                        np.add.at(g_sums[m]["unit_f64"], idx, unit_b.astype(np.float64))
                        np.add.at(g_sums[m]["raw_f64"], idx, raw_b.astype(np.float64))
                        np.add.at(g_sums[m]["raw_f32"], idx, raw_b)
                    if (start // 128 + 1) % 150 == 0:
                        print(f"Gallery pass {min(len(gallery), start + 128)}/{len(gallery)}", flush=True)

                accumulators = {}
                norm_stats_by_model = {}
                for m in pending:
                    s = g_sums[m]
                    u_norm = np.linalg.norm(s["unit_f32"], axis=1, keepdims=True)
                    r_norm = np.linalg.norm(s["raw_f32"], axis=1, keepdims=True)
                    if (u_norm == 0).any() or (r_norm == 0).any():
                        raise ValueError(f"Zero gallery template norm for {m}")
                    t_matlab_unit = s["unit_f64"] / counts_f64[:, None]
                    t_matlab_raw = s["raw_f64"] / counts_f64[:, None]

                    def _stats(mat):
                        n = np.linalg.norm(mat, axis=1)
                        return dict(
                            min=float(n.min()),
                            p10=float(np.quantile(n, 0.10)),
                            median=float(np.median(n)),
                            p90=float(np.quantile(n, 0.90)),
                            max=float(n.max()),
                        )

                    tmpls = dict(
                        unit_mean_renorm_cosine=s["unit_f32"] / u_norm,
                        matlab_unit_unnorm_euclid=t_matlab_unit,
                        matlab_raw_unnorm_euclid=t_matlab_raw,
                        raw_mean_norm_cosine=s["raw_f32"] / r_norm,
                    )
                    norm_stats_by_model[m] = dict(
                        unit_mean_before_renorm=_stats(t_matlab_unit),
                        raw_mean_before_renorm=_stats(t_matlab_raw),
                    )
                    accumulators[m] = _ProtocolAccumulator(len(probes), registered, tmpls, device)
                del g_sums

                # Single-pass probe streaming across all pending backbones.
                for start in range(0, len(probes), 128):
                    part = probes[start : start + 128]
                    pixels = np.stack(list(pool.map(decode, part)))
                    local_reg = np.flatnonzero(registered[start : start + len(part)])
                    reg_labels = np.asarray(
                        [lookup[part[int(i)]["identity_id"]] for i in local_reg], dtype=np.intp
                    )
                    for m in pending:
                        raw_b, unit_b = _infer_raw_and_unit(backbones[m], pixels)
                        accumulators[m].update(start, raw_b, unit_b, local_reg, reg_labels)
                    if (start // 128 + 1) % 300 == 0:
                        print(f"Probe pass {min(len(probes), start + 128)}/{len(probes)}", flush=True)

            for m in pending:
                proto_results, raw_payload = accumulators[m].finalize()
                parity = _verify_baseline_parity(
                    m, proto_results["unit_mean_renorm_cosine"], lineage[m]["expected_roc"]
                )
                if not parity["passed"]:
                    atomic_json(folder / f"parity_failure_{m}.json", parity)
                    raise ValueError(f"Baseline Origin parity check failed for {m}: {parity}")
                if keep_raw_results:
                    raw_dir = folder / "raw"
                    raw_dir.mkdir(exist_ok=True)
                    arrays = {}
                    for p_name, p_arrays in raw_payload.items():
                        for k, v in p_arrays.items():
                            arrays[f"{p_name}__{k}"] = v
                    np.savez_compressed(raw_dir / f"{m}_scores.npz", **arrays)
                completed_models[m] = dict(
                    baseline_parity=parity,
                    template_norms=norm_stats_by_model[m],
                    protocols=proto_results,
                )
                atomic_json(
                    progress_file, dict(plan_sha256=plan_hash, models=completed_models)
                )
                p10_base = proto_results["unit_mean_renorm_cosine"]["exact_roc"]["0.10"]["tpir_at_20"]
                p10_mat_u = proto_results["matlab_unit_unnorm_euclid"]["matlab_grid"]["0.10"]["tpir_at_20"]
                p10_mat_u_ex = proto_results["matlab_unit_unnorm_euclid"]["exact_roc"]["0.10"]["tpir_at_20"]
                p10_raw_c = proto_results["raw_mean_norm_cosine"]["exact_roc"]["0.10"]["tpir_at_20"]
                print(
                    f"[{m}] FPIR 10% TPIR@20 | local_cos={100*p10_base:.2f}% | "
                    f"matlab_unit(grid/exact)={100*p10_mat_u:.2f}%/{100*p10_mat_u_ex:.2f}% | "
                    f"raw_mean_cos={100*p10_raw_c:.2f}%",
                    flush=True,
                )

        csv_rows = _build_csv_rows(completed_models)
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
        _write_text(folder / "protocol_comparison.csv", buf.getvalue())
        _write_text(folder / "HOW_TO_READ.md", GUIDE)

        elapsed = time.perf_counter() - t0
        summary = dict(
            status="completed",
            plan_sha256=plan_hash,
            elapsed_seconds=round(elapsed, 2),
            baseline_parity_passed=all(
                completed_models[m]["baseline_parity"]["passed"] for m in MODELS
            ),
            keep_raw_results=keep_raw_results,
            protocol_comparison_sha256=compute_sha256(folder / "protocol_comparison.csv"),
            models=completed_models,
        )
        atomic_json(folder / "summary.json", summary)
        names = ["summary.json", "protocol_comparison.csv", "HOW_TO_READ.md", "plan.json"]
        sizes = {name: (folder / name).stat().st_size for name in names}
        atomic_json(
            folder / "bundle.json",
            dict(
                recommended_order=names,
                bytes_by_file=sizes,
                total_bytes=sum(sizes.values()),
                estimated_tokens=sum(len((folder / n).read_text(encoding="utf-8")) for n in names),
                estimate_basis="one token per character for upload planning",
                sha256={n: compute_sha256(folder / n) for n in names},
            ),
        )
        verified = _verified_summary(folder)
        _write_text(folder / "COMPLETED", compute_sha256(folder / "summary.json") + "\n")
        return verified


def verify_environment(data_root, clean_run_dir):
    """Read-only verification that all prior files and official MATLAB scripts remain intact."""
    root, run = Path(data_root).resolve(), Path(clean_run_dir).resolve()
    current = files_for_protocol()
    recorded = read_json(run / "parent" / "plan.json")["implementation"]
    if len(current) != 28 or current != recorded:
        raise ValueError("Protected 28 implementation files changed")
    modules_dir = Path(__file__).resolve().parent
    p1_sha = compute_sha256(modules_dir / "survface_magface_lr_pilot.py")
    p2_sha = compute_sha256(modules_dir / "survface_early_regime_pilot.py")
    if p1_sha != PRIOR_PILOT1_SHA256 or p2_sha != PRIOR_PILOT2_SHA256:
        raise ValueError("Prior pilot modules were modified")
    matlab_dir = root / "QMUL-SurvFace/Face_Identification_Evaluation"
    for name in ("construct_template.m", "test_open_set_face_identification.m"):
        if not (matlab_dir / name).is_file():
            raise FileNotFoundError(matlab_dir / name)
    return dict(
        protected_files=len(current),
        pilot1_sha256=p1_sha,
        pilot2_sha256=p2_sha,
        matlab_scripts_present=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify or run official QMUL MATLAB protocol evaluation on SurvFace"
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--clean-run-dir", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-raw-results", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.execute:
        if not args.output_root or not args.run_id:
            raise ValueError("--output-root and --run-id are required with --execute")
        out = run_matlab_protocol_eval(
            args.data_root,
            args.clean_run_dir,
            args.output_root,
            args.run_id,
            resume=args.resume,
            keep_raw_results=args.keep_raw_results,
        )
        print(json.dumps(dict(status=out["status"], baseline_parity_passed=out["baseline_parity_passed"]), indent=2))
    else:
        print(json.dumps(verify_environment(args.data_root, args.clean_run_dir), indent=2))
