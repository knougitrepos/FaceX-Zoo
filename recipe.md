# FaceX-Zoo 최고 성능 학습 레시피 및 재현 가이드 (`recipe.md`)

- **작성일**: 2026-12-07 KST
- **대상 저장소**: `FaceX-Zoo` (검증 기준 HEAD `2414294e7812e8892b0f222432c28808eab71683` 및 로컬 `fine-tune/notebooks/clean/`, `fine-tune/modules/` 작업 트리)
- **목적**: 현재까지 수행한 모든 사전학습(Parent) 및 저해상도 후속 학습(Fine-tune) 실험 중 **각 데이터셋·지표별 최고 성능을 기록한 학습 방식**을 정리하고, 추후 동일 환경에서 정확히 재현할 수 있도록 전처리·아키텍처·하이퍼파라미터·실행 절차·체크포인트 SHA-256을 고정한다.

> [!IMPORTANT]
> 본 문서의 모든 수치는 **비압축 원본 1,024차원(Origin 1024D) 임베딩** 기준이며, 로컬 단일 학습 시드(`seed = 8972`)에서 실측한 결과이다. UCFace 원 논문(Ahn et al., *IEEE TIFS* 2024) Table I의 5회 평균과 직접 동등한 재현 인증을 뜻하지 않으며, **SurvFace 5,319명 전체 학습 모델(`paper_table1`, `diagnostic_control`)은 보정용 인물이 학습에 포함되므로 `ronbun`의 독립 임계값 보정·압축 실험에 사용할 수 없다.**

---

## 1. 현재까지 데이터셋·지표별 최고 성능 요약

| 대상 (평가 지표) | 최고 성능 레시피 | 최고 헤드 | 로컬 최고 실측치 (정답/전체) | 이전 기준 대비 변화 | 참고: UCFace Table I/XIII (5회 평균) |
|---|---|---|---:|---|---:|
| **VGGFace2 Parent (Zero-shot)** | **레시피 1** (`clean_mfn1024_s8972_v3` Parent, 24ep) | ArcFace (`m=0.5, s=64`) | LFW **99.28%** (5,957/6,000)<br>SCFace 평균 **76.25%** (915/1,200)<br>TinyFace(w/o dist) **58.42%** (2,178/3,728)<br>SurvFace FPIR 10% **1.19%** (717/60,423) | `Parent_WD0`(40ep) 대비:<br>LFW +0.08%p, SCFace +9.08%p,<br>TinyFace +4.91%p, SurvFace +0.45%p | SCFace 77.08%<br>TinyFace(w/o) 55.58%<br>SurvFace 10% 1.12% |
| **SCFace** (1:N Rank-1, 전체 1,200장) | **레시피 1** (`clean_mfn1024_s8972_v3`, 두 눈 정렬) | **MagFace** (4헤드 95.00~95.17%) | **95.17%** (1,142/1,200)<br>d1 86.25% / d2 99.50% / d3 99.75% | 초기 `resize-only` 37.58% →<br>구 Parent 정렬 85.00% → **95.17%** | MagFace 93.80%<br>(4헤드 92.50~93.80%) |
| **TinyFace** (1:N Rank-1, distractor 포함) | **레시피 1** (`clean_mfn1024_s8972_v3`, PFLD 5점 정렬) | **ArcFace** (4헤드 58.96~59.12%) | **59.12%** (2,204/3,728) | 초기 `resize-only` 50.64% →<br>구 Parent 정렬 56.20% → **59.12%** | ArcFace 67.36%<br>(4헤드 67.05~67.52%) |
| **TinyFace** (1:N Rank-1, distractor 제외) | **레시피 1** (`clean_mfn1024_s8972_v3`, PFLD 5점 정렬) | **MagFace** (4헤드 64.08~64.22%) | **64.22%** (2,394/3,728) | 초기 `resize-only` 57.22% →<br>구 Parent 정렬 62.10% → **64.22%** | MagFace 73.33%<br>(4헤드 73.16~73.39%) |
| **SurvFace · FPIR 20%** (시험 ROC TPIR@20, 5,319명) | **레시피 1** (`clean_mfn1024_s8972_v3`, `paper_table1`) | **AdaFace** | **14.32%** (8,652/60,423)<br>(CosFace 14.12%, MagFace 13.76%, ArcFace 12.73%) | 구 full-FR MagFace 13.35% → **14.32%** | AdaFace 29.10%<br>(MagFace 29.85%) |
| **SurvFace · FPIR 10% / 5% / 1%** (시험 ROC TPIR@20, 5,319명) | **레시피 2** (`finetune_wd_zero_control`, `Parent_WD0` 출발) | **MagFace** | FPIR 10%: **7.51%** (4,536/60,423)<br>FPIR 5%: **4.47%**<br>FPIR 1%: **1.44%** | `clean_v3` 최고(AdaFace 5.29 / 0.93 / 0.03%) 및 `ref_wd0001`(0.30 / 0.10 / 0.00%) 대비 대폭 상승 | MagFace:<br>10% 24.80% / 5% 19.01% / 1% 13.87% |
| **SurvFace · 독립 보정용 4,255명 분할** (보정 1,064명 FR 미노출) | **레시피 3** (기존 `shared_v1` 4,255명, `facex-36b2f1` / `facex-ca0238`) | **ArcFace** (10/5/1%)<br>**CosFace** (20%) | 시험 ROC: 20% **12.62%** (CosFace)<br>10% **5.05%** / 5% **2.32%** / 1% **0.44%** (ArcFace)<br>*(배포 `global_safe`: 10% 4.84% @ FPIR 9.61%)* | 독립 보정(`calibration_unseen_in_fr=True`) 완료 기준선 | 해당 없음 (독립 보정용 4,255명 분할) |

### 핵심 관찰: 왜 단일 레시피가 모든 지표를 석권하지 않는가?
1. **SCFace·TinyFace·Parent Zero-shot·SurvFace FPIR 20%**에서는 안정화된 SGD Parent(`clean_v3`, 24ep) + 랜드마크 정렬(SCFace 두 눈, TinyFace PFLD 5점) + 2단계 차등 학습률 Fine-tune(**레시피 1**)이 압도적 최고 성능을 기록한다.
2. **SurvFace 저오탐 구간(FPIR 10%·5%·1%)**에서는 `Parent_WD0` 출발 + `Adam LR 0.001, WD 0.0` 단일 단계 MagFace Fine-tune(**레시피 2**)이 7.51% / 4.47% / 1.44%로 가장 높았다. 단, 이 모델은 출력 `bn.bias`의 L2 노름이 `80.73`까지 커져 미등록자 97.9%가 코사인 0.95 이상에 밀집하는 특성을 보이며, `clean_v3`처럼 `bn.bias=0` 고정·낮은 LR(`1e-4 / 2e-4`)을 쓰면 스펙트럼 붕괴와 고득점 꼬리는 줄어들지만 FPIR 10% 이하 TPIR@20은 5.29% 이하로 낮아지는 트레이드오프가 관찰되었다.

---

## 2. 공통 재현 환경 및 아키텍처 기준

| 항목 | 검증된 고정 사양 |
|---|---|
| **하드웨어** | Intel Core i5-10600K, NVIDIA GeForce GTX 1080 Ti (11GB VRAM), RAM 64GB |
| **OS / 인터프리터** | Windows, `py -3.11` (Python 3.11) |
| **핵심 라이브러리** | PyTorch `2.7.1+cu118`, CUDA `11.8` (Pascal sm_61), OpenCV `5.0.0`, NumPy `1.26.4` |
| **랜덤 시드** | `SEED = 8972` (`fine-tune/modules/trainer.py:set_seed` 및 epoch별 `seed + epoch` 셔플) |
| **백본 구조** | `MobileFaceNet` (`backbone/MobileFaceNets.py`), `feat_dim = 1024`, `out_h = 7`, `out_w = 7`<br>출력부 순서: `Flatten → Dropout(p) → Linear(512→1024) → BatchNorm1d(1024)` |
| **입력 텐서 정규화** | 크기 `112×112`, 채널 순서 **BGR**, float32 변환 후 `(pixel - 127.5) / 128.0` |
| **경로 환경변수** | `FACE_DATASET_ROOT=F:/face_datasets`, `FACE_MODEL_ROOT=F:/models` |

---

## 3. 레시피 1 (주력 최고 레시피): `clean_mfn1024_s8972_v3`

> **적용 대상**: VGGFace2 Parent 최고 성능, **SCFace(95.17%)**, **TinyFace(59.12% / 64.22%)**, **SurvFace FPIR 20%(14.32%)** 재현용 주력 레시피.
> **구현 코드**: `fine-tune/modules/clean_training.py`, `fine-tune/modules/clean_protocols.py`, `fine-tune/modules/clean_campaign.py`, `fine-tune/modules/clean_benchmarks.py`

### 3.1 1단계: VGGFace2 Parent 사전학습 (24 epoch)

이전 `clean_v2`에서 epoch 5에 발산(`loss 26.76`, 마지막 2장 꼬리 배치의 gradient norm `326.82`)하던 문제를 **배치 크기 128 + `drop_last=True` + 2 epoch 선형 warmup + gradient norm clip 5.0 + BN2d/PReLU weight decay** 조합으로 완전히 안정화한 레시피이다.

| 설정 항목 | 고정값 | 비고 |
|---|---|---|
| **학습 데이터** | VGGFace2 공식 train **8,631명 / 3,141,890장** | 제공 5점 랜드마크(`bb_landmark/loose_landmark_train.csv`)로 정렬된 `112×112` PNG (`VGGFace2/processed/shared_v1_boundary_mobilefacenet`) |
| **데이터 무결성 해시** | `train_list.txt`: `b99ac7567d262346e601aa57b91aeeaa3ef0cf02c61ec95434327781d45a34d4`<br>`manifest.jsonl`: `4d5fbaf67b0752f590e88af381f7ba9d538e422d22630d404c4a378d9da98ead` | `clean_training.py:recipe("parent")`에서 실행 전 자동 검증 |
| **백본 / Dropout** | MobileFaceNet 1024D, `dropout = 0.0`, 출력 `bn.bias = 0` 고정(`requires_grad=False`) | |
| **분류 헤드** | ArcFace (`m = 0.5`, `s = 64.0`, 단조 fallback `margin_am = 0.5 * sin(0.5)`) | `target_only_fp32_zero_radicand_eps_v1` 수치 안정화 |
| **배치 / 로더** | `batch_size = 128`, **`drop_last = True`** (매 epoch `seed + epoch` 재셔플, 24,546 배치 = 3,141,888장), `num_workers = 6`, `prefetch_factor = 4` | 마지막 2장 꼬리 배치로 인한 BN·SGD 발산 원천 차단 |
| **옵티마이저 / 스케줄** | **SGD** (`momentum = 0.9`), 총 **24 epoch**<br>- Epoch 1~2 전체 스텝 선형 warmup: `LR 0.0025 → 0.025`<br>- Epoch 3~10: `0.025` / 11~18: `0.0025` / 19~22: `0.00025` / 23~24: `0.000025` (`milestones = [10, 18, 22]`, `gamma = 0.1`) | |
| **Weight Decay 분리** | `Conv2d`, `Linear`, `BatchNorm2d`, `PReLU` weight: **`1e-4`**<br>출력 `BatchNorm1d`, 분류 `head`, 모든 `bias`: **`0.0`** | 중간 층 scale·PReLU 폭주 억제 |
| **Gradient Clipping** | 매 배치 전체 L2 gradient norm clip **`5.0`** | |
| **데이터 증강** | 좌우반전(`flip_probability = 0.5`), affine 미사용(`affine_probability = 0.0`) | |
| **자동 Health Gate** | 배치 loss/grad 비유한 시 즉시 중단; epoch 2부터 `loss > min_loss + 3.0` 또는 `max(|PReLU|) > 10.0` 또는 `max(BN running_var) > 100,000` 시 중단 | v3 24 epoch 전체에서 위반 0건, 최종 `loss = 7.3553` |

### 3.2 2단계: 저해상도 데이터셋별 전처리 및 2단계 차등 LR Fine-tune (40 epoch)

#### 데이터셋별 입력 전처리 (성능 핵심 요소)
| 데이터셋 | 학습 규모 | 전처리(정렬) 방식 | 고정 정렬 파일/정책 |
|---|---|---|---|
| **SCFace** | 50명 / 800장 | **공식 두 눈 좌표 기반 직접 유사변환(`two_eye_alignment`)** — `all.txt` 두 눈 좌표를 ArcFace 112×112 표준 눈 좌표 `[(38.2946, 51.6963), (73.5318, 51.5014)]`에 정렬 (bicubic, zero border) | `scface_two_eye_arc112_v1`<br>`affine.csv` SHA-256: `14850c37a4b9159cad464d9e9bbfe3658cbc14c4ddfb715328472a8e71e89716` |
| **TinyFace** | 2,570명 / 7,804장 | **FaceX-Zoo PFLD 5점 랜드마크 정렬(`pfld_five_point_alignment`)** — 두 눈·코·양 입꼬리를 ArcFace 112×112 표준 5점에 정렬 (bicubic, zero border) | `tinyface_pfld_five_point_arc112_v1`<br>`affine.csv` SHA-256: `3c30b76b3193a325c2f55404215e70b8bdfedcfa8670217a053ecafedf80c5c8` |
| **SurvFace (`paper_table1`)** | 5,319명 / 220,888장 | **전체 crop bicubic 리사이즈(`resize_only`, 112×112)** — 극저해상도 CCTV로 5점 검출 불안정 및 논문 예시 그림과 일치 | `lowres_resize112_v2`<br>`train_list.txt` SHA-256: `5bb88f70d3981c2d4c8e4d6ba90c75ddc8d5fc775e0c0b189b397f12a863ece5` |
| **SurvFace (`calibration_study`)** | 4,255명 / 176,205장 | 위와 동일 (`resize_only`, 112×112). 보정용 미등록 인물 1,064명(fit 744 + safety 320) FR 학습 제외 | `train_list.txt` SHA-256: `7944ae7116fcab841b1ad246c71239715c15175f3a60f066810b7bc179f4d99d` |

#### 공통 Fine-tune 학습 설정 (`clean_training.py:recipe("finetune")`)
| 설정 항목 | 고정값 | 비고 |
|---|---|---|
| **초기 가중치** | 1단계 완료 Parent의 `backbone` 가중치 로드 (`strict=True`), 분류 `head`는 데이터셋 클래스 수에 맞춰 무작위 초기화 | 출력 `backbone.bn.bias`는 전 구간 **0 고정(`requires_grad=False`)** |
| **옵티마이저 / 배치** | **Adam**, `weight_decay = 0.0`, `batch_size = 64`, `drop_last = False`, 총 **40 epoch**, `dropout = 0.6` | Gradient clipping 미적용 |
| **1단계 Warmup (Epoch 1~3)** | `Conv2d`·`Linear`·`PReLU` **동결(`requires_grad=False`)**<br>- 분류 `head`: LR **`2e-4`**<br>- `BatchNorm2d` 및 출력 `bn.weight`: LR **`1e-4`** (`BN2d`는 `train` 모드로 통계 갱신) | 새 무작위 헤드로 인한 초반 백본 표현 파괴 방지 |
| **2단계 본학습 (Epoch 4~40)** | 백본(`Conv2d`·`Linear`·`PReLU`) **동결 해제**, LR **`1e-4`**<br>- `BatchNorm2d`는 **`eval()` 모드 및 파라미터 동결** (통계·가중치 고정)<br>- 출력 `BatchNorm1d.weight`: LR **`1e-4`** 유지<br>- 분류 `head`: LR **`2e-4`** 유지 | 저해상도 소규모 배치에서 BN2d 통계 흔들림 방지 |
| **LR 감쇠 스케줄** | `milestones = [10, 20, 30]`, `gamma = 0.1` (각 종료 후 모든 파라미터 그룹 LR ×0.1) | |
| **데이터 증강** | `flip_probability = 0.5`, `affine_probability = 0.5`, `rotation_degrees = ±10.0`, `scale_range = [0.95, 1.05]`, `border_mode = "reflect"`, `center = "image_center"` | `fine-tune/modules/baseline_policy.py` |
| **자동 Health Gate** | 매 epoch: 유한 loss, `head_direction_norm ≤ 0.85`, `output_bn_weight_l2 ≥ 1.0`; epoch 5부터 `loss ≤ min_loss + 5.0` | |

#### 4개 분류 헤드 하이퍼파라미터 (`clean_protocols.py:HEAD_OPTIONS`)
| 헤드 | 설정 파라미터 | 로컬 수치 안정화 조항 |
|---|---|---|
| **CosFace** | `margin = 0.3`, `scale = 64.0` (`head/AM_Softmax.py`) | 표준 additive cosine margin |
| **AdaFace** | `m = 0.4`, `h = 0.333`, `scale = 64.0`, `t_alpha = 0.01` (`head/AdaFace.py`) | `safe_norms` detach 유지 |
| **MagFace** | `l_a = 10.0`, `u_a = 110.0`, `l_margin = 0.45`, `u_margin = 0.8`, `lamda = 20.0`, `scale = 64.0` (`PilotMagFace`) | 적응 마진 계산용 norm만 **detach** (`detach_margin_norm=True`), norm 정규화 항은 미분 유지, 단조 fallback `m*sin(m)` 적용 |
| **ArcFace** | `margin_arc = 0.6`, `scale = 64.0`, `margin_am = 0.6 * sin(0.6)` | 큰 각도 구간에서 단조 fallback `m*sin(m)` 적용 |

### 3.3 레시피 1 실행 및 재현 절차 (노트북 순차 실행)

모든 노트북은 `fine-tune/notebooks/clean/`에 위치하며, 커널 재시작 후 순서대로 실행한다.

1. **`fine-tune/notebooks/clean/01_parent.ipynb`**
   - 설정 셀: `RUN_ID = "clean_mfn1024_s8972_v3"` (신규 재현 시 새 `RUN_ID` 지정), `SEED = 8972`, `EXECUTE = True`, `KEEP_RAW_RESULTS = False`
   - 출력: `F:/models/facex/clean_ucface/<RUN_ID>/parent/` (최종 체크포인트 및 LFW·SCFace·TinyFace·SurvFace zero-shot 평가 완료)
2. **`fine-tune/notebooks/clean/02_cosface_probe.ipynb`**
   - 설정 셀: `PARENT_SOURCE = "clean_parent"`, `PROBE_DATASETS = ["tinyface", "survface"]`, `EXECUTE = True`
   - 목적: 전체 12개 확장 전 CosFace 탐침 검증 완료 (`03` 확장 승인 게이트 요건 충족)
3. **`fine-tune/notebooks/clean/03_full_baselines.ipynb`**
   - 설정 셀:
     - UCFace Table I 규모 재현: `PROTOCOL_SCOPE = "paper_table1"`
     - `ronbun` 독립 보정 연구용 생성: `PROTOCOL_SCOPE = "calibration_study"` (SurvFace 4,255명)
     - `DATASETS = ["tinyface", "scface", "survface"]`, `HEADS = ["cosface", "adaface", "magface", "arcface"]`, `APPROVE_EXPANSION = True`, `EXECUTE = True`
   - 참고: 동일 `RUN_ID`·`clean_parent` 내에서는 TinyFace·SCFace 완료 모델이 두 scope 간 자동 검증 재사용됨.
4. **`fine-tune/notebooks/clean/04_origin_and_export.ipynb`**
   - 설정 셀: `EXPORT_BACKBONE = True`, `EXECUTE = True`
   - 출력: 12개 비압축 Origin 종합표(`summary.json`) 및 `ronbun` 인계용 `inventory.json` (각 backbone-only `.pt` 및 `_meta.json` 포함)

### 3.4 레시피 1 완료 산출물 및 검증 SHA-256 (기존 검증본 재사용 시)

| 아티팩트 | 경로 (`F:/models/facex/clean_ucface/clean_mfn1024_s8972_v3/...`) | SHA-256 |
|---|---|---|
| **Parent Epoch 24** | `parent/epoch_24_b12c419fc0a7.pt` | `d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c` |
| **SCFace 최고 (MagFace 95.17%)** | `models/paper_table1/clean_parent/scface/magface/export/scface_magface_s8972.pt` | `1b659f9ec8703e95d1bc9cea7d7f91ea8f60f67efdbce08b426294140964db0f` |
| **TinyFace w/ dist 최고 (ArcFace 59.12%)** | `models/paper_table1/clean_parent/tinyface/arcface/export/tinyface_arcface_s8972.pt` | `33fbd4bec2c9a5e28daab2849d6b403f0615f6ee2d35fa038beb009eb88b3e82` |
| **TinyFace w/o dist 최고 (MagFace 64.22%)** | `models/paper_table1/clean_parent/tinyface/magface/export/tinyface_magface_s8972.pt` | `feb69b2fa8d7cdf9cfda962359b9d9bd983c8548bf0af0ef3401e5d73f6336c4` |
| **SurvFace FPIR 20% 최고 (AdaFace 14.32%)** | `models/paper_table1/clean_parent/survface/adaface/export/survface_adaface_s8972.pt` | `4f9374538a0e7873ff5a151a4fd3bbd3bce7d4e2c49c2b7d8a50d7e15afb3f39` |
| **12개 행렬 종합 요약** | `origin_matrix/paper_table1/d5a0a6710e2b0df637ec/summary.json` | `8dcda3f2a9207c9d4623b89b646f59f015f7d8eb7fd94d40a1d9ee96e929f785` |

---

## 4. 레시피 2 (SurvFace 저 FPIR 10%·5%·1% 최고 레시피): `finetune_wd_zero_control`

> **적용 대상**: 현재까지 SurvFace 시험 ROC **FPIR 10% (7.51%) · 5% (4.47%) · 1% (1.44%)** 최고 기록을 재현해야 하는 경우.
> **실측 보고서**: `F:/ronbun_results/facex_workflow/reports/facex-dd8711ea5a487d601e67a397`

### 4.1 학습 설정 (Parent + Fine-tune)

| 단계 | 설정 항목 | 고정값 |
|---|---|---|
| **1단계: Parent (`Parent_WD0`)** | 데이터 / 구조 | VGGFace2 8,631명·3,141,890장(5점 정렬 112×112), MobileFaceNet 1024D, `dropout = 0.6` |
| | 헤드 / 옵티마이저 | ArcFace (`m = 0.35`, `s = 32.0`, `margin_am = 0.0`), **Adam**, `lr = 0.001`, **`weight_decay = 0.0`**, `batch_size = 64`, **40 epoch**, `milestones = [10, 20, 30]`, `lr_decay_ratio = 0.1` |
| | 증강 | `flip 0.5`, `affine 0.5` (±10°, scale 0.95~1.05, reflect) |
| | 완료 체크포인트 | `F:/models/facex/diagnostics/parent_weight_decay_zero_v1/checkpoint/pretrain_arcface_seed8972/pretrain_mobilefacenet_1024d.pt`<br>SHA-256: `640ff9bf64d22462464d65cb42acb5cc86f3549c88ec568158169015d54a7213` |
| **2단계: SurvFace Fine-tune** | 데이터 / 전처리 | SurvFace **5,319명 / 220,888장** (`full_fr_resize_only`, bicubic 112×112) |
| | 헤드 | **MagFace** (`l_a = 10`, `u_a = 110`, `l_margin = 0.45`, `u_margin = 0.8`, `lamda = 20`, `s = 64`, `margin_am = 0.0`, **`detach_margin_norm = False`**) |
| | 옵티마이저 / 스케줄 | **Adam**, 전체 단일 LR **`0.001`**, **`weight_decay = 0.0`**, `batch_size = 64`, **40 epoch**, `milestones = [10, 20, 30]`, `lr_decay_ratio = 0.1`, `dropout = 0.6` |
| | BN / 동결 여부 | 초반 동결 없음, `output_bn_freeze_bias = False` (출력 BN bias 학습 허용) |
| | 완료 체크포인트 / Export | Epoch 40 `.pt` SHA-256: `1dba2a7709570a646de46747aa779489da53e45f0b1cad313685db71c9f46936`<br>Export `.pt` SHA-256: `e7def72de05df7ed37de90a13aa460430c4f40dd390d688cd64960f3e3ebdefa` |

### 4.2 레시피 2 실행 및 재현 절차

1. **Parent 학습**: `fine-tune/notebooks/02a_parent_regularization_control.ipynb`에서 `SEED = 8972`, `weight_decay = 0.0`으로 40 epoch 완료 (`PARENT_CONTROL_GUIDE.md` 참조).
2. **SurvFace MagFace Fine-tune**: `fine-tune/notebooks/03_finetune.ipynb`에서 `CAMPAIGN = "finetune_wd_zero_control"`, `EXECUTE = True`로 실행.
3. **Export 및 평가**: `fine-tune/notebooks/04_export_and_validate.ipynb`에서 동일 캠페인 export 후, `ronbun`에서 `INVENTORY_PURPOSE = "diagnostic_control"`, `INVENTORY_ORIGIN_ONLY = True`로 Origin 시험 ROC 평가.

> [!WARNING]
> **레시피 2 사용 시 주의사항**
> - **독립 보정 금지**: 5,319명 전체(보정 인물 1,064명 포함)를 FR 학습에 사용하므로 `ronbun`의 압축·임계값 보정(FBCC/Global-safe) 본실험에 사용할 수 없다.
> - **표현 집중 특성**: 최종 모델의 출력 `bn.bias` L2 노름이 `80.73`으로 크고, 미등록 질의의 `97.90%`(119,184/121,736)가 갤러리 최고 코사인 0.95 이상에 몰린다. `bn.bias`를 0으로 동결(`finetune_output_bn_control`, `finetune_detach_margin_control`)하면 이 편중은 줄지만 FPIR 10% TPIR@20은 `3.29%` / `5.88%`로 낮아졌다.

---

## 5. 레시피 3 (참고): 독립 임계값 보정(`ronbun`)용 SurvFace 4,255명 모델

압축(PCA·PQ) 및 독립 임계값 보정(Global-safe vs FBCC) 연구에서는 SurvFace 보정 인물 1,064명(fit 744명 + safety 320명)이 FR 학습에서 반드시 제외되어야 한다(`calibration_unseen_in_fr = True`).

- **기존 완료 4,255명 모델 (재학습 없이 즉시 사용 가능)**:
  - 출발 Parent: 이전 WD=0.0001 Parent (`3ac633038bed2bf153e2fe58aae900637881aba8c78c979d22712cc995cf879a`, Adam LR 0.001, WD 1e-4, 40 epoch)
  - Fine-tune: `03_finetune.ipynb`에서 `CAMPAIGN = "selected"` (`shared_v1`, 4,255명 / 176,205장, Adam LR 0.001, WD 1e-4, 40 epoch, dropout 0.6)
  - 최고 성능(Origin 시험 ROC / `facex-36b2f1`): FPIR 20% **CosFace 12.62%**, FPIR 10%·5%·1% **ArcFace 5.05% / 2.32% / 0.44%**
- **최신 `clean_v3` Parent 기반 4,255명 모델이 필요한 경우**:
  - 레시피 1의 `fine-tune/notebooks/clean/03_full_baselines.ipynb`에서 `PROTOCOL_SCOPE = "calibration_study"`, `DATASETS = ["survface"]`만 실행하면 동일한 안정화 레시피로 4,255명 4개 모델을 생성할 수 있으며, TinyFace·SCFace 8개는 검증 재사용된다.

---

## 6. 평가 프로토콜 및 재현성 주의사항

1. **임베딩 및 템플릿 집계 (`clean_benchmarks.py`)**
   - 모든 시험 이미지는 `eval()` 모드 FP32로 1,024D 임베딩을 추출한 뒤 L2 단위 정규화한다.
   - **SurvFace**: 갤러리 3,000명(60,294장)은 인물별 단위 임베딩을 평균한 뒤 다시 L2 정규화해 템플릿을 생성하고, 등록 질의 60,423장·미등록 질의 121,736장에 대해 코사인 유사도를 계산한다.
     - *주의*: QMUL 공식 MATLAB 스크립트의 `원 특징 평균 + 재정규화 생략 + 유클리드 거리` 방식과 다르며, 동일 clean ArcFace FPIR 20%에서 원 특징 유클리드는 현행 대비 최대 −8.33%p 낮게 측정된다(`matlab_protocol_s8972_v1`).
   - **TinyFace / SCFace**: 개별 이미지 갤러리 기준 코사인 유사도로 Rank-1/5/10/20을 계산한다. 동점 시 `clean_benchmarks.py`는 정답 점수 이상인 모든 후보를 앞순위로 두는 보수적 순위 규칙을 사용한다.
2. **SurvFace TPIR@20 및 운영점 정의**
   - `TPIR@20`은 **정답 신원이 Top-20에 포함**되고 **동시에 정답 점수가 해당 임계값 이상**인 등록 질의 비율이다(Top-1 점수 통과만으로 대신하지 않는다).
   - `origin_test_roc`는 시험 미등록 질의의 경험적 분포에서 목표 FPIR(20·10·5·1%)을 넘지 않는 경계를 구한 기술 지표이며, 별도 보정 집합에서 고정한 배포 임계값(`global_safe`, `continuous_fiqa`)과 반드시 구분해 보고한다.
3. **데이터셋 배포본 내 바이트 중복 한계**
   - 원본 파일 SHA-256 전수 감사 결과, 공식 배포본 자체에 역할 간 동일 바이트 사진이 존재한다(TinyFace 갤러리↔질의 149장: 제외 시 절대 Rank-1 약 −2.1%p 변동; SurvFace 학습↔미등록 시험 87장 및 등록↔미등록 시험 126장: 제외 시 TPIR 변동 −0.038~+0.007%p). 본 문서의 수치는 공식 프로토콜 분모를 보존한 값이다.

---

## 7. 참고 문헌 및 실험·평가 방식 출처

추후 논문 집필 시 본 레시피의 백본, 손실함수, 정렬, 데이터셋 및 평가 프로토콜의 출처로 아래 문헌을 인용할 수 있다.

1. **UCFace (기준 비교 프로토콜·Table I/XIII)**
   - J. Ahn, H. Lee, et al., *"Uncertainty-Aware Face Embedding With Contrastive Learning for Open-Set Evaluation"*, **IEEE Transactions on Information Forensics and Security (TIFS)**, 2024. DOI: `10.1109/TIFS.2024.3426973`
   - *적용 방식*: VGGFace2 사전학습 MobileFaceNet(1024D) 기반 4종 마진 헤드(CosFace·ArcFace·MagFace·AdaFace) fine-tune 비교 틀(40 epoch, Adam, batch 64, dropout 0.6, 10 epoch마다 ×0.1 감쇠) 및 저해상도 3종 벤치마크 지표(TinyFace Rank-1, SCFace d1~d3 Rank-1, SurvFace TPIR@20@FPIR)의 기준 참조.
2. **FaceX-Zoo (학습 프레임워크 및 모델 구현 기반)**
   - J. Wang, Y. Liu, Y. Hu, H. Shi, T. Mei, *"FaceX-Zoo: A PyTorch Toolbox for Face Recognition"*, **ACM Multimedia (ACM MM)**, 2021. DOI: `10.1145/3474085.3478324`
   - *적용 방식*: 백본(`MobileFaceNet`), 손실 헤드 모듈, ArcFace `112×112` 표준 5점 정렬 기준 좌표 및 PFLD 얼굴 랜드마크 검출기(`face_landmark_pfld.pkl`) 제공.
3. **MobileFaceNet (백본 아키텍처)**
   - S. Chen, Y. Liu, X. Gao, Z. Han, *"MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices"*, **CCBR**, 2018. arXiv: `1804.07573`
   - *적용 방식*: 경량 depthwise separable convolution 및 Global Depthwise Convolution(GDConv) 기반 임베딩 추출기(본 연구에서는 출력 차원을 1,024D로 확장).
4. **손실 함수(Margin-based Softmax Heads)**
   - **ArcFace**: J. Deng, J. Guo, N. Xue, S. Zafeiriou, *"ArcFace: Additive Angular Margin Loss for Deep Face Recognition"*, **CVPR**, 2019. (정규화 특징과 클래스 가중치 간 각도에 가산 마진 $m$ 적용; 본 레시피는 극단 각도 수치 안정화를 위해 단조 $m \sin m$ fallback 사용)
   - **CosFace**: H. Wang, Y. Wang, Z. Zhou, X. Ji, D. Gong, J. Zhou, Z. Li, W. Liu, *"CosFace: Large Margin Cosine Loss for Deep Face Recognition"*, **CVPR**, 2018. (코사인 공간에 직접 가산 마진 $m=0.3$ 적용)
   - **MagFace**: Q. Meng, S. Zhao, Z. Huang, F. Zhou, *"MagFace: A Universal Representation for Face Recognition and Quality Assessment"*, **CVPR**, 2021. (특징 벡터 노름에 비례하는 적응 각도 마진과 노름 정규화 항 결합; 레시피 1에서는 학습 안정화를 위해 마진 계산용 노름을 detach)
   - **AdaFace**: M. Kim, A. K. Jain, X. Liu, *"AdaFace: Quality Adaptive Margin for Face Recognition"*, **CVPR**, 2022. (배치 통계로 표준화한 특징 노름을 화질 대리 지표로 사용해 각도·코사인 마진을 적응 조절)
5. **얼굴 랜드마크 정렬 (PFLD)**
   - X. Guo, S. Li, J. Yu, J. Zhang, J. Ma, L. Ma, W. Liu, H. Ling, *"PFLD: A Practical Facial Landmark Detector"*, arXiv: `1902.10859`, 2019.
   - *적용 방식*: TinyFace 전체 이미지 및 LFW 중앙 ROI(`144×144`)에서 5점 랜드마크를 추정해 ArcFace 표준 `112×112` 유사변환 정렬에 활용.
6. **학습 데이터셋 및 평가 벤치마크**
   - **VGGFace2**: Q. Cao, L. Shen, W. Xie, O. M. Parkhi, A. Zisserman, *"VGGFace2: A Dataset for Recognising Faces across Pose and Age"*, **IEEE FG**, 2018. (8,631명·3,141,890장 고해상도 Parent 사전학습)
   - **QMUL-SurvFace**: Z. Cheng, X. Zhu, S. Gong, *"Surveillance Face Recognition Challenge"*, arXiv: `1804.09691` (2018); 심사 저널판 *"Face re-identification challenge: Are face recognition models good enough?"*, **Pattern Recognition**, vol. 107, 107422, 2020. DOI: `10.1016/j.patcog.2020.107422` (극저해상도 CCTV 1:N open-set 식별 벤치마크)
   - **TinyFace**: Z. Cheng, X. Zhu, S. Gong, *"Low-Resolution Face Recognition"*, **ACCV**, 2018. (저해상도 1:N 폐쇄집합 및 distractor 포함 순위 식별 벤치마크)
   - **SCFace**: M. Grgic, K. Delac, S. Grgic, *"SCface – Surveillance Cameras Face Database"*, **Multimedia Tools and Applications**, vol. 51, pp. 863–879, 2011. (고화질 정면 갤러리 대비 3단계 거리 d1·d2·d3 CCTV 가시광 인식 벤치마크)
   - **LFW**: G. B. Huang, M. Mattar, T. Berg, E. Learned-Miller, *"Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments"*, Technical Report, 2007/2008. (Parent 학습 중간·최종 10-fold 1:1 검증 모니터링)
7. **학습 안정화(Dropout–BN 부조화) 참고**
   - X. Li, S. Chen, X. Hu, J. Yang, *"Understanding the Disharmony Between Dropout and Batch Normalization by Variance Shift"*, **CVPR**, 2019. (Parent 학습에서 Dropout 제거 및 Fine-tune 2단계 BN2d 고정 전략의 이론적 배경 참고)
