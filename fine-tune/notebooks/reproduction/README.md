# clean_v3 Parent → AdaFace B3 E10 → ronbun FBCC

연구 본선의 실행 순서입니다. 이전 실험 노트북과 기존 점수 검산 노트북은 이 경로를 대체하지 않습니다.

1. `01_clean_v3_parent.ipynb`: VGGFace2 공식 train(8,631명, 3,141,890장) 5점 landmark 112×112 입력 검증 또는 재생성. clean_v3 MobileFaceNet 1,024D를 ArcFace·seed 8972·SGD로 E24까지 처음부터 학습.
2. `02_survface_adaface_b3.ipynb`: 같은 run ID의 E24로 초기화. AdaFace B3 E10, SurvFace 4,255명(176,205장), 원본 resize-only/B3 열화 증강, E1–3 backbone freeze 및 E4부터 BN2d 고정. head LR 0.0002, backbone/BN LR 0.0001, Adam, batch 64, dropout 0.6, WD 0. 체크포인트에서 실제 1,024D backbone과 `provenance.json`, `handoff.json`을 내보냄.
3. ronbun의 `notebooks/reproduction/03_survface_b3_fbcc.ipynb`: 전달된 backbone으로 새 임베딩부터 PQ/FBCC/공식 시험과 `summary/` 요약 번들까지 실행.

## 시작 방법 및 설정 변수

- 두 레포에서 동일한 새 `run_id`를 지정합니다. 기본 `b3_reproduction_v1`. 기존 `clean_mfn1024_s8972_v3`은 출력 이름이 아닌 사전 생성 Parent의 읽기 전용 비교 대상입니다.
- 셀 기본값은 검증 전용입니다.
  - **01 노트북**: `PREPARE_VGG=False`, `VERIFY_ALL_IMAGES=False`, `TRAIN_PARENT=False`, `RESUME_PARENT=False`, `RECOVER_PARENT_PROVENANCE=False`, `KEEP_RAW_RESULTS=False`
  - **02 노트북**: `PARENT_RUN_ID=None`, `TRAIN_B3=False`, `RESUME_B3=False`, `RECOVER_HANDOFF=False`, `KEEP_RAW_RESULTS=False`
- `PARENT_RUN_ID=None`은 01의 새 E24를 요구하며, 다른 Parent를 묵시적으로 가져오지 않습니다. 중단된 학습을 이어갈 경우에만 같은 입력·ID에서 `RESUME_*=True`를 설정합니다.
- **원본 보존 정책(`KEEP_RAW_RESULTS`)**:
  - `01`: `False`(기본)에서는 최종 E24 체크포인트, `plan.json`, `summary.json`, `bundle.json`, `HOW_TO_READ.md`, `COMPLETED`, `parent_reproduction_provenance.json`과 중단 재개용 최신 체크포인트를 보존하고 이전 중간 epoch 체크포인트·마일스톤 벡터는 정리합니다. `True`이면 모든 중간 체크포인트와 마일스톤 벡터를 보존합니다.
  - `02`: `False`(기본)에서는 마일스톤(1, 3, 4, 5, 10) 체크포인트와 `export/`, `provenance.json`, `handoff.json`을 보존하고 비마일스톤 중간 체크포인트를 정리합니다. `True`이면 1~10 전체 epoch 체크포인트를 보존합니다.
  - 어떤 옵션에서도 기존 완료 실행이나 입력 데이터셋 원본은 삭제하지 않습니다.
- 로컬에 사용 권한이 있는 VGGFace2 원본을 공식 training 목록과 함께 준비합니다. `PREPARE_VGG`는 공식 준비 목록(`VGGFace2/protocols/official_train_v1/train_list.txt`), 추출된 이미지(`VGGFace2/extracted/official_train_v1`), 공식 `VGGFace2/meta/bb_landmark.tar.gz`에서 정렬본을 준비합니다. 이미 준비된 디렉터리는 덮어쓰지 않습니다.
- Parent는 기존 구현과 같은 검증 패널(LFW/SCFace/TinyFace)도 필요합니다. SurvFace raw crop과 해시 고정된 역할 목록은 데이터 루트 아래에 있어야 합니다.
- `FACE_DATASET_ROOT` 기본 `F:/face_datasets`, `FACE_MODEL_ROOT` 기본 `F:/models`. Windows Python 3.11, PyTorch 2.7.1+cu118, OpenCV 5.0.0에서 검증했습니다. 전체 학습은 CUDA가 필요합니다.

## 산출물 및 출처 기록

- Parent: `<FACE_MODEL_ROOT>/facex/clean_ucface/<run_id>/parent/` 및 `<run_id>/parent_reproduction_provenance.json`
- B3: `<FACE_MODEL_ROOT>/facex/clean_ucface/<run_id>/survface_b3_4255/`(`training/`, `export/`, `provenance.json`, `handoff.json`)
- 01은 `<run_id>/source_snapshot/`, 02는 `<run_id>/survface_b3_4255/source_snapshot/`에 시작 시점의 `start.json`과 `parent.zip` 또는 `b3.zip`을 남깁니다. 실행에 사용하는 고정 구현 파일, 재현 모듈, 레시피, 해당 노트북 셀 소스가 대상입니다. Python 모듈과 `reference_recipe.json`은 `execution_file_sha256`으로, 시작 시점 노트북 셀 소스는 `notebook_file_sha256`으로 구분 기록합니다. Python 모듈은 Git 스테이징 여부와 관계없이 실행 당시의 파일 바이트로 보관합니다. 노트북은 셀 종류와 내용만 기록합니다. 이 사본은 로컬 보관용입니다.
- 시작 기록에는 FaceX-Zoo의 Git 커밋·브랜치·변경 상태, 관련 파일별 SHA-256, 실행 환경과 보존 설정이 포함됩니다. **재개 및 완료 시점의 라이브 무결성 검사(`live_integrity_scope="execution_code_and_recipe_only"`)는 실제 실행되는 Python 모듈과 `reference_recipe.json`에만 적용**합니다. 따라서 디스크의 노트북에서 `RESUME_PARENT=True`/`RESUME_B3=True`를 바꾸거나 실행 중 노트북을 저장해도 재개나 완료 게시가 막히지 않으며, 시작 시점 노트북 사본은 zip 안에 불변 보존됩니다. 반대로 실제 Python 모듈, 기준 레시피, 재개 시 일치해야 하는 실험 설정(`keep_raw_results`, `parent_sha256`, `seed`, `batch_size` 등)이 달라지면 즉시 중단합니다. 시작 기록이 없던 기존 중단 실행은 `resume_only`로 구분합니다. 처음부터 기록한 실행은 `from_start`입니다. 03은 평가할 때의 별도 Git 상태를 기록합니다.
- B3 기준 JSON에서 정수로 저장한 `scale`, `l_a`, `u_a`, `lamda`, `weight_decay`, `augmentation.rotation_degrees` 여섯 값은 정수와 값이 같은 실수도 허용합니다. 이 처리는 레시피 비교에만 적용됩니다. 원본 계획 파일 해시와 전체 계획의 식별자는 학습 코드가 기록한 그대로 검증합니다.
- `handoff.json`은 Parent E24, `training/plan.json`의 28개 `implementation` 해시와 `study_code_sha256`, `export_code_sha256`, `training/progress.json`, E10 체크포인트, `export/backbone.pt`, `provenance.json` 해시를 모두 묶어 `verify-handoff` 및 ronbun 03에서 검증합니다.

**5,319명 B3 E10/E40**은 UCFace Table I 대조용 별도 실험입니다. 원래의 `modules.survface_b3_full`과 [전용 가이드](../../modules/survface_b3_full_GUIDE.md)를 사용합니다. 그 모델은 1,064명도 학습했으므로 이 FBCC 경로에 전달하지 않습니다. N0/N1/N2 및 C0는 이 본선에서 실행하지 않습니다.

## 입력 이동, 경로 이식성 및 독립 이미지 전수검증

- 01의 기본 점검(`plan`)은 VGGFace2 준비 완료 기록, 목록·manifest, 정렬 정책과 Parent 진단 패널(LFW 7,701장, SCFace 1,280장, TinyFace 8,171장)을 빠르게 검사합니다.
- `VERIFY_ALL_IMAGES=True`는 단독 검증으로 사용합니다. 준비·학습·재개와 동시에 선택하면 파일을 만들기 전에 중단합니다. `--report-out`에는 새 경로를 지정합니다. 목록 두 파일 중 한쪽에만 남는 행이 있어도 실패로 기록합니다.
- 학습을 시작하지 않고 3,141,890장 전체 정렬본의 파일 누락·손상·SHA-256을 독립 검증하려면 `01`에서 `VERIFY_ALL_IMAGES=True`를 켜거나 다음 명령을 실행합니다.
  ```powershell
  py -3.11 -B -m modules.reproduce_survface_b3 verify-vgg --data-root F:/face_datasets
  ```
  진행률, 처리 이미지 수, 속도(img/s), 예상 잔여 시간(ETA), 오류 수, 오류 위치 및 최종 요약 JSON을 출력합니다. `full_verification_completed=True`는 전체 3,141,890장 검사가 오류 0건으로 완료된 경우에만 기록됩니다.
- 준비본을 옮길 때는 `processed` 아래의 폴더 전체를 원래 구조로 복사하고 `FACE_DATASET_ROOT`만 바꿉니다. `vgg_input()`은 입력 루트를 내부적으로 정규화(Windows 8.3 단축 경로 및 드라이브 이동 포함)하며, 실제 파일의 줄바꿈(LF/CRLF) 무결성과 역사적 Windows CRLF 기준 해시 검증을 구분합니다. POSIX 경로 및 LF 줄바꿈은 Windows에서 단위 테스트로 모의 검증했으나, 실제 Linux/POSIX OS 환경 실행은 아직 미검증 상태입니다.
- 02는 코드 계약(`verify_code_contract`), 데이터셋 계약(`verify_dataset_contract`), Parent E24 계약(`verify_parent_contract`), B3 학습 계약(`verify_training_contract`), Export 계약(`verify_export_contract`)을 분리해 검증합니다.

## Parent 출처 전단 검증, 복구 및 과거 Parent 구분

- 신규 Parent(`parent_mode="new"`)는 `parent/COMPLETED`·`summary.json`·`plan.json`·E24 체크포인트뿐 아니라 `source_snapshot/start.json`, `source_snapshot/parent.zip`, `parent_reproduction_provenance.json`이 모두 완전해야 합니다. 이 중 하나라도 누락되거나 손상되면 `verify-parent`, `plan-b3`, 그리고 실제 `b3` 학습 진입 시점에서(B3 학습을 시작하기 전에) 즉시 차단됩니다.
- 완료된 정상 Parent는 보관된 `source_snapshot/parent.zip`과 `parent_reproduction_provenance.json`을 기준으로 검증하므로, **완료 이후 현재 작업 트리가 바뀌더라도 거부되지 않습니다.**
- **Parent 최종 출처 기록만 누락·손상된 경우의 명시적 복구**: `01`에서 `RECOVER_PARENT_PROVENANCE=True`를 단독 설정하거나 다음 명령을 실행합니다.
  ```powershell
  py -3.11 -B -m modules.reproduce_survface_b3 recover-parent --run-id b3_reproduction_v1
  ```
  `recover-parent`는 재학습과 데이터셋 접근 없이 완료된 `parent/` 봉인과 `source_snapshot/start.json`·`parent.zip`(보관된 28개 구현·레시피 해시 포함)을 검증해 `parent_reproduction_provenance.json`만 복구합니다. 깨진 JSON은 `parent_reproduction_provenance.interrupted.001.json` 순번으로 보존하며, 내용이 충돌하는 정상 JSON이나 손상된 보관 자료가 있으면 중단합니다.
- **과거 Parent 명시 사용 구분**: `clean_mfn1024_s8972_v3`은 `--parent-run-id clean_mfn1024_s8972_v3`로 명시 지정한 경우에만 `parent_mode="historical"`로 검증합니다. 신규 Parent 재현 경로(`PARENT_RUN_ID=None`)에서는 과거 Parent 체크포인트를 허용하지 않습니다.

## 인계 파일만 복구할 때

같은 `run_id`와 `PARENT_RUN_ID`에서 `TRAIN_B3=False, RECOVER_HANDOFF=True`로 02를 실행하거나 `fine-tune`에서 다음을 실행합니다.

```powershell
py -3.11 -B -m modules.reproduce_survface_b3 recover --run-id b3_reproduction_v1
```

다른 Parent를 사용했다면 같은 `--parent-run-id`를 추가합니다.

- `recover`는 Parent E24와 해당 계획·요약·완료 표식, B3의 `training/`·`export/`와 남아 있는 출처 기록을 검증합니다. 원본 이미지에 접근하지 않습니다. 생성된 출처 사본은 폴더를 이동할 때도 함께 보존합니다. 내보내기 직후 최종 출처 파일을 쓰기 전에 중단됐다면 시작 시점 사본과 현재 소스의 일치 여부도 확인합니다.
- 01이 완료된 뒤에는 `verify-parent --run-id b3_reproduction_v1`로 E24를, 02가 완료된 뒤에는 `verify-handoff --run-id b3_reproduction_v1`로 인계를 검증할 수 있습니다. 두 명령 모두 `py -3.11 -B -m modules.reproduce_survface_b3` 뒤에 붙여 실행합니다.
- 학습·export를 반복하지 않으며, Parent E24, `training/plan.json`의 `implementation`·`study_code_sha256`, `export_code_sha256`, E10 및 `backbone.pt` 해시를 모두 검증합니다.
- 손상된 `handoff.json`은 `handoff.interrupted.001.json`, `002`, `003` 순번으로 보존한 뒤 원자적으로 교체하므로 여러 차례 손상이 발생해도 기존 백업을 잃지 않습니다.
- 동일한 정상 인계는 멱등하게 유지하며, 내용이 충돌하는 정상 JSON이나 손상된 training/export가 있으면 즉시 중단합니다.
