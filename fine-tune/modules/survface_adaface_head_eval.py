"""Replay and publish the six sealed AdaFace development checkpoints."""
import argparse
import csv
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from . import survface_adaface_head_lr as h
from . import survface_adaface_head_metrics as m
from . import survface_clean_v3_controls as d
from . import survface_recipe_evaluation as ev
from .checkpoint_manager import compute_sha256, load_checkpoint
from .shared_storage import artifact_lock
from .survface_recipe_inputs import ROOT, require_hash

GUIDE = Path(__file__).with_name("survface_adaface_head_lr_GUIDE.md")
EXPECTED = {"metrics.csv":36, "paired.csv":54, "sensitivity.csv":27, "concentration.csv":6,
            "training.csv":80, "checkpoint_health.csv":6}
PRIORITY = ["HOW_TO_READ.md","summary.md","metrics.csv","paired.csv","sensitivity.csv",
            "concentration.csv","checkpoint_health.csv","training.csv","plan.json","development_byte_audit.json"]


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def inventory(work, plan):
    require_hash(h.REFERENCE/"manifest.json",h.REFERENCE_SHA)
    ev.verify(h.REFERENCE)
    previous = d.read_json(h.BASE/"progress.json")
    if ((h.BASE/"COMPLETED").read_text().strip()!=plan["b3_progress_sha256"]
            or previous["latest"]["sha256"]!=h.BASE_SHA or previous["latest"]!=previous["checkpoints"]["10"]):
        raise ValueError("Invalid original B3 E10")
    entries,history,observations = {},[],{}
    lineage = {}
    orders = {epoch:h.order_hash(epoch) for epoch in range(1,41)}
    for arm in ("B3","N1"):
        folder = work/arm
        cfg = d.read_json(folder/"plan.json")
        state = d.read_json(folder/"progress.json")
        if (cfg!=dict(campaign_sha256=d.digest(plan),arm=arm,recipe=h.recipe(arm),
                      first_epoch=plan["start_epoch"][arm])):
            raise ValueError("Unexpected arm metadata")
        h.check_state(folder,state,arm,d.digest(cfg),True)
        lineage[arm] = dict(folder=str(folder),plan_sha256=d.digest(cfg),progress_sha256=compute_sha256(folder/"progress.json"),
                            checkpoints={})
        prefix = previous["epochs"] if arm=="B3" else []
        for e,row in enumerate(prefix+state["epochs"],1):
            inherited = arm=="B3" and e<=10
            warm = e<=3
            if (row["epoch"]!=e or row["lrs"]!=h.rates(arm,e) or row["feature_frozen"]!=warm
                    or not row["output_bias_zero"] or not row["finite"] or not np.isfinite(row["loss"])):
                raise ValueError("Training row mismatch")
            if not inherited and (row["order_sha256"]!=orders[e] or row["bn2d_training"]!=warm
                    or row["images"]!=166432 or row["batches"]!=h.STEPS
                    or row["output_bn_end"]-row["output_bn_start"]!=h.STEPS
                    or any(row["bn2d_end_"+k]-row["bn2d_start_"+k]!=int(warm)*h.STEPS for k in ("min","max"))):
                raise ValueError("Training order or BN history mismatch")
            history.append(dict(arm=arm,epoch=e,inherited=inherited,loss=row["loss"],finite=row["finite"],
                                seconds=row["seconds"],head_lr=row["lrs"][0],bn_lr=row["lrs"][1],
                                backbone_lr=row["lrs"][2],feature_frozen=warm,output_bias_zero=row["output_bias_zero"],
                                order_sha256=orders[e],order_reconstructed_only=inherited,
                                **{k:row.get(k) for k in ("bn2d_layers","bn2d_training","bn2d_start_min","bn2d_start_max",
                                "bn2d_end_min","bn2d_end_max","output_bn_start","output_bn_end","images","batches","finished_kst")}))
            if e not in h.EPOCHS:
                continue
            src,src_state = (h.BASE,previous) if inherited else (folder,state)
            receipt = src_state["checkpoints"][str(e)]
            observations[arm,e] = d.read_json(work/"b3_e10_replay.json") if inherited else row["development"]
            if inherited:
                h.verify_payload(src,receipt,src_state["plan_sha256"],arm,e)
            entries[arm,e] = dict(file=str(src/receipt["file"]),sha256=receipt["sha256"],
                                  embedded_plan=src_state["plan_sha256"],inherited=inherited)
            lineage[arm]["checkpoints"][str(e)] = entries[arm,e]
    return entries,history,observations,lineage


def digest_tensors(state, names):
    sha = hashlib.sha256()
    for name in sorted(names):
        sha.update(name.encode())
        sha.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def health(arm,e,payload,initial_count):
    state = payload["model"]
    bn = [k for k in state if k.startswith("backbone.") and ".bn." in k and not k.startswith("backbone.bn.")]
    feature = [k for k in state if k.startswith("backbone.") and ".bn." not in k]
    tracked = [int(state[k]) for k in bn if k.endswith(".num_batches_tracked")]
    head = state["head.kernel"]
    output = int(state["backbone.bn.num_batches_tracked"])
    if (len(bn)!=245 or len(feature)!=83 or len(tracked)!=49 or set(tracked)!={initial_count+3*h.STEPS}
            or output!=initial_count+e*h.STEPS or state["backbone.bn.bias"].count_nonzero().item()!=0
            or any(torch.any(state[k]<0).item() for k in state if k.endswith(".running_var"))):
        raise ValueError("Unexpected BN or feature checkpoint state")
    return dict(arm=arm,epoch=e,bn2d_count=tracked[0],output_bn_count=output,output_bias_zero=True,
                bn2d_sha256=digest_tensors(state,bn),features_sha256=digest_tensors(state,feature),
                torch_rng_sha256=digest_tensors(payload,["torch_rng"]),
                cuda_rng_sha256=digest_tensors({"cuda":payload["cuda_rng"][0]},["cuda"]),
                adam_entries=len(payload["optimizer"]["state"]),adaface_mean=float(state["head.batch_mean"].item()),
                adaface_std=float(state["head.batch_std"].item()),head_mean_norm=float(head.norm(dim=0).mean().item()),
                linear_frobenius=float(state["backbone.linear.weight"].norm().item()))


def check_health(rows):
    for arm in h.ARMS:
        subset = [r for r in rows if r["arm"]==arm]
        if len({r["bn2d_sha256"] for r in subset})!=1 or len({r["features_sha256"] for r in subset})!=3:
            raise ValueError("Expected frozen BN2d and updated features at each checkpoint")
    for epoch in h.EPOCHS:
        subset = [r for r in rows if r["epoch"]==epoch]
        for row in subset:
            for rng in ("torch","cuda"):
                field = rng+"_rng_sha256"
                row[rng+"_rng_matches_other_arm"] = len({r[field] for r in subset})==1


def raw_output(work, uid, arm, epoch, vectors):
    folder = work/"raw"/uid
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f"{arm}_{epoch}.npy"
    if not path.exists():
        with path.open("xb") as f:
            np.save(f,vectors,allow_pickle=False)
    if not np.array_equal(np.load(path,allow_pickle=False),vectors):
        raise ValueError("Retained vectors differ")
    return dict(file=str(path),sha256=compute_sha256(path),bytes=path.stat().st_size)


def replay(work,uid,plan,source,dev,entries,observations):
    parent = d.frozen_parent()
    start = int(parent["bn.num_batches_tracked"])
    pixels = d.prepare_geometry(source,dev,None,"resize_only",False,"head_lr_dev")
    d.set_seed(d.SEED)
    net = d.clean.make_model("finetune",h.recipe("B3"),parent)
    scores,concentration,checks,raw = {},[],[],[]
    for arm,e in m.POINTS:
        h.log(f"Replaying {arm} E{e} from verified development checkpoint")
        info = entries[arm,e]
        require_hash(Path(info["file"]),info["sha256"])
        z = load_checkpoint(info["file"])
        if (z["epoch"],z["plan_sha256"])!=(e,info["embedded_plan"]):
            raise ValueError("Wrong checkpoint origin")
        checks.append(health(arm,e,z,start))
        net.load_state_dict(z["model"],strict=True)
        del z
        vectors = d.extract(net.backbone,pixels)
        if plan["keep_raw_results"]:
            raw.append(raw_output(work,uid,arm,e,vectors))
        scores[arm,e],summary = m.extract_scores(vectors,dev)
        concentration.append(dict(arm=arm,epoch=e,**summary))
        records,hits = ev.evaluate(vectors,dev)
        if info["inherited"]:
            ev.validate_replay(d.read_json(h.BASE/"progress.json"),e,records,hits)
        saved = {(r["policy"],r["target"]):r for r in observations[arm,e]}
        for r in records:
            if r["variant"]!="raw" or r["target"] not in h.TARGETS:
                continue
            old = saved[r["policy"],r["target"]]
            if (any(old[k]!=r[k] for k in ("tp","fp","top20","rank1","rank_fail","threshold_fail"))
                    or abs(old["threshold"]-r["threshold"])>1e-6 or r["transformed"]
                    or abs(summary["all_high_length"]-r["unknown_top10_length"])>1e-6):
                raise ValueError("Checkpoint replay differs from training-time evaluation")
    check_health(checks)
    return scores,concentration,checks,raw


def cross_check(metrics,observations):
    if len(metrics)!=36:
        raise ValueError("Incomplete metrics")
    for row in metrics:
        k = row["arm"],row["epoch"]
        fixed = row["policy"]=="global_safe"
        expected_policy = "global_safe" if fixed else "dev_roc"
        obs = next(x for x in observations[k] if x["policy"]==expected_policy and x["target"]==row["target"])
        if fixed or row["fp"]==obs["fp"]:
            if any(row[v]!=obs[v] for v in ("tp","fp","rank_fail","threshold_fail","top20","rank1")):
                raise ValueError("Development diagnostic or fixed threshold counts changed")
        elif row["fp"]>obs["fp"]:
            raise ValueError("Matched FP budget exceeded unconstrained count")
        if row["rank_fail"]+row["threshold_fail"]+row["tp"]!=row["registered"]:
            raise ValueError("Misclassified genuine probe")


def summary_text(uid,records,paired,checks,history):
    lines = ["# AdaFace B3와 N1의 개발 분할 대조","",f"결과 식별자 `{uid}`","",
             "학습 3,487명, 등록 질의 1,536장, 미등록 평가 1,024장이다. 모든 비율은 % 단위다.",
             "단일 seed로 학습한 비압축 원본을 비교했다. 자동 방향 제거, 공식 시험과 공식 보정은 적용하지 않았다.",
             "B3는 헤드 초기 학습률 0.0002, N1은 0.001이다. 두 조건 모두 전 구간에 같은 열화 증강을 사용했다.",""]
    for policy,title in (("matched_fp","같은 오탐 건수에서 TPIR@20"),("global_safe","개발 적합·안전 집단에서 고정한 임계값의 TPIR@20 및 실측 FPIR")):
        lines.extend([f"## {title}","", "| 조건 | Epoch | 목표 10% | 목표 5% | 목표 1% |",
                      "|---|---:|---:|---:|---:|"])
        for a,e in m.POINTS:
            data = {r["target"]:r for r in records if (r["arm"],r["epoch"],r["policy"])==(a,e,policy)}
            cells = [f"{data[p]['tpir']*100:.2f} / {100*data[p]['realized_fpir']:.2f} ({data[p]['fp']}건)"
                     for p in h.TARGETS]
            lines.append(f"| {a} | {e} | "+" | ".join(cells)+" |")
        lines.extend(["","각 칸은 TPIR@20 / 실측 FPIR (오탐 건수) 순서다.",""])
    lines.extend(["## 목표 10%에서 같은 오탐 건수로 비교한 N1 − B3","","| Epoch | 정답 증가 | 정답 감소 | 변화(%p) | 조건부 95% 구간(%p) |",
                  "|---:|---:|---:|---:|---:|"])
    for r in paired:
        if r["reference"]=="B3" and r["candidate"]=="N1" and r["policy"]=="matched_fp" and r["target"]==.1:
            lines.append(f"| {r['candidate_epoch']} | {r['gained']} | {r['lost']} | {r['delta_pp']:+.2f} | "
                         f"{r['ci_low_pp']:+.2f} ~ {r['ci_high_pp']:+.2f} |")
    lines.extend(["","## 확인 범위","",
                  f"- 80개 학습 이력 중 B3의 기존 10개를 재사용했다. 유한 손실을 기록한 이력은 {sum(x['finite'] for x in history)}개다.",
                  f"- 6개 체크포인트에서 두 조건의 CUDA 난수 상태가 일치한 Epoch 수는 {sum(r['cuda_rng_matches_other_arm'] for r in checks)//2}개다.",
                  "- 각 조건에서 E10 이후 BN2d 가중치·통계가 고정되고 특징 가중치가 갱신된 것을 확인했다.",
                  "- 조건부 구간은 등록 인물 256명을 복원추출했다. 미등록 인물까지 재표집해 경계를 다시 계산한 구간은 sensitivity.csv에 있다.",
                  "- 고정 임계값의 실측 FPIR이 목표보다 높은 경우 metrics.csv에서 target_met이 False다. 운영 환경에서 FPIR을 보장하지 않는다.",
                  "- 해석과 파일별 단위는 HOW_TO_READ.md를 참고한다. 후속 모델을 자동 채택하지 않는다.",""])
    return "\n".join(lines)


def write_bundle(folder,uid,contract,plan,data,raw):
    for filename,rows in data.items():
        if len(rows)!=EXPECTED[filename]:
            raise ValueError(f"Incomplete table {filename}")
        ev.write_table(folder/filename,rows)
    shutil.copyfile(GUIDE,folder/"HOW_TO_READ.md")
    shutil.copyfile(ROOT/"inputs/development_byte_audit.json",folder/"development_byte_audit.json")
    d.write_json(folder/"plan.json",plan)
    summary = summary_text(uid,data["metrics.csv"],data["paired.csv"],data["checkpoint_health.csv"],data["training.csv"])
    (folder/"summary.md").write_text(summary,encoding="utf-8")
    files = {p.name:dict(sha256=compute_sha256(p),bytes=p.stat().st_size,estimated_tokens=(p.stat().st_size+2)//3)
             for p in folder.iterdir()}
    if set(files)!=set(PRIORITY):
        raise ValueError("Missing or unexpected files")
    manifest = dict(status="completed",run_uid=uid,created_kst=h.now(),contract=contract,
                    checkpoints_planned=6,checkpoints_completed=6,new_epochs=70,prior_epochs=10,
                    counts=EXPECTED,keep_raw_results=plan["keep_raw_results"],raw_vectors=raw,
                    raw_individual_scores_saved=False,files=files,recommended_upload_order=PRIORITY,
                    summary_file_count=len(files),summary_bytes=sum(v["bytes"] for v in files.values()),
                    estimated_tokens=sum(v["estimated_tokens"] for v in files.values()),
                    estimate="ceil(UTF-8 bytes/3) per payload file, excluding manifest and COMPLETED")
    d.write_json(folder/"manifest.json",manifest)
    (folder/"COMPLETED").write_text(compute_sha256(folder/"manifest.json")+"\n",encoding="utf-8")


def verify(folder):
    manifest = ev.verify(folder)
    if ("ada-head-"+d.digest(manifest["contract"])[:20]!=folder.name
            or set(manifest["files"])!=set(PRIORITY) or manifest["counts"]!=EXPECTED):
        raise ValueError("Mismatched package or inventory")
    if manifest["checkpoints_planned"]!=6 or manifest["checkpoints_completed"]!=6:
        raise ValueError("Not all six evaluations are complete")
    for name,expected in EXPECTED.items():
        if len(csv_rows(folder/name))!=expected:
            raise ValueError("Wrong table size")
    rows = csv_rows(folder/"metrics.csv")
    expected = {(a,e,p,t) for a,e in m.POINTS for p in m.POLICIES for t in h.TARGETS}
    if {(r["arm"],int(r["epoch"]),r["policy"],float(r["target"])) for r in rows}!=expected:
        raise ValueError("Missing operating points")
    for row in rows:
        tp,fp = int(row["tp"]),int(row["fp"])
        if (tp+int(row["threshold_fail"])+int(row["rank_fail"])!=1536 or int(row["non_mated"])!=1024
                or int(row["registered"])!=1536 or float(row["tpir"])!=tp/1536 or float(row["realized_fpir"])!=fp/1024
                or str(fp/1024<=float(row["target"]))!=row["target_met"]):
            raise ValueError("Invalid denominators, TPIR or FPIR")
    for p in h.TARGETS:
        values = {int(r["fp"]) for r in rows if r["policy"]=="matched_fp" and float(r["target"])==p}
        if len(values)!=1 or max(values)>int(p*1024):
            raise ValueError("Unmatched FP budget")
    return manifest


def make_archive(folder):
    verify(folder)
    archive = folder.with_suffix(".zip")
    if not archive.exists():
        temp = archive.with_suffix(".partial")
        with ZipFile(temp,"x",compression=ZIP_DEFLATED,compresslevel=9) as z:
            for file in sorted(folder.iterdir()):
                z.write(file,file.name)
        os.rename(temp,archive)
    with ZipFile(archive) as z:
        if (z.testzip() is not None or sorted(z.namelist())!=sorted(p.name for p in folder.iterdir())
                or any(z.read(p.name)!=p.read_bytes() for p in folder.iterdir())):
            raise ValueError("Summary archive does not match bundle")
        total = sum(item.file_size for item in z.infolist())
    return dict(archive=str(archive),archive_sha256=compute_sha256(archive),archive_bytes=archive.stat().st_size,
                expanded_bytes=total,estimated_tokens=(total+2)//3)


def publish(work,output):
    if not all((work/arm/"COMPLETED").is_file() for arm in h.ARMS):
        raise ValueError("Both completed training arms are required")
    plan = d.read_json(work/"plan.json")
    require_hash(ROOT/"inputs/manifest.json",h.INPUT_SHA)
    source,_,dev,desc = h.t.cohort()
    if d.digest(plan)!=d.digest(h.contract(desc,plan["keep_raw_results"])):
        raise ValueError("Source, environment or recipe changed")
    entries,history,observations,lineage = inventory(work,plan)
    contract = dict(plan_sha256=d.digest(plan),training_folder=str(work),lineage=lineage,
                    evaluator_sha256=compute_sha256(__file__),metrics_sha256=compute_sha256(m.__file__),
                    guide_sha256=compute_sha256(GUIDE),b3_e10_replay_sha256=compute_sha256(work/"b3_e10_replay.json"),
                    draws=m.DRAWS,registered_seed=d.SEED,unknown_seed=d.SEED+1,cluster="identity")
    if (work/"e1_initial_check.json").is_file():
        contract["e1_check"] = d.read_json(work/"e1_initial_check.json")
        contract["e1_check_sha256"] = compute_sha256(work/"e1_initial_check.json")
    uid = "ada-head-"+d.digest(contract)[:20]
    folder = output/uid
    if folder.exists():
        verify(folder)
        return folder
    output.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(output).free < 16*2**20 or (plan["keep_raw_results"] and shutil.disk_usage(work).free<180*2**20):
        raise OSError("Insufficient result space")
    scores,concentration,checks,raw = replay(work,uid,plan,source,dev,entries,observations)
    h.log("Paired development comparison and 10000 identity bootstrap draws")
    metrics,paired = m.tables(scores,dev)
    cross_check(metrics,observations)
    data = {"metrics.csv":metrics,"paired.csv":paired,"sensitivity.csv":m.joint_sensitivity(scores,dev),
            "concentration.csv":concentration,"training.csv":history,"checkpoint_health.csv":checks}
    staging = Path(mkdtemp(prefix=".head-lr-",dir=output))
    candidate = staging/uid
    candidate.mkdir()
    write_bundle(candidate,uid,contract,plan,data,raw)
    verify(candidate)
    os.rename(candidate,folder)
    staging.rmdir()
    verify(folder)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=h.WORK)
    parser.add_argument("--output",type=Path,default=h.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    d.cv2.setNumThreads(1)
    with artifact_lock(args.work):
        receipt = args.work/"EVALUATION_COMPLETED.json"
        if receipt.exists():
            saved = d.read_json(receipt)
            folder = Path(saved["bundle"])
            require_hash(folder/"manifest.json",saved["manifest_sha256"])
            if (folder.parent!=args.output or verify(folder)["contract"]["plan_sha256"]!=d.digest(d.read_json(args.work/"plan.json"))):
                raise ValueError("Receipt belongs to another study")
        else:
            folder = publish(args.work,args.output)
        published = dict(bundle=str(folder),manifest_sha256=compute_sha256(folder/"manifest.json"),**make_archive(folder))
        d.bind_json(receipt,published)
        h.log(f"Verified bundle and archive {published}")


if __name__=="__main__":
    main()

