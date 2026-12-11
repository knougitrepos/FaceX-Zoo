"""Predeclared development gate, conditional combined control and full-FR exports."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
import torch

from . import survface_clean_v3_controls as study
from .checkpoint_manager import compute_sha256, load_checkpoint
from .shared_storage import artifact_lock


BASELINE = "C0_clean_v3_40ep"
COMBINED = "AB_combined"
ALPHA = .05
PROMOTION_POLICY = {
    "fit_target_fpir": .10,
    "A1_checkpoints": list(study.EARLY),
    "A1_rule": "maximize TPIR among actual FPIR-compliant epochs, ties earliest; if none, select the best descriptive TPIR and fail FPIR gate",
    "A2_A3_B1_B2_B3_epoch": 10,
    "C0_reference_epoch": 40,
    "comparison": "matching head and raw/auto_gate representation against C0; also publish matched-time contrasts",
    "gate": "actual FPIR <= .10, paired registered identity percentile 95% lower bound > 0, raw full-unknown mean length < .50, finite losses through cutoff",
    "candidate_order": "absolute TPIR descending, delta descending, FPIR ascending, raw first, arm/head lexical",
    "joint_policy": "best passing A and B fixed settings; evaluate one combined recipe on AdaFace and MagFace if both families pass",
    "selection": "keep at most two distinct recipes and arm names, by best eligible condition per arm; freeze selected cutoff and recipe for all four full-FR heads",
    "A2_extension": "if A2 passes, evaluate its original 10-epoch endpoint on the full protocol if selected; hold any longer extension outside the fixed full-FR comparison",
    "selection_optimism": "paired intervals are nominal and do not correct for selecting among heads, arms or early epochs",
}


def operating(summary, epoch, variant):
    row = summary["epochs"][epoch-1]
    if row["epoch"] != epoch:
        raise ValueError("Nonconsecutive training receipt")
    metric = next(x for x in row["development"] if x["target"]==.10 and x["variant"]==variant)
    return metric, np.asarray(row["paired_hits"][variant],dtype=bool)


def bootstrap_weights(identities):
    _, labels = np.unique(identities,return_inverse=True)
    n = len(np.unique(labels))
    weights = np.random.default_rng(study.SEED).multinomial(n,np.full(n,1/n),size=study.GATE["bootstrap_draws"])
    return weights, labels, weights @ np.bincount(labels)


def compare(ref, candidate, bootstrap):
    weights, labels, denom = bootstrap
    gained = int((candidate & ~ref).sum())
    lost = int((ref & ~candidate).sum())
    differences = np.bincount(labels,weights=candidate.astype(int)-ref.astype(int),minlength=weights.shape[1])
    lo,hi = 100*np.quantile((weights @ differences)/denom,[ALPHA/2,1-ALPHA/2])
    return dict(gained=gained,lost=lost,delta_pp=100*(gained-lost)/len(ref),ci_low_pp=float(lo),ci_high_pp=float(hi))


def choose_short(summary, variant):
    sample = [(e,operating(summary,e,variant)[0]) for e in study.EARLY]
    eligible = [(e,m) for e,m in sample if m["realized_fpir"]<=.10]
    return max(eligible or sample,key=lambda pair:(pair[1]["tpir"],-pair[0]))[0]


def direction_limits(summary, epoch):
    raw,_ = operating(summary,epoch,"raw")
    return raw["unknown_all_length"], all(row["finite"] for row in summary["epochs"][:epoch])


def selection_row(head, arm, variant, candidate, control, epoch, bootstrap):
    m,hits = operating(candidate,epoch,variant)
    ref,old = operating(control,40,variant)
    same_epoch_ref,same_epoch_hits = operating(control,epoch,variant)
    paired = compare(old,hits,bootstrap)
    same_epoch = compare(same_epoch_hits,hits,bootstrap)
    whole,finite = direction_limits(candidate,epoch)
    checks = dict(pass_fpir=m["realized_fpir"]<=.10,pass_paired_ci=paired["ci_low_pp"]>0.,
                  pass_no_global_collapse=whole<.50,pass_finite=finite)
    return dict(head=head,arm=arm,variant=variant,epoch=epoch,tp=m["tp"],fp=m["fp"],
                registered=m["registered"],non_mated=m["non_mated"],tpir=m["tpir"],
                realized_fpir=m["realized_fpir"],raw_unknown_all_length=whole,
                c0_tp=ref["tp"],c0_fp=ref["fp"],c0_tpir=ref["tpir"],c0_fpir=ref["realized_fpir"],
                **paired, **{f"same_epoch_{k}":v for k,v in same_epoch.items()},
                c0_same_epoch_tpir=same_epoch_ref["tpir"],
                transformed=m["transformed"],**checks,passed=all(checks.values()))


def order(row):
    return (-row["tpir"], -row["delta_pp"],row["realized_fpir"],row["variant"]!="raw",row["arm"],row["head"])


def combined_settings(best_a,best_b):
    a = study.ARMS[best_a["arm"]] if best_a["arm"]!=study.A1 else study.ARMS[study.C0]
    b = study.ARMS[best_b["arm"]]
    return (b[0],a[1],b[2]),best_a["epoch"]


def read_arm(folder):
    progress = folder/"progress.json"
    if (folder/"COMPLETED").read_text(encoding="utf-8").strip()!=compute_sha256(progress):
        raise ValueError(f"No validated completion for {folder}")
    result = study.read_json(progress)
    if result["latest"]["sha256"] != compute_sha256(folder/result["latest"]["file"]):
        raise ValueError("Final training state hash mismatch")
    return result


def export_one(folder, arm_folder, state, *, head, arm, config, epoch, kept_roster_hash):
    folder.mkdir(parents=True,exist_ok=True)
    latest = state["latest"]
    source = arm_folder/latest["file"]
    if state["epochs"][-1]["epoch"]!=epoch or compute_sha256(source)!=latest["sha256"]:
        raise ValueError("Export epoch or training source differs from its fixed assignment")
    if (folder/"COMPLETED").exists():
        meta = study.read_json(folder/"export.json")
        if ((folder/"COMPLETED").read_text().strip()!=compute_sha256(folder/"export.json") or
                meta["weights_sha256"]!=compute_sha256(folder/"backbone.pt") or
                meta["training_checkpoint_sha256"]!=latest["sha256"]):
            raise ValueError("Existing export differs from the full-FR training state")
        return meta
    payload = load_checkpoint(str(source))
    if (payload["epoch"],payload["plan_sha256"])!=(epoch,state["plan_sha256"]):
        raise ValueError("Export state provenance failed")
    weights = {k.removeprefix("backbone."):v for k,v in payload["model"].items() if k.startswith("backbone.")}
    if not weights or "bn.bias" not in weights or weights["bn.bias"].count_nonzero().item()!=0:
        raise ValueError("Expected the clean_v3 backbone and zero output BN bias")
    temp = folder/"backbone.partial.pt"
    torch.save(weights,temp)
    temp.replace(folder/"backbone.pt")
    meta = dict(status="completed",role="calibration_study",head=head,arm=arm,epoch=epoch,
                classes=4255,images=176205,feat_dim=1024,
                parent_sha256=study.PARENT_SHA,roles_sha256=study.pilot.ROLES_SHA256,
                weights_sha256=compute_sha256(folder/"backbone.pt"),
                training_checkpoint_sha256=latest["sha256"],train_roster_sha256=kept_roster_hash,
                config=list(config),seed=study.SEED,training_plan_sha256=state["plan_sha256"])
    study.write_json(folder/"export.json",meta)
    (folder/"COMPLETED").write_text(compute_sha256(folder/"export.json")+"\n",encoding="utf-8")
    return meta


def write_csv(path,rows):
    if not rows:
        raise ValueError(f"Publication would be empty: {path}")
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def publish_development(folder,histories,gate_rows,decision,keep):
    final = folder/"development_results"
    if final.exists():
        manifest = study.read_json(final/"manifest.json")
        if ((final/"COMPLETED").read_text().strip()!=compute_sha256(final/"manifest.json") or
                manifest["decision_sha256"]!=study.digest(decision) or
                any(compute_sha256(final/name)!=value["sha256"] for name,value in manifest["files"].items())):
            raise ValueError("Existing development summary differs from verified gate decision")
        return final
    work = Path(mkdtemp(prefix=".development-results-",dir=folder))
    trajectory,training = [],[]
    for (head,arm),state in histories.items():
        for row in state["epochs"]:
            training.append(dict(head=head,arm=arm,epoch=row["epoch"],loss=row["loss"],finite=row["finite"],
                                 feature_frozen=row["feature_frozen"],output_bias_zero=row["output_bias_zero"],
                                 head_lr=row["lrs"][0],bn_lr=row["lrs"][1],backbone_lr=row["lrs"][2],seconds=row["seconds"]))
            if "development" in row:
                trajectory.extend(dict(head=head,arm=arm,epoch=row["epoch"],**m) for m in row["development"])
    write_csv(work/"development_trajectory.csv",trajectory)
    write_csv(work/"development_training.csv",training)
    write_csv(work/"promotion_gate.csv",gate_rows)
    study.write_json(work/"promotion_decision.json",decision)
    for receipt in (folder/"geometry").glob("stage1_*_geometry.json"):
        (work/receipt.name).write_bytes(receipt.read_bytes())
    (work/"HOW_TO_READ.md").write_text(
        "# clean_v3 SurvFace 개발 선별\n\n"
        "promotion_decision.json, promotion_gate.csv, development_trajectory.csv 순으로 읽는다. "
        "등록 평가 256명과 미등록 평가 128명은 FR 학습에서 제외됐다. 나머지 미등록 개발 역할 각 128명은 "
        "방향 추정, 임계값 적합, safety에 각각 사용했다. 실제 FPIR은 네 번째 미등록 역할에서 계산했다. "
        "TPIR은 동일 등록 질의의 성공률이며 paired 구간은 등록 신원 단위의 조건부 percentile bootstrap이다. "
        "기준은 같은 헤드·표현의 C0 Epoch 40이다. 다중 후보를 탐색하므로 선택된 수치는 개발 근거로 사용한다. "
        "수치는 0~1 비율이며 delta 및 구간은 %p다. 손실과 방향 길이는 별도 열이다. "
        "보존하지 않는 모드에서는 정식 집계 검증이 끝난 뒤 작업용 체크포인트·개별 판정과 준비한 픽셀을 정리한다.\n",
        encoding="utf-8")
    priorities = ["HOW_TO_READ.md","promotion_decision.json","promotion_gate.csv","development_trajectory.csv",
                  "development_training.csv"]
    files = {f.name:dict(sha256=compute_sha256(f),bytes=f.stat().st_size,estimated_tokens=(f.stat().st_size+2)//3)
             for f in work.iterdir() if f.is_file()}
    study.write_json(work/"manifest.json",dict(status="completed",decision_sha256=study.digest(decision),
                     development_plan_sha256=compute_sha256(folder/"development_plan.json"),
                     promotion_plan_sha256=compute_sha256(folder/"promotion_plan.json"),
                     keep_raw_results=keep,files=files,
                     recommended_upload_order=priorities+sorted(set(files)-set(priorities))))
    (work/"COMPLETED").write_text(compute_sha256(work/"manifest.json")+"\n",encoding="utf-8")
    os.rename(work,final)
    return final


def run_development_gate(folder,keep):
    _,_,dev,_ = study.dev_cohort()
    identities = [row[1] for row in dev if row[0]=="probe"]
    boot = bootstrap_weights(identities)
    histories = {(h,a):read_arm(folder/"development"/h/a) for h in study.HEADS for a in study.ARMS}
    rows = []
    recipe_map = {**study.ARMS,study.A1:study.ARMS[study.C0]}
    for h in study.HEADS:
        ctrl = histories[h,study.C0]
        for a in (study.A1,*[a for a in study.ARMS if a!=study.C0]):
            for variant in study.VARIANTS:
                candidate = ctrl if a==study.A1 else histories[h,a]
                epoch = choose_short(ctrl,variant) if a==study.A1 else 10
                rows.append(selection_row(h,a,variant,candidate,ctrl,epoch,boot))
    mechanisms = {letter:sorted((row for row in rows if row["arm"].startswith(letter) and row["passed"]),key=order)
                  for letter in ("A","B")}
    combo = None
    if all(mechanisms.values()):
        a,b = [mechanisms[letter][0] for letter in ("A","B")]
        config,epoch = combined_settings(a,b)
        combo = dict(A=a,B=b,config=config,epoch=epoch)
        recipe_map[COMBINED]=config
        source,train,dev_rows,_ = study.dev_cohort()
        geometry_root = folder/"geometry"
        dp = study.prepare_geometry(source,dev_rows,geometry_root,config[0],keep,"stage1_dev")
        tp = study.prepare_geometry(source,train,geometry_root,config[0],keep,"stage1_train")
        for h in study.HEADS:
            if a["arm"]==study.A1:
                history = histories[h,b["arm"]]
            else:
                warmup = folder/"development"/h/b["arm"]
                history = study.train_one(folder/"development"/h/COMBINED,source,train,h,COMBINED,
                                          config,study.frozen_parent(),end=10,keep=keep,stage="development",
                                          pixels=tp,dev=(dp,dev_rows),warmup=warmup)
                histories[h,COMBINED]=history
            for variant in study.VARIANTS:
                rows.append(selection_row(h,COMBINED,variant,history,histories[h,study.C0],epoch,boot))
        if getattr(dp,"_mmap",None) is not None:
            dp._mmap.close()
    promoted,seen,named = [],set(),set()
    for row in sorted((x for x in rows if x["passed"]),key=order):
        key = (*recipe_map[row["arm"]],row["epoch"])
        if key not in seen and row["arm"] not in named:
            promoted.append({**row,"training_config":list(recipe_map[row["arm"]])})
            seen.add(key)
            named.add(row["arm"])
        if len(promoted)==2:
            break
    decision = dict(parent_sha256=study.PARENT_SHA,cohort_seed=study.SEED,
                    n_comparisons=len(rows),passing_rows=sum(row["passed"] for row in rows),
                    promoted=promoted,combined=combo,policy=PROMOTION_POLICY,
                    baseline=dict(arm=BASELINE,epoch=40,training_config=list(study.ARMS[study.C0])))
    publish_development(folder,histories,rows,decision,keep)
    return decision


def run_full(folder,decision,keep):
    if not (folder/"development_results/COMPLETED").is_file():
        raise ValueError("Full-FR training requires a sealed development decision")
    parent = study.frozen_parent()
    source,rows = study.full_cohort()
    roster = study.digest(rows)
    arms = [decision["baseline"],*decision["promoted"]]
    tasks = [(arm,head) for arm in arms for head in study.FULL_HEADS]
    plan = dict(parent_sha256=study.PARENT_SHA,roles_sha256=study.pilot.ROLES_SHA256,
                selector_sha256=compute_sha256(folder/"development_results/promotion_decision.json"),
                train_roster_sha256=roster,seed=study.SEED,keep_raw_results=keep,
                task_count=len(tasks),arms=arms,heads=study.FULL_HEADS,**study.use_cuda())
    study.bind_json(folder/"full_training_plan.json",plan)
    geometry_cache = {}
    models = []
    for arm,head in tasks:
        config = tuple(arm["training_config"])
        epoch = int(arm["epoch"])
        name = arm["arm"]
        geometry = config[0]
        if geometry not in geometry_cache:
            geometry_cache[geometry] = study.prepare_geometry(source,rows,folder/"geometry",geometry,keep,"stage2_train")
        arm_dir = folder/"full_training"/name/head
        # C0 early stop is exactly the prefix of the full-FR C0 trajectory.
        reuse_prefix = config==study.ARMS[study.C0] and name!=BASELINE
        if reuse_prefix:
            arm_dir = folder/"full_training"/BASELINE/head
            parent_receipt = read_arm(arm_dir)
            state = {**parent_receipt,"epochs":parent_receipt["epochs"][:epoch],
                     "latest":parent_receipt["checkpoints"][str(epoch)]}
        else:
            warmup = (folder/"full_training"/BASELINE/head if config[0]=="resize_only"
                      and not config[2] and name!=BASELINE and epoch>3 else None)
            state = study.train_one(arm_dir,source,rows,head,name,config,parent,end=epoch,keep=keep,
                                    stage="calibration_study",pixels=geometry_cache[geometry],warmup=warmup)
        destination = folder/"exports"/name/head
        meta = export_one(destination,arm_dir,state,head=head,arm=name,config=config,epoch=epoch,
                          kept_roster_hash=roster)
        models.append(dict(**meta,path=str(destination),reused_c0_prefix=reuse_prefix,
                           checkpoint_directory=str(arm_dir),checkpoint_receipts=state["checkpoints"]))
    if len(models) != plan["task_count"]:
        raise ValueError("Incomplete full-FR export matrix")
    inventory = folder/"inventory.json"
    study.bind_json(inventory,dict(status="completed",models=models,selection_sha256=plan["selector_sha256"],
                                   full_training_plan_sha256=compute_sha256(folder/"full_training_plan.json"),
                                   keep_raw_results=keep))
    marker = folder/"FULL_TRAINING_COMPLETED"
    value = compute_sha256(inventory)
    if marker.is_file() and marker.read_text().strip()!=value:
        raise ValueError("Full training completion marker refers to another inventory")
    if not marker.exists():
        marker.write_text(value+"\n",encoding="utf-8")
    return inventory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("plan","full"))
    parser.add_argument("--keep-raw-results",action="store_true",default=study.KEEP_RAW_RESULTS)
    args=parser.parse_args()
    study.WORK.mkdir(parents=True,exist_ok=True)
    study.bind_json(study.WORK/"promotion_plan.json",dict(policy=PROMOTION_POLICY,
                    code_sha256=compute_sha256(__file__),parent_sha256=study.PARENT_SHA,
                    retention=args.keep_raw_results))
    if args.phase=="plan":
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with artifact_lock(study.WORK/"full"):
        print(run_full(study.WORK,run_development_gate(study.WORK,args.keep_raw_results),args.keep_raw_results))


if __name__=="__main__":
    main()
