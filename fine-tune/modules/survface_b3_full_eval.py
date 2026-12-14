"""Sealed Origin-only evaluation of the preselected B3 E10 and fixed E40."""
import csv
import math
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from . import clean_benchmarks as benchmark
from . import survface_b3_full_inputs as src
from . import survface_b3_full_train as t
from . import survface_clean_v3_controls as d
from .survface_recipe_evaluation import write_table

GUIDE=Path(__file__).with_name("survface_b3_full_GUIDE.md")
NREG=60423
NUNK=121736
DRAWS=10000
REASON="5,319명 학습에 기존 보정 1,064명이 포함됨. 별도 적격 미학습 보정셋이 확인되지 않음."
TABLES={"A_origin_roc.csv":8,"B_fixed_status.csv":8,"paired.csv":4,"training.csv":40,"score_summary.csv":2}
ORDER=["summary.md","HOW_TO_READ.md","A_origin_roc.csv","B_fixed_status.csv","paired.csv",
       "score_summary.csv","training.csv","training_plan.json","input_audit.json","evaluation_plan.json"]


def interval_columns(hits,ids,draws=DRAWS):
    """Resample the same enrolled persons for both epochs. Boundaries and gallery stay fixed."""
    _,labels=np.unique(ids,return_inverse=True)
    size=len(np.unique(labels))
    counts=np.bincount(labels)
    data=np.column_stack([np.bincount(labels,weights=h.astype(np.int64),minlength=size) for h in hits])
    rng=np.random.default_rng(src.SEED)
    result=[]
    for start in range(0,draws,100):
        weights=rng.multinomial(size,np.full(size,1/size),size=min(100,draws-start))
        result.append((weights@data)/(weights@counts)[:,None])
    return np.concatenate(result)


def operating_point(best,genuine,ranks,target,common=None):
    allowed=math.floor(len(best)*target)
    use=allowed if common is None else common
    if not 0<=use<=allowed<len(best):
        raise ValueError("Invalid FP count")
    cut=float(np.nextafter(np.sort(best.astype(np.float64))[::-1][use],np.inf))
    known=ranks<=20
    good=known&(genuine.astype(np.float64)>=cut)
    fp=int((best.astype(np.float64)>=cut).sum())
    if fp>allowed or (common is not None and fp!=common):
        raise ValueError("Split a tie or exceeded the budget")
    return dict(threshold=cut,budget=allowed,fp=fp,non_mated=len(best),tp=int(good.sum()),registered=len(good),
                realized_fpir=fp/len(best),tpir=float(good.mean()),target_met=fp/len(best)<=target,
                rank_fail=int((~known).sum()),threshold_fail=int((known&~good).sum())),good


def attainable(scores,target):
    sizes=np.unique(scores,return_counts=True)[1][::-1].cumsum()
    return {0,*sizes[sizes<=math.floor(target*len(scores))].tolist()}


def score_file(work,epoch):
    if epoch not in t.EVAL:
        raise ValueError("Only E10 and E40 have authorized official evaluation")
    return work/"raw"/f"epoch_{epoch:02d}_origin.npz"


def infer(work,net,state,key,epoch,contract):
    path=score_file(work,epoch)
    path.parent.mkdir(exist_ok=True)
    record=work/f"evaluation_e{epoch:02d}.json"
    info=state["checkpoints"][str(epoch)]
    receipt=dict(epoch=epoch,checkpoint_sha256=info["sha256"],contract_sha256=d.digest(contract))
    if record.is_file():
        result=src.read(record)
        if result["source"]!=receipt or result["scores_sha256"]!=src.sha(path):
            raise ValueError("Conflicting in-progress evaluation")
        src.log(f"Verified previously scored E{epoch}, no new inference")
        return result
    if path.exists():
        raise FileExistsError(f"Check unreceipted results before recovery: {path}")
    z=t.payload(work/"B3",info,epoch,key)
    net.load_state_dict(z["model"],strict=True)
    del z
    start=time.perf_counter()
    src.log(f"E{epoch} official Origin starts. 60,294 gallery, 60,423 registered, 121,736 unknown.")
    result=benchmark.evaluate_survface(net.backbone,src.ROOT.parent,raw_file=path)
    summary=dict(source=receipt,metrics=result,scores_sha256=src.sha(path),finished_kst=src.now(),
                 seconds=time.perf_counter()-start)
    d.bind_json(record,summary)
    src.log(f"E{epoch} official Origin finished in {summary['seconds']:.1f}s")
    return summary


def arrays(path,registered,image_ids):
    with np.load(path,allow_pickle=False) as data:
        if not np.array_equal(data["registered"],registered) or not np.array_equal(data["image_ids"],image_ids):
            raise ValueError("Official image identity order changed")
        best=data["best"][~registered].astype(np.float64)
        genuine=data["genuine"][registered].astype(np.float64)
        ranks=data["ranks"][registered]
    if (len(best)!=NUNK or len(genuine)!=NREG or not np.isfinite(best).all() or not np.isfinite(genuine).all()
            or not (1<=ranks.min()<=ranks.max()<=3000)):
        raise ValueError("Unexpected official cohort or score values")
    return best,genuine,ranks


def calculate(work,reports):
    _,rows=benchmark.evaluation_rows(src.ROOT.parent,"survface")
    probes=[r for r in rows if r["role"]!="test_gallery"]
    registered=np.array([r["role"]=="test_registered_probe" for r in probes])
    image_ids=np.array([r["image_id"] for r in probes])
    ids=np.array([r["identity_id"] for r in probes if r["role"]=="test_registered_probe"])
    if len(np.unique(ids))!=3000 or int(registered.sum())!=NREG or len(registered)-int(registered.sum())!=NUNK:
        raise ValueError("Official identity counts changed")
    values={}
    summary=[]
    points,paired,fixed=[],[],[]
    for e in t.EVAL:
        path=score_file(work,e)
        if src.sha(path)!=reports[e]["scores_sha256"]:
            raise ValueError("Unverified official scores")
        best,genuine,ranks=arrays(path,registered,image_ids)
        values[e]=(best,genuine,ranks)
        high=int((best>=float(np.float32(.95))).sum())
        if high!=reports[e]["metrics"]["unknown_cos_ge_095"]:
            raise ValueError("High-score diagnostic mismatch")
        summary.append(dict(epoch=e,rank1=int((ranks==1).sum()),top20=int((ranks<=20).sum()),
                            registered=NREG,unknown=NUNK,unknown_ge_095=high,unknown_fraction_ge_095=high/NUNK,
                            genuine_median=float(np.median(genuine)),unknown_q90=float(np.quantile(best,.90)),
                            unknown_q95=float(np.quantile(best,.95)),unknown_q99=float(np.quantile(best,.99))))
    flags=[]
    paired_flags=[]
    for p,reference in zip(t.TARGETS,t.REFERENCE,strict=True):
        shared=max(attainable(values[10][0],p)&attainable(values[40][0],p))
        matched={}
        for e in t.EVAL:
            best,genuine,ranks=values[e]
            direct,_=operating_point(best,genuine,ranks,p)
            old=reports[e]["metrics"][f"{p:.2f}"]
            if (old["tp"]!=direct["tp"] or old["fp"]!=direct["fp"] or old["threshold"]!=direct["threshold"]
                    or old["rank_failures"]!=direct["rank_fail"] or old["threshold_failures"]!=direct["threshold_fail"]
                    or old["tpir_at_20"]!=direct["tpir"] or old["realized_fpir"]!=direct["realized_fpir"]):
                raise ValueError("Canonical ROC check failed")
            if d.cosine_bound(best,p)!=direct["threshold"]:
                raise ValueError("Tie-aware ROC differs from the official score diagnostic")
            same,hits=operating_point(best,genuine,ranks,p,shared)
            matched[e]=hits
            flags.append((ranks<=20)&(genuine>=direct["threshold"]))
            points.append(dict(epoch=e,role="preselected_primary" if e==10 else "fixed_endpoint",target_fpir=p,
                               **direct,tpir_pct=100*direct["tpir"],paper_pct=reference,
                               gap_pp=100*direct["tpir"]-reference,matched_fp=shared,matched_tp=same["tp"],
                               matched_tpir=same["tpir"],matched_threshold=same["threshold"]))
            fixed.append(dict(epoch=e,target_fpir=p,status="unmeasured",threshold=None,tp=None,fp=None,
                              tpir=None,realized_fpir=None,reason=REASON))
        first,last=matched[10],matched[40]
        paired_flags.extend([first,last])
        paired.append(dict(target_fpir=p,fp=shared,non_mated=NUNK,realized_fpir=shared/NUNK,registered=NREG,
                           tp_e10=int(first.sum()),tp_e40=int(last.sum()),
                           gained_e40=int((last&~first).sum()),lost_e40=int((first&~last).sum()),
                           delta_e40_minus_e10_pp=100*(int(last.sum())-int(first.sum()))/NREG))
    boot=interval_columns(flags+paired_flags,ids)
    for i,row in enumerate(points):
        row["tpir_ci_low"],row["tpir_ci_high"]=map(float,np.quantile(boot[:,i],[.025,.975]))
    for i,row in enumerate(paired):
        j=len(flags)+2*i
        row["ci_low_pp"],row["ci_high_pp"]=map(float,np.quantile(100*(boot[:,j+1]-boot[:,j]),[.025,.975]))
    return points,fixed,paired,summary


def training_table(state):
    return [dict(epoch=r["epoch"],loss=r["loss"],finite=r["finite"],seconds=r["seconds"],
                 images=r["images"],batches=r["batches"],head_lr=r["lrs"][0],bn_lr=r["lrs"][1],
                 backbone_lr=r["lrs"][2],feature_frozen=r["feature_frozen"],bn2d_training=r["bn2d_training"],
                 bn2d_count=r["bn2d_end_max"],output_bn_count=r["output_bn_end"],
                 output_bias_zero=r["output_bias_zero"],order_sha256=r["order_sha256"],finished_kst=r["finished_kst"])
            for r in state["epochs"]]


def markdown(uid,points,summary):
    lines=["# SurvFace 5,319명 AdaFace B3 공식 평가", "",f"결과 ID {uid}","",
           "공식 시험 원본 코사인 ROC다. E10이 사전 선정 주 결과이며 E40은 비교 시점이다. 학습 seed는 8972 한 개다.",
           "등록 질의 60,423장, 미등록 질의 121,736장이며 실제 FPIR과 TPIR은 % 단위다. 차이는 로컬 결과에서 논문 값을 뺀 %p다.","",
           "| Epoch | 목표 FPIR | 실제 FPIR | FP | TP | TPIR@20 | 논문 일반 AdaFace | 차이 |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(points,key=lambda x:(x["epoch"],-x["target_fpir"])):
        lines.append(f"| {r['epoch']} | {100*r['target_fpir']:.0f} | {100*r['realized_fpir']:.4f} | {r['fp']} | "
                     f"{r['tp']} | {r['tpir_pct']:.3f} | {r['paper_pct']:.2f} | {r['gap_pp']:+.3f} |")
    lines+=["","## 고정 임계값","","E10과 E40의 네 지점 모두 미측정이다. "+REASON,"",
            "공식 시험 점수에서 구한 경계는 운영용으로 전이하지 않는다. 고정 임계값의 빈 수치 필드는 0을 의미하지 않는다.",""]
    for r in summary:
        lines.append(f"- E{r['epoch']}의 Top-20 포함은 {r['top20']:,}건, 미등록 최대 코사인 0.95 이상은 {r['unknown_ge_095']:,}건이다.")
    lines+=["","중복 이미지 및 독립성 한계는 input_audit.json과 HOW_TO_READ.md를 참조한다.",""]
    return "\n".join(lines)


def check_tables(tables):
    """Cross-check every exported aggregate before temporary scores can be released."""
    train = tables["training.csv"]
    if [int(row["epoch"]) for row in train] != list(range(1, 41)):
        raise ValueError("Missing or unordered epoch")
    for row in train:
        epoch = int(row["epoch"])
        if (row["finite"] != "True" or not math.isfinite(float(row["loss"]))
                or not 0 < float(row["seconds"]) < math.inf
                or int(row["images"]) != src.COUNT or int(row["batches"]) != t.STEPS
                or [float(row[k]) for k in ("head_lr", "bn_lr", "backbone_lr")] != t.rates(epoch)
                or row["feature_frozen"] != str(epoch <= 3) or row["bn2d_training"] != str(epoch <= 3)
                or row["output_bias_zero"] != "True"
                or int(row["bn2d_count"]) != 589104 + min(epoch, 3) * t.STEPS
                or int(row["output_bn_count"]) != 589104 + epoch * t.STEPS
                or len(bytes.fromhex(row["order_sha256"])) != 32):
            raise ValueError(f"Invalid exported training state at E{epoch}")
    diagnostics = {int(r["epoch"]): r for r in tables["score_summary.csv"]}
    if set(diagnostics) != set(t.EVAL):
        raise ValueError("Missing score diagnostic")
    for row in diagnostics.values():
        if (int(row["registered"]) != NREG or int(row["unknown"]) != NUNK
                or not 0 <= int(row["rank1"]) <= int(row["top20"]) <= NREG
                or not 0 <= int(row["unknown_ge_095"]) <= NUNK
                or int(row["unknown_ge_095"]) / NUNK != float(row["unknown_fraction_ge_095"])
                or not math.isfinite(float(row["genuine_median"]))
                or not -1.001 <= float(row["unknown_q90"]) <= float(row["unknown_q95"])
                <= float(row["unknown_q99"]) <= 1.001):
            raise ValueError("Invalid exported score diagnostic")
    points = {(int(r["epoch"]), float(r["target_fpir"])): r for r in tables["A_origin_roc.csv"]}
    for (epoch, target), row in points.items():
        expected_role = "preselected_primary" if epoch == 10 else "fixed_endpoint"
        if (row["role"] != expected_role or row["target_met"] != "True"
                or int(row["budget"]) != math.floor(target * NUNK)
                or not 0 <= int(row["matched_fp"]) <= int(row["fp"]) <= int(row["budget"])
                or not 0 <= int(row["matched_tp"]) <= int(row["tp"]) <= int(diagnostics[epoch]["top20"])
                or float(row["matched_tpir"]) != int(row["matched_tp"]) / NREG
                or not -1.001 <= float(row["threshold"]) <= float(row["matched_threshold"]) <= 1.001
                or int(row["rank_fail"]) != NREG - int(diagnostics[epoch]["top20"])
                or float(row["tpir_pct"]) != 100 * float(row["tpir"])
                or not 0 <= float(row["tpir_ci_low"]) <= float(row["tpir_ci_high"]) <= 1):
            raise ValueError("Invalid matched or direct ROC point")
    for epoch in t.EVAL:
        records = [points[epoch, p] for p in t.TARGETS]
        for loose, strict in zip(records, records[1:]):
            if (float(loose["threshold"]) > float(strict["threshold"])
                    or int(loose["tp"]) < int(strict["tp"]) or int(loose["fp"]) < int(strict["fp"])):
                raise ValueError("Nonmonotone ROC")
    pairs = {float(r["target_fpir"]): r for r in tables["paired.csv"]}
    if set(pairs) != set(t.TARGETS):
        raise ValueError("Missing paired comparison")
    for target, row in pairs.items():
        fp = int(row["fp"])
        first, last = (points[e, target] for e in t.EVAL)
        a, b = int(first["matched_tp"]), int(last["matched_tp"])
        gained, lost = int(row["gained_e40"]), int(row["lost_e40"])
        if (int(row["non_mated"]) != NUNK or int(row["registered"]) != NREG
                or int(first["matched_fp"]) != fp or int(last["matched_fp"]) != fp
                or float(row["realized_fpir"]) != fp / NUNK
                or (int(row["tp_e10"]), int(row["tp_e40"])) != (a, b)
                or not 0 <= gained <= min(b, NREG-a) or not 0 <= lost <= min(a, NREG-b)
                or gained - lost != b - a or float(row["delta_e40_minus_e10_pp"]) != 100 * (b-a) / NREG
                or not -100 <= float(row["ci_low_pp"]) <= float(row["ci_high_pp"]) <= 100):
            raise ValueError("Invalid paired accounting")


def check_contract(folder, result, contract):
    plan = src.read(folder / "training_plan.json")
    if (contract["train_sha256"] != d.digest(plan)
            or plan["input_audit_sha256"] != src.sha(folder / "input_audit.json")
            or contract["guide_sha256"] != src.sha(folder / "HOW_TO_READ.md")
            or contract["benchmark_sha256"] != plan["implementation"]["clean_benchmarks"]
            or set(contract["checkpoints"]) != {str(e) for e in t.SAVE}
            or contract["official_epochs"] != plan["evaluation_epochs"] or contract["official_epochs"] != [10, 40]
            or contract["primary"] != 10 or plan["primary_epoch"] != 10 or plan["priority_fpir"] != .01
            or contract["targets"] != list(t.TARGETS) or contract["reference_pct"] != list(t.REFERENCE)
            or any(contract[k] is not False for k in ("selection_on_test", "fixed_calibration",
                                                       "use_compression", "use_direction_removal"))
            or contract["keep_raw_results"] != plan["keep_raw_results"]
            or result["keep_raw_results"] != plan["keep_raw_results"]
            or result["planned_roc"] != 8 or result["completed_roc"] != 8
            or result["fixed_threshold_status"] != "unmeasured" or result["fixed_reason"] != REASON
            or set(result["score_receipts"]) != {"10", "40"}):
        raise ValueError("Official evaluation contract differs from the frozen training plan")
    for receipt in result["score_receipts"].values():
        if (len(bytes.fromhex(receipt["sha256"])) != 32 or bool(receipt["file"]) != plan["keep_raw_results"]
                or not 0 < receipt["seconds"] < math.inf):
            raise ValueError("Invalid score receipt")
    files = list(result["files"].values())
    if (result["recommended_upload_order"] != ORDER or result["summary_file_count"] != len(files)
            or result["summary_bytes"] != sum(x["bytes"] for x in files)
            or result["estimated_tokens"] != sum((x["bytes"] + 2) // 3 for x in files)):
        raise ValueError("Inconsistent summary inventory")


def verify(folder):
    result=src.read(folder/"manifest.json")
    contract=src.read(folder/"evaluation_plan.json")
    if (result["status"]!="completed" or result["run_uid"]!=folder.name or folder.name!="b3-full-"+d.digest(contract)[:20]
            or (folder/"COMPLETED").read_text().strip()!=src.sha(folder/"manifest.json")
            or result["counts"]!=TABLES or set(result["files"])!=set(ORDER)
            or {p.name for p in folder.iterdir()}!=set(ORDER)|{"COMPLETED","manifest.json"}):
        raise ValueError("Incomplete B3 result")
    for name,entry in result["files"].items():
        if src.sha(folder/name)!=entry["sha256"] or (folder/name).stat().st_size!=entry["bytes"]:
            raise ValueError(f"Bundle inventory differs: {name}")
    tables={}
    for name,n in TABLES.items():
        with (folder/name).open(encoding="utf8",newline="") as stream:
            rows=list(csv.DictReader(stream))
        if len(rows)!=n:
            raise ValueError("Incomplete table")
        tables[name]=rows
    for name in ("A_origin_roc.csv","B_fixed_status.csv"):
        if {(int(r["epoch"]),float(r["target_fpir"])) for r in tables[name]}!={(e,p) for e in t.EVAL for p in t.TARGETS}:
            raise ValueError("Unexpected evaluation scope")
    for r in tables["A_origin_roc.csv"]:
        tp,fp=int(r["tp"]),int(r["fp"])
        target=float(r["target_fpir"])
        if (int(r["registered"])!=NREG or int(r["non_mated"])!=NUNK or tp/NREG!=float(r["tpir"])
                or fp/NUNK!=float(r["realized_fpir"]) or fp>math.floor(NUNK*target)
                or tp+int(r["rank_fail"])+int(r["threshold_fail"])!=NREG
                or float(r["paper_pct"])!=t.REFERENCE[t.TARGETS.index(target)]
                or not math.isclose(float(r["gap_pp"]),100*float(r["tpir"])-float(r["paper_pct"]))):
            raise ValueError("ROC accounting or paper reference mismatch")
    if any(r["status"]!="unmeasured" or not r["reason"] or any(r[k] for k in ("tp","fp","tpir","threshold","realized_fpir"))
           for r in tables["B_fixed_status.csv"]):
        raise ValueError("A calibrated result cannot be inferred from the official ROC")
    check_contract(folder, result, contract)
    check_tables(tables)
    return result


def archive(folder):
    verify(folder)
    path=folder.with_suffix(".zip")
    if not path.exists():
        tmp=path.with_suffix(".partial")
        with zipfile.ZipFile(tmp,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for f in sorted(folder.iterdir()):
                z.write(f,f.name)
        os.rename(tmp,path)
    with zipfile.ZipFile(path) as z:
        if (z.testzip() is not None or sorted(z.namelist())!=sorted(p.name for p in folder.iterdir())
                or any(z.read(p.name)!=p.read_bytes() for p in folder.iterdir())):
            raise ValueError("ZIP differs from sealed results")
        size=sum(x.file_size for x in z.infolist())
    return dict(bundle=str(folder),manifest_sha256=src.sha(folder/"manifest.json"),archive=str(path),
                archive_sha256=src.sha(path),archive_bytes=path.stat().st_size,expanded_bytes=size,
                estimated_tokens=(size+2)//3)


def package(output,uid,work,plan,contract,reports,state):
    points,fixed,paired,summary=calculate(work,reports)
    tables={"A_origin_roc.csv":points,"B_fixed_status.csv":fixed,"paired.csv":paired,
            "training.csv":training_table(state),"score_summary.csv":summary}
    tmp=Path(tempfile.mkdtemp(prefix=".publish-",dir=output))
    folder=tmp/uid
    folder.mkdir()
    for name,rows in tables.items():
        write_table(folder/name,rows)
    for name in ("input_audit.json","training_plan.json"):
        shutil.copyfile(work/name,folder/name)
    d.write_json(folder/"evaluation_plan.json",contract)
    shutil.copyfile(GUIDE,folder/"HOW_TO_READ.md")
    (folder/"summary.md").write_text(markdown(uid,points,summary),encoding="utf8")
    inventory={f.name:dict(sha256=src.sha(f),bytes=f.stat().st_size,estimated_tokens=(f.stat().st_size+2)//3)
               for f in folder.iterdir()}
    manifest=dict(schema="survface-b3-official-5319-v1",run_uid=uid,status="completed",created_kst=src.now(),
                  planned_roc=8,completed_roc=8,fixed_threshold_status="unmeasured",fixed_reason=REASON,
                  counts=TABLES,keep_raw_results=plan["keep_raw_results"],
                  score_receipts={str(e):dict(sha256=reports[e]["scores_sha256"],
                       file=str(score_file(work,e)) if plan["keep_raw_results"] else None,
                       seconds=reports[e]["seconds"]) for e in t.EVAL},
                  files=inventory,recommended_upload_order=ORDER,summary_file_count=len(inventory),
                  summary_bytes=sum(r["bytes"] for r in inventory.values()),
                  estimated_tokens=sum(r["estimated_tokens"] for r in inventory.values()),
                  estimate="ceil(UTF-8 bytes/3) by payload file; excludes manifest and COMPLETED")
    d.write_json(folder/"manifest.json",manifest)
    (folder/"COMPLETED").write_text(src.sha(folder/"manifest.json")+"\n",encoding="utf8")
    verify(folder)
    os.rename(folder,output/uid)
    tmp.rmdir()
    return reports


def evaluate(work,output,keep):
    if not (work/"B3/COMPLETED").is_file():
        raise ValueError("B3 E40 must finish first")
    _,parent,plan=t.settings(work,keep)
    key=d.digest(plan)
    if key!=d.digest(src.read(work/"training_plan.json")):
        raise ValueError("Changed B3 training lineage")
    state=t.verified_progress(work/"B3",key,True)
    contract=dict(work=str(work),train_sha256=key,progress_sha256=src.sha(work/"B3/progress.json"),
                  checkpoints={str(e):state["checkpoints"][str(e)] for e in t.SAVE},
                  official_epochs=list(t.EVAL),primary=10,targets=list(t.TARGETS),reference_pct=list(t.REFERENCE),
                  reference_name="UCFace Table I, fine-tuned AdaFace",gallery="normalized identity mean",
                  use_compression=False,use_direction_removal=False,fixed_calibration=False,selection_on_test=False,
                  fp_ties="next float64 above first rejected score",conditional_bootstrap=DRAWS,
                  evaluation_code_sha256=src.sha(__file__),guide_sha256=src.sha(GUIDE),
                  benchmark_sha256=src.sha(benchmark.__file__),keep_raw_results=keep)
    uid="b3-full-"+d.digest(contract)[:20]
    folder=output/uid
    if not folder.exists():
        d.set_seed(src.SEED)
        net=d.clean.make_model("finetune",plan["recipe"],parent)
        reports={e:infer(work,net,state,key,e,contract) for e in t.EVAL}
        package(output,uid,work,plan,contract,reports,state)
    result=verify(folder)
    receipt=archive(folder)
    if not keep:
        for epoch in t.EVAL:
            path=score_file(work,epoch)
            if path.is_file():
                if src.sha(path)!=result["score_receipts"][str(epoch)]["sha256"]:
                    raise ValueError("Unexpected scratch score file")
                path.unlink()
    d.bind_json(work/"OFFICIAL_COMPLETED.json",receipt)
    src.log(f"Official B3 verified, {receipt}")

