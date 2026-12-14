"""Version 2. Read-only replay of the six development checkpoints at four FPIR targets."""
import argparse
import math
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from . import survface_adaface_head_eval as old
from . import survface_adaface_head_lr as h
from . import survface_adaface_head_metrics as m
from . import survface_clean_v3_controls as d
from . import survface_recipe_evaluation as ev
from .checkpoint_manager import compute_sha256, load_checkpoint
from .shared_storage import artifact_lock
from .survface_recipe_inputs import DEG, ROOT, require_hash

PREVIOUS = h.OUTPUT/"ada-head-c3c167cf324fb336efe6"
PREVIOUS_SHA = "24d0a93c4873ae44bb037220283231b4deb6fe786a3cb8b07a74758660f5dab7"
OUTPUT = h.OUTPUT.with_name("survface_adaface_head_lr_v2")
GUIDE = Path(__file__).with_name("survface_adaface_four_fpir_GUIDE.md")
KEEP_RAW_RESULTS = False
TARGETS = (.20, .10, .05, .01)
A, B = "matched_fp", "global_safe"
FILES = {"metrics.csv":48, "A_matched_fp.csv":24, "B_fixed.csv":24, "fixed_boundaries.csv":24,
         "paired.csv":72, "sensitivity.csv":36, "replay_checks.csv":38,
         "concentration.csv":6, "checkpoint_health.csv":6, "training.csv":80}
ORDER = ["summary.md","HOW_TO_READ.md","A_matched_fp.csv","B_fixed.csv","paired.csv","sensitivity.csv",
         "fixed_boundaries.csv","replay_checks.csv","metrics.csv","concentration.csv","checkpoint_health.csv",
         "training.csv","development_byte_audit.json","source_training_plan.json","evaluation_plan.json"]


def verified_prior():
    require_hash(PREVIOUS/"manifest.json",PREVIOUS_SHA)
    prior = old.verify(PREVIOUS)
    plan = d.read_json(h.WORK/"plan.json")
    prefix = prior["contract"]
    if (d.digest(plan)!=prefix["plan_sha256"] or plan!=d.read_json(PREVIOUS/"plan.json")
            or prior["raw_vectors"] or prior["keep_raw_results"] or prior["raw_individual_scores_saved"]
            or tuple(plan["targets"])!=TARGETS[1:] or tuple(plan["milestones"])!=h.EPOCHS
            or (prefix["registered_seed"],prefix["unknown_seed"],prefix["draws"])!=(d.SEED,d.SEED+1,m.DRAWS)):
        raise ValueError("Prior identity, retention, or bootstrap settings changed")
    require_hash(old.__file__,prefix["evaluator_sha256"])
    require_hash(m.__file__,prefix["metrics_sha256"])
    require_hash(h.REFERENCE/"manifest.json",h.REFERENCE_SHA)
    ev.verify(h.REFERENCE)
    require_hash(ROOT/"inputs/manifest.json",h.INPUT_SHA)
    receipt = d.read_json(h.WORK/"EVALUATION_COMPLETED.json")
    if Path(receipt["bundle"])!=PREVIOUS or receipt["manifest_sha256"]!=PREVIOUS_SHA:
        raise ValueError("Unexpected v1 training receipt")
    require_hash(PREVIOUS.with_suffix(".zip"),receipt["archive_sha256"])
    return plan,prefix


def preflight(keep):
    plan,prefix = verified_prior()
    source,train,dev,desc = h.t.cohort()
    if (d.digest(plan)!=d.digest(h.contract(desc,False)) or d.digest(train)!=plan["train_sha256"]
            or d.digest([train,dev])!=plan["cohort"]["cohort_sha256"]):
        raise ValueError("Training contract or development cohort changed")
    entries,_,_,lineage = old.inventory(h.WORK,plan)
    if lineage!=prefix["lineage"] or set(entries)!=set(m.POINTS):
        raise ValueError("Six original checkpoints required")
    evaluation = dict(schema="adaface-four-fpir-dev-v2",source_bundle=str(PREVIOUS),
        source_manifest_sha256=PREVIOUS_SHA,training_plan_sha256=prefix["plan_sha256"],
        prior_b3_e10=str(h.REFERENCE),prior_b3_manifest_sha256=h.REFERENCE_SHA,
        checkpoints=lineage,seed=plan["seed"],cohort=desc,dev_order_sha256=d.digest(dev),
        target_fpir=list(TARGETS),fp_budgets=[math.floor(1024*t) for t in TARGETS],
        raw_cosine=True,compression=False,direction_removal=False,rank=20,
        a="largest common FP count <= floor(1024 * target), never split ties",
        b="freeze max(fit boundary, safety boundary) before scoring the audit cohort",
        holdouts=["dev_threshold_fit","dev_safety","dev_unknown_eval"],runtime=d.use_cuda(),
        reuse="unchanged weights, split and pixel preprocessing. Recompute embeddings and scores.",
        reused_individual_scores=False,training_performed=False,official_images_opened=False,
        fbcc_images_opened=False,keep_raw_results=keep,individual_scores_saved=False,
        bootstrap=dict(draws=prefix["draws"],registered=prefix["registered_seed"],unknown=prefix["unknown_seed"]),
        evaluator_sha256=compute_sha256(__file__),guide_sha256=compute_sha256(GUIDE),
        prior_evaluator_sha256=prefix["evaluator_sha256"],metrics_sha256=prefix["metrics_sha256"])
    return evaluation,source,dev,entries


def freeze(vectors,dev):
    """Only gallery, threshold fit and safety embeddings enter this pass."""
    role,ids = (np.asarray([r[j] for r in dev]) for j in (0,1))
    selected = np.isin(role,["gallery","dev_threshold_fit","dev_safety"])
    # Preserve the original GEMM shape. Shorter float32 matrices can change
    # rounding at the acceptance boundary. No held-out values enter this pass.
    masked = np.zeros_like(vectors)
    masked[selected] = vectors[selected]
    roles = np.where(selected,role,"unused")
    q = roles[roles!="gallery"]
    best,_,_ = d.template_scores(masked,roles,ids)
    fit,safety = (best[q==name].astype(np.float64) for name in ("dev_threshold_fit","dev_safety"))
    if (len(fit),len(safety))!=(1024,1024) or not np.isfinite(best).all():
        raise ValueError("Incomplete independent calibration")
    cuts = {}
    for target in TARGETS:
        x,y = d.cosine_bound(fit,target),d.cosine_bound(safety,target)
        tau = max(x,y)
        cuts[target] = dict(target=target,fit_n=len(fit),safety_n=len(safety),fit_cut=x,safety_cut=y,
                            threshold=tau,fit_fp=int((fit>=tau).sum()),safety_fp=int((safety>=tau).sum()))
    return cuts,fit,safety


def score_one(vectors,dev):
    cuts,fit,safety = freeze(vectors,dev)
    before = d.digest(list(cuts.values()))
    scores,concentration = m.extract_scores(vectors,dev)
    if not np.array_equal(scores["fit"],fit) or not np.array_equal(scores["safety"],safety):
        raise ValueError("Calibration-only scores differ from the full-gallery scoring pass")
    if d.digest(list(cuts.values()))!=before:
        raise ValueError("A frozen threshold changed")
    return scores,cuts,concentration


def replay(uid,plan,source,dev,entries,output):
    d.set_seed(plan["seed"])
    pixels = d.prepare_geometry(source,dev,None,"resize_only",False,"four_fpir_dev")
    parent = d.frozen_parent()
    model = d.clean.make_model("finetune",h.recipe("B3"),parent)
    scores,cuts,concentration,health,raw = {},{},[],[],[]
    for a,n in m.POINTS:
        item = entries[a,n]
        require_hash(Path(item["file"]),item["sha256"])
        z = load_checkpoint(item["file"])
        if (z["epoch"],z["plan_sha256"])!=(n,item["embedded_plan"]):
            raise ValueError("Checkpoint epoch or plan mismatch")
        model.load_state_dict(z["model"],strict=True)
        health.append(old.health(a,n,z,int(parent["bn.num_batches_tracked"])))
        del z
        h.log(f"{a} E{n} development inference only, raw 1024-D cosine")
        vectors = d.extract(model.backbone,pixels)
        scores[a,n],cuts[a,n],item = score_one(vectors,dev)
        concentration.append(dict(arm=a,epoch=n,**item))
        if plan["keep_raw_results"]:
            raw.append(old.raw_output(output,uid,a,n,vectors))
        del vectors
    old.check_health(health)
    return scores,cuts,concentration,health,raw


def fixed_row(scores,t,cut,reg,unknown):
    tau = cut["threshold"]
    if t!=cut["target"] or tau!=max(cut["fit_cut"],cut["safety_cut"]):
        raise ValueError("Unexpected frozen threshold")
    ranked = scores["ranks"]<=20
    hits = ranked & (scores["genuine"]>=tau)
    errors = scores["negative"]>=tau
    lo,hi = m.interval(m.resampled(hits,reg))
    flo,fhi = m.interval(m.resampled(errors,unknown))
    row = dict(policy=B,target=t,budget=math.floor(len(errors)*t),threshold=tau,
               registered=len(hits),non_mated=len(errors),tp=int(hits.sum()),fp=int(errors.sum()),
               tpir=float(hits.mean()),realized_fpir=float(errors.mean()),target_met=bool(errors.mean()<=t),
               tpir_ci_low=lo,tpir_ci_high=hi,fpir_ci_low=flo,fpir_ci_high=fhi,
               fit_fpir=cut["fit_fp"]/cut["fit_n"],safety_fpir=cut["safety_fp"]/cut["safety_n"],
               rank1=int((scores["ranks"]==1).sum()),top20=int(ranked.sum()),rank_fail=int((~ranked).sum()),
               threshold_fail=int((ranked&~hits).sum()))
    return row,hits,errors


def matrix(scores,cuts,dev):
    if set(scores)!=set(m.POINTS) or set(cuts)!=set(m.POINTS):
        raise ValueError("Missing development checkpoints")
    reg,unknown = m.id_bootstrap(dev)
    shared = m.shared_budgets([scores[k]["negative"] for k in m.POINTS],TARGETS)
    metrics,paired,all_cuts = [],[],[]
    for policy in (A,B):
        for t in TARGETS:
            group = {}
            for k in m.POINTS:
                a,e = k
                if policy==A:
                    row,hits,fp = m.measured(scores[k],policy,t,shared[t],reg,unknown)
                else:
                    row,hits,fp = fixed_row(scores[k],t,cuts[k][t],reg,unknown)
                    all_cuts.append(dict(arm=a,epoch=e,**cuts[k][t]))
                # Check the strict genuine-score rule and the number of accepted negatives.
                observed = scores[k]
                if (row["tp"]+row["rank_fail"]+row["threshold_fail"]!=1536 or len(fp)!=1024
                        or not np.array_equal(hits,(observed["ranks"]<=20)&(observed["genuine"]>=row["threshold"]))):
                    raise ValueError("Genuine score or rank discrepancy")
                if policy==A:
                    ordered = np.sort(observed["negative"])[::-1]
                    if row["threshold"]!=np.nextafter(ordered[shared[t]],np.inf):
                        raise ValueError("Tied scores were not respected")
                elif row["fit_fpir"]>t or row["safety_fpir"]>t:
                    raise ValueError("Frozen boundary exceeded a calibration budget")
                group[k] = row,hits,fp
                metrics.append(dict(arm=a,epoch=e,**row))
            for ref,cand in m.contrasts():
                r,h0,f0 = group[ref]
                c,h1,f1 = group[cand]
                changes = m.g.compare(h0,h1,reg)
                rates = m.g.compare(f0,f1,unknown) if policy==B else {}
                paired.append(dict(reference=ref[0],reference_epoch=ref[1],candidate=cand[0],candidate_epoch=cand[1],
                    policy=policy,target=t,ref_tp=r["tp"],candidate_tp=c["tp"],ref_fp=r["fp"],candidate_fp=c["fp"],
                    **changes,fp_delta_pp=100*(c["realized_fpir"]-r["realized_fpir"]),
                    fp_ci_low_pp=rates.get("ci_low_pp"),fp_ci_high_pp=rates.get("ci_high_pp")))
    return metrics,paired,all_cuts


def sensitivity(scores,dev):
    """Same resampling streams as v1, now including a 204-FP limit."""
    reg,unknown = m.id_bootstrap(dev)
    draws = len(reg[0])
    caps = [math.floor(p*1024) for p in TARGETS]
    actual = np.empty((draws,len(caps)),int)
    samples = {k:np.empty((draws,len(caps))) for k in m.POINTS}
    for start in range(0,draws,128):
        part = slice(start,start+128)
        u = unknown[0][part][:,unknown[1]]
        r = reg[0][part][:,reg[1]]
        cuts = {k:m.attainable_cuts(scores[k]["negative"],u,max(caps)) for k in m.POINTS}
        common = np.logical_and.reduce([np.isfinite(g) for g in cuts.values()])
        for j,limit in enumerate(caps):
            count = limit-np.argmax(common[:,limit::-1],axis=1)
            actual[part,j] = count
            for k,grid in cuts.items():
                tau = grid[np.arange(len(count)),count,None]
                s = scores[k]
                if not np.array_equal(((s["negative"]>=tau)*u).sum(axis=1),count):
                    raise ValueError("Joint resampling FP mismatch")
                hit = (s["ranks"]<=20)&(s["genuine"]>=tau)
                samples[k][part,j] = (hit*r).sum(axis=1)/reg[2][part]
    table = []
    for a,b in m.contrasts():
        for j,p in enumerate(TARGETS):
            low,high = m.interval(100*(samples[b][:,j]-samples[a][:,j]))
            table.append(dict(reference=a[0],reference_epoch=a[1],candidate=b[0],candidate_epoch=b[1],
                              target=p,draws=draws,nominal_budget=caps[j],min_common_fp=int(actual[:,j].min()),
                              median_common_fp=float(np.median(actual[:,j])),
                              full_budget_fraction=float((actual[:,j]==caps[j]).mean()),
                              joint_low_pp=low,joint_high_pp=high))
    return table


def exact_replay(tables):
    checks = []
    for name in ("metrics.csv","paired.csv","sensitivity.csv","concentration.csv","checkpoint_health.csv","training.csv"):
        saved = old.csv_rows(PREVIOUS/name)
        current = [{k:("" if v is None else str(v)) for k,v in r.items()} for r in tables[name]
                   if float(r.get("target",.10))!=.20]
        if len(saved)!=len(current):
            raise ValueError(f"Row count changed in {name}")
        for x,y in zip(saved,current,strict=True):
            if x!=y:
                raise ValueError(f"Replay differs in {name} for {x.get('arm')}, {x.get('epoch')}, "
                                 f"{x.get('target')}: {[k for k in x if x[k]!=y.get(k)]}")
            if name=="metrics.csv":
                checks.append(dict(source=PREVIOUS.name,arm=x["arm"],epoch=x["epoch"],target=x["target"],
                                   policy=x["policy"],tp=x["tp"],fp=x["fp"],threshold=x["threshold"],
                                   fields_compared=len(x),match=True))
    prior = [row for row in old.csv_rows(h.REFERENCE/"metrics.csv") if row["arm"]==DEG
             and row["epoch"]=="10" and row["variant"]=="raw" and float(row["target"])==.2]
    if len(prior)!=2:
        raise ValueError("Expected two historical B3 E10 operating points at 20%")
    for old_row in prior:
        policy = A if old_row["policy"]=="dev_roc" else B
        new = next(r for r in tables["metrics.csv"] if r["arm"]=="B3" and r["epoch"]==10
                   and r["target"]==.2 and r["policy"]==policy)
        keys = ("tp","fp","registered","non_mated","rank1","top20","rank_fail","threshold_fail",
                "threshold","tpir","realized_fpir","fit_fpir","safety_fpir","target_met")
        if any(("" if new[k] is None else str(new[k]))!=old_row[k] for k in keys):
            raise ValueError("Historical B3 E10 at 20% differs")
        checks.append(dict(source=h.REFERENCE.name,arm="B3",epoch=10,target=.2,policy=policy,
                           tp=new["tp"],fp=new["fp"],threshold=new["threshold"],fields_compared=len(keys),match=True))
    return checks


def summary(uid,metrics):
    lines = ["# SurvFace AdaFace 개발 평가 · 네 FPIR 지점","",f"결과 ID {uid}","",
             "비압축·방향 제거 없는 TPIR@20이다. 각 칸은 TPIR@20(%) / 실측 FPIR(%)와 정답·오탐 수다.",
             "등록 1,536장과 미등록 평가 1,024장이 분모다. 표의 열은 목표 FPIR이다.",""]
    for policy,title in ((A,"A. 평가 집단에서 같은 오탐 건수로 맞춘 ROC"),(B,"B. 독립 적합·안전 집단에서 고정한 경계")):
        lines.extend([f"## {title}","","| 모델 | Epoch | 20% | 10% | 5% | 1% |","|---|---:|---:|---:|---:|---:|"])
        for arm,epoch in m.POINTS:
            data = {x["target"]:x for x in metrics if (x["arm"],x["epoch"],x["policy"])==(arm,epoch,policy)}
            cells = [f"{r['tpir']*100:.2f} / {r['realized_fpir']*100:.2f} ({r['tp']}·{r['fp']})" for r in (data[t] for t in TARGETS)]
            lines.append(f"| {arm} | {epoch} | "+" | ".join(cells)+" |")
        lines.append("")
    lines.extend(["A는 평가용 진단 경계다. B의 경계는 평가 결과로 조정하지 않았다.",
                  "기존 36개 지점과 과거 B3 E10의 20% 두 행을 대조했다. 새 훈련 없이 원 모델에서 재추론했다.",
                  "수치의 단위, 불확실성, 데이터 분할과 재현 안내는 HOW_TO_READ.md를 참고한다.",""])
    return "\n".join(lines)


def verify(folder):
    manifest = ev.verify(folder)
    plan = d.read_json(folder/"evaluation_plan.json")
    if ("ada-four-"+d.digest(plan)[:20]!=folder.name or set(manifest["files"])!=set(ORDER)
            or manifest["counts"]!=FILES or manifest["planned"]!=48 or manifest["completed"]!=48
            or plan["source_manifest_sha256"]!=PREVIOUS_SHA or plan["target_fpir"]!=list(TARGETS)):
        raise ValueError("Incomplete four-target study")
    tables = {name:old.csv_rows(folder/name) for name in FILES}
    if any(len(tables[n])!=count for n,count in FILES.items()):
        raise ValueError("Output count mismatch")
    rows = tables["metrics.csv"]
    for policy,filename in ((A,"A_matched_fp.csv"),(B,"B_fixed.csv")):
        part = [row for row in rows if row["policy"]==policy]
        if part!=tables[filename] or {(x["arm"],int(x["epoch"]),float(x["target"])) for x in part}!={
                (*k,t) for k in m.POINTS for t in TARGETS}:
            raise ValueError("Operating point matrix is incomplete")
    fixed = {(r["arm"],r["epoch"],r["target"]):r for r in tables["fixed_boundaries.csv"]}
    for r in rows:
        tp,fp,t = int(r["tp"]),int(r["fp"]),float(r["target"])
        if (tp+int(r["rank_fail"])+int(r["threshold_fail"])!=1536 or int(r["registered"])!=1536
                or int(r["non_mated"])!=1024 or tp/1536!=float(r["tpir"]) or fp/1024!=float(r["realized_fpir"])
                or str(fp/1024<=t)!=r["target_met"] or int(r["budget"])!=math.floor(t*1024)):
            raise ValueError("TPIR or FPIR reconciliation failed")
        if r["policy"]==B:
            c = fixed[r["arm"],r["epoch"],r["target"]]
            if (c["threshold"]!=r["threshold"] or float(r["threshold"])!=max(float(c["fit_cut"]),float(c["safety_cut"]))
                    or int(c["fit_fp"])/int(c["fit_n"])!=float(r["fit_fpir"])
                    or int(c["safety_fp"])/int(c["safety_n"])!=float(r["safety_fpir"])):
                raise ValueError("Fixed threshold integrity failure")
    for t in TARGETS:
        counts = {int(x["fp"]) for x in tables["A_matched_fp.csv"] if float(x["target"])==t}
        if len(counts)!=1 or max(counts)>math.floor(1024*t):
            raise ValueError("Unmatched A budget")
    if any(row["match"]!="True" for row in tables["replay_checks.csv"]):
        raise ValueError("Historical replay not verified")
    return manifest


def publish(out,keep):
    plan,source,dev,entries = preflight(keep)
    uid = "ada-four-"+d.digest(plan)[:20]
    folder = out/uid
    if folder.exists():
        verify(folder)
        return folder
    out.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(out).free<(220 if keep else 16)*2**20:
        raise OSError("Insufficient space")
    scores,cuts,stats,health,raw = replay(uid,plan,source,dev,entries,out)
    h.log("Measuring 24 matched ROC and 24 frozen operating points")
    metrics,paired,frozen = matrix(scores,cuts,dev)
    tables = {"metrics.csv":metrics,"A_matched_fp.csv":[r for r in metrics if r["policy"]==A],
              "B_fixed.csv":[r for r in metrics if r["policy"]==B],"fixed_boundaries.csv":frozen,
              "paired.csv":paired,"sensitivity.csv":sensitivity(scores,dev),"concentration.csv":stats,
              "checkpoint_health.csv":health,"training.csv":old.csv_rows(PREVIOUS/"training.csv")}
    tables["replay_checks.csv"] = exact_replay(tables)
    h.log("All 36 prior rows, 54 paired comparisons, 27 sensitivity rows and both historical 20% rows reproduced")
    staging = Path(tempfile.mkdtemp(prefix=".staging-",dir=out))
    tmp = staging/uid
    tmp.mkdir()
    for name,data in tables.items():
        ev.write_table(tmp/name,data)
    shutil.copyfile(GUIDE,tmp/"HOW_TO_READ.md")
    shutil.copyfile(PREVIOUS/"plan.json",tmp/"source_training_plan.json")
    shutil.copyfile(PREVIOUS/"development_byte_audit.json",tmp/"development_byte_audit.json")
    (tmp/"summary.md").write_text(summary(uid,metrics),encoding="utf-8")
    d.write_json(tmp/"evaluation_plan.json",plan)
    inventory = {f.name:dict(sha256=compute_sha256(f),bytes=f.stat().st_size,estimated_tokens=(f.stat().st_size+2)//3)
                 for f in tmp.iterdir()}
    manifest = dict(status="completed",run_uid=uid,schema=plan["schema"],created_kst=h.now(),
                    source_id=PREVIOUS.name,source_manifest_sha256=PREVIOUS_SHA,planned=48,completed=48,
                    missing=[],counts=FILES,keep_raw_results=keep,raw_vectors=raw,individual_scores_saved=False,
                    recomputed="six original checkpoints and same development image list, embeddings and scores regenerated",
                    reused="training history, split, original checkpoint states, calibration rules, bootstrap seeds",
                    files=inventory,recommended_upload_order=ORDER,summary_file_count=len(inventory),
                    summary_bytes=sum(r["bytes"] for r in inventory.values()),
                    estimated_tokens=sum(r["estimated_tokens"] for r in inventory.values()),
                    estimate="ceil(UTF-8 bytes/3), payload files only")
    d.write_json(tmp/"manifest.json",manifest)
    (tmp/"COMPLETED").write_text(compute_sha256(tmp/"manifest.json")+"\n",encoding="utf-8")
    verify(tmp)
    os.rename(tmp,folder)
    staging.rmdir()
    verify(folder)
    return folder


def archive(folder):
    verify(folder)
    path = folder.with_suffix(".zip")
    if not path.exists():
        tmp = path.with_suffix(".partial")
        with zipfile.ZipFile(tmp,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for f in sorted(folder.iterdir()):
                z.write(f,f.name)
        os.rename(tmp,path)
    with zipfile.ZipFile(path) as z:
        if (z.testzip() is not None or sorted(z.namelist())!=sorted(f.name for f in folder.iterdir())
                or any(z.read(f.name)!=f.read_bytes() for f in folder.iterdir())):
            raise ValueError("Invalid summary ZIP")
        size = sum(x.file_size for x in z.infolist())
    return dict(bundle=str(folder),manifest_sha256=compute_sha256(folder/"manifest.json"),archive=str(path),
                archive_sha256=compute_sha256(path),archive_bytes=path.stat().st_size,
                expanded_bytes=size,estimated_tokens=(size+2)//3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--keep-raw-results",action="store_true",default=KEEP_RAW_RESULTS)
    args = parser.parse_args()
    d.cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with artifact_lock(h.WORK):
        h.log(f"Development only, PID={os.getpid()} runtime={d.use_cuda()}")
        folder = publish(args.output,args.keep_raw_results)
        receipt = archive(folder)
        d.bind_json(folder.with_suffix(".receipt.json"),receipt)
        h.log(f"Verified {receipt}")


if __name__=="__main__":
    main()

