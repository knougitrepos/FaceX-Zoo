"""Matched development ROC and fixed-threshold diagnostics for the AdaFace controls."""
import csv
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

from . import survface_clean_v3_controls as d
from . import survface_clean_v3_promotion as g
from . import survface_recipe_timing as t
from .checkpoint_manager import compute_sha256, load_checkpoint
from .shared_storage import artifact_lock
from .survface_recipe_inputs import BASE, DEG, ROOT, require_hash

OUTPUT = Path("F:/ronbun_results/facex_workflow/derived/survface_recipe_timing_v1")
EPOCHS = {BASE:d.MILESTONES, DEG:d.EARLY, t.C:d.MILESTONES, t.EARLY:(4,5,10), t.LATE:(4,5,10)}
GUIDE = Path(__file__).with_name("survface_recipe_timing_GUIDE.md")


def diagnostic(scores, genuine, ranks, target):
    scores = scores.astype(np.float64)
    threshold = d.cosine_bound(scores,target)
    hits = (ranks<=20) & (genuine>=threshold)
    fp = int((scores>=threshold).sum())
    if fp > int(len(scores)*target):
        raise ValueError("ROC false-positive budget exceeded")
    return dict(threshold=threshold,tp=int(hits.sum()),fp=fp,tpir=float(hits.mean()),
                realized_fpir=fp/len(scores),threshold_fail=int(((ranks<=20)&~hits).sum())), hits


def evaluate(vectors, rows):
    fixed, fixed_hits = d.evaluate_development(vectors,rows)
    roles,ids = (np.array([r[k] for r in rows]) for k in (0,1))
    query = roles[roles!="gallery"]
    ref = d.DEV_UNKNOWN_ROLES[0]
    audit = query==d.DEV_UNKNOWN_ROLES[-1]
    best,genuine,ranks = d.template_scores(vectors,roles,ids)
    axis,_ = d.choose_direction(vectors[roles==ref], best[query==ref])
    results,hits = [],{}
    for variant in d.VARIANTS:
        if variant=="auto_gate" and axis is not None:
            best,genuine,ranks = d.template_scores(d.apply_direction(vectors,axis),roles,ids)
        for item in (row for row in fixed if row["variant"]==variant):
            target = item["target"]
            roc, successes = diagnostic(best[audit],genuine,ranks,target)
            # ROC is descriptive. Its threshold is never transferred to another cohort.
            for policy in ("global_safe","dev_roc"):
                record = dict(item,policy=policy)
                if policy=="dev_roc":
                    record.update(roc,fit_fpir=None,safety_fpir=None)
                record["target_met"] = record["fp"]/record["non_mated"] <= target
                if (record["rank_fail"]+record["threshold_fail"]+record["tp"]!=record["registered"]
                        or record["registered"]!=1536 or record["non_mated"]!=1024):
                    raise ValueError("Unexpected identification counts")
                results.append(record)
                if target==.10:
                    hits[policy,variant] = successes if policy=="dev_roc" else np.array(fixed_hits[variant],bool)
    return results,hits


def paired(hits,ids):
    boot = g.bootstrap_weights(ids)
    contrasts = [(BASE,t.C,e) for e in d.MILESTONES]
    contrasts += [(arm1,arm2,e) for e in (4,5,10) for arm1,arm2 in (
        (BASE,t.EARLY),(BASE,t.LATE),(BASE,DEG),(t.EARLY,DEG),(t.LATE,DEG),(t.EARLY,t.LATE))]
    result = []
    for policy in ("global_safe","dev_roc"):
        for variant in d.VARIANTS:
            for ref,candidate,epoch in contrasts:
                a = hits[ref,epoch,policy,variant]
                b = hits[candidate,epoch,policy,variant]
                result.append(dict(policy=policy,variant=variant,epoch=epoch,target=.10,
                                   reference=ref,candidate=candidate,**g.compare(a,b,boot)))
            # Factorial interaction in percentage points, not a binary win/loss comparison.
            weights,labels,denominator = boot
            for epoch in (4,5,10):
                both,early,late,neither = [hits[k,epoch,policy,variant].astype(int)
                                           for k in (DEG,t.EARLY,t.LATE,BASE)]
                delta = both-early-late+neither
                by_person = np.bincount(labels,weights=delta,minlength=weights.shape[1])
                low,high = np.quantile(100*(weights@by_person)/denominator,[.025,.975])
                result.append(dict(policy=policy,variant=variant,epoch=epoch,target=.10,
                                   reference="late_minus_neither",candidate="both_minus_early",
                                   gained=None,lost=None,delta_pp=100*delta.mean(),ci_low_pp=low,ci_high_pp=high))
    return result


def state_for(arm):
    folder = ROOT/("inputs" if arm in (BASE,DEG) else "training")/arm
    state = g.read_arm(folder)
    plan = d.read_json(folder/"plan.json")
    if (state["plan_sha256"]!=d.digest(plan) or len(state["epochs"])!=EPOCHS[arm][-1]
            or not all(x["finite"] and x["output_bias_zero"] for x in state["epochs"])):
        raise ValueError(f"Invalid source state for {arm}")
    if arm in t.SCHEDULE and (plan["schedule"]!=t.SCHEDULE[arm]
            or plan["run_plan_sha256"]!=d.digest(d.read_json(ROOT/"plan.json"))):
        raise ValueError("Training plan changed")
    return folder,state


def validate_replay(state,epoch,results,hits):
    saved = state["epochs"][epoch-1]
    expected = {(x["variant"],x["target"]):x for x in saved["development"]}
    for row in results:
        if row["policy"]=="global_safe":
            source = expected[row["variant"],row["target"]]
            if any(row[k]!=source[k] for k in ("tp","fp","rank_fail","threshold_fail","transformed")):
                raise ValueError(f"Control replay disagrees at epoch {epoch}, {row['variant']}, {row['target']}")
    for v in d.VARIANTS:
        if not np.array_equal(hits["global_safe",v],saved["paired_hits"][v]):
            raise ValueError("Control replay changed query-aligned hit flags")


def write_table(path,rows):
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with path.open(encoding="utf-8",newline="") as stream:
        parsed = list(csv.DictReader(stream))
    if parsed!=[{k:"" if v is None else str(v) for k,v in row.items()} for row in rows]:
        raise ValueError(f"CSV round-trip failed for {path}")


def verify(out):
    require_hash(out/"manifest.json",(out/"COMPLETED").read_text().strip())
    m = d.read_json(out/"manifest.json")
    if (m["status"]!="completed" or m["run_uid"]!=out.name or
            {p.name for p in out.iterdir()}!=set(m["files"])|{"COMPLETED","manifest.json"}):
        raise ValueError("Unsealed evaluation")
    for name,meta in m["files"].items():
        require_hash(out/name,meta["sha256"])
    return m


def publish(plan):
    source,train,dev,desc = t.cohort()
    require_hash(t.__file__,plan["training_source_sha256"])
    require_hash(t.source_files.__file__,plan["input_source_sha256"])
    require_hash(ROOT/"inputs/manifest.json",plan["input_sha256"])
    if d.use_cuda()!=plan["runtime"] or desc["cohort_sha256"]!=plan["cohort"]["cohort_sha256"]:
        raise ValueError("Evaluation runtime or cohort differs")
    inventories = {a:state_for(a) for a in EPOCHS}
    lineage = {}
    for arm,(folder,state) in inventories.items():
        available = {}
        for epoch in EPOCHS[arm]:
            info = state["checkpoints"][str(epoch)]
            require_hash(folder/info["file"],info["sha256"])
            available[epoch] = info["sha256"]
        lineage[arm] = dict(folder=str(folder),progress_sha256=compute_sha256(folder/"progress.json"),
                            plan_sha256=state["plan_sha256"],checkpoints=available)
    keep = plan["keep_raw_results"]
    contract = dict(training=plan,checkpoints=lineage,evaluation_sha256=compute_sha256(__file__),
                    promotion_helpers_sha256=compute_sha256(g.__file__),guide_sha256=compute_sha256(GUIDE),
                    training_dir=str(ROOT),raw_retained=keep,bootstrap=d.GATE["bootstrap_draws"])
    uid = "timing-"+d.digest(contract)[:20]
    out = OUTPUT/uid
    if out.exists():
        verify(out)
        return out
    OUTPUT.mkdir(parents=True,exist_ok=True)
    pixels = d.prepare_geometry(source,dev,None,"resize_only",False,"timing_dev")
    net = d.clean.make_model("finetune",t.recipe(t.C),d.frozen_parent())
    records,history,all_hits = [],[],{}
    for arm,(folder,state) in inventories.items():
        for row in state["epochs"]:
            epoch = row["epoch"]
            is_prefix = arm in t.BRANCH and epoch<=3
            history.append(dict(arm=arm,epoch=epoch,inherited_from=t.BRANCH[arm] if is_prefix else "",
                          degraded=arm==DEG or (arm in t.SCHEDULE and epoch in t.SCHEDULE[arm]["degradation_epochs"]),
                          loss=row["loss"],finite=row["finite"],seconds=row["seconds"],
                          head_lr=row["lrs"][0],bn_lr=row["lrs"][1],feature_lr=row["lrs"][2],
                          feature_frozen=row["feature_frozen"],output_bias_zero=row["output_bias_zero"],
                          **{k:row.get(k) for k in ("bn2d_layers","bn2d_training","bn2d_requires_grad",
                             "bn2d_start_min","bn2d_start_max","bn2d_end_min","bn2d_end_max","output_bn_start",
                             "output_bn_end","images","batches")}))
        for epoch in EPOCHS[arm]:
            print(f"Development replay {arm} {epoch}",flush=True)
            payload = load_checkpoint(str(folder/state["checkpoints"][str(epoch)]["file"]))
            if payload["plan_sha256"]!=state["plan_sha256"] or payload["epoch"]!=epoch:
                raise ValueError("Checkpoint epoch/plan mismatch")
            net.load_state_dict(payload["model"],strict=True)
            del payload
            vectors = d.extract(net.backbone,pixels)
            results,hits = evaluate(vectors,dev)
            if arm in (BASE,DEG):
                validate_replay(state,epoch,results,hits)
            if keep:
                raw = ROOT/"raw"/arm
                raw.mkdir(parents=True,exist_ok=True)
                np.save(raw/f"epoch_{epoch:02d}_vectors.npy",vectors,allow_pickle=False)
            records.extend(dict(arm=arm,epoch=epoch,**r) for r in results)
            all_hits.update({(arm,epoch,*key):value for key,value in hits.items()})
    paired_rows = paired(all_hits,[row[1] for row in dev if row[0]=="probe"])
    if (len(records),len(paired_rows),len(history))!=(400,112,110):
        raise ValueError("Incomplete evaluation matrix")
    work = Path(mkdtemp(prefix=".publish-",dir=OUTPUT))
    write_table(work/"metrics.csv",records)
    write_table(work/"paired_at_10.csv",paired_rows)
    write_table(work/"training.csv",history)
    shutil.copyfile(GUIDE,work/"HOW_TO_READ.md")
    shutil.copyfile(ROOT/"inputs/development_byte_audit.json",work/"development_byte_audit.json")
    for arm,(folder,_) in inventories.items():
        shutil.copyfile(folder/"plan.json",work/f"plan_{arm}.json")
    files = {p.name:dict(sha256=compute_sha256(p),bytes=p.stat().st_size,estimated_tokens=(p.stat().st_size+2)//3)
             for p in work.iterdir()}
    priority = ["HOW_TO_READ.md","metrics.csv","paired_at_10.csv","training.csv"]
    d.write_json(work/"manifest.json",dict(run_uid=uid,status="completed",contract=contract,
                 counts=dict(checkpoints=25,metrics=len(records),contrasts=len(paired_rows),training=len(history)),
                 keep_raw_results=keep,files=files,recommended_upload_order=priority+sorted(set(files)-set(priority))))
    (work/"COMPLETED").write_text(compute_sha256(work/"manifest.json")+"\n",encoding="utf-8")
    os.rename(work,out)
    verify(out)
    return out


def main():
    torch.set_num_threads(2)
    d.cv2.setNumThreads(1)
    with artifact_lock(ROOT/"evaluation"):
        plan = d.read_json(ROOT/"plan.json")
        receipt = ROOT/"EVALUATION_COMPLETED.json"
        if receipt.exists():
            saved = d.read_json(receipt)
            out = Path(saved["bundle"])
            require_hash(out/"manifest.json",saved["manifest_sha256"])
            m = verify(out)
            if d.digest(m["contract"]["training"])!=d.digest(plan):
                raise ValueError("Completed evaluation belongs to a different plan")
        else:
            out = publish(plan)
            d.write_json(receipt,dict(bundle=str(out),manifest_sha256=compute_sha256(out/"manifest.json")))
        # Preserve the fixed source checkpoints and each final training state for repeat inference.
        if not plan["keep_raw_results"]:
            for arm,cfg in t.SCHEDULE.items():
                folder,state = state_for(arm)
                for epoch in EPOCHS[arm]:
                    if epoch!=cfg["stop"]:
                        path = folder/f"epoch_{epoch:02d}.pt"
                        if path.exists():
                            require_hash(path,state["checkpoints"][str(epoch)]["sha256"])
                            path.unlink()
        print(out)


if __name__=="__main__":
    main()
