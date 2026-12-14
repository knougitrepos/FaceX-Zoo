"""Independent AdaFace development tests. Nothing here revises the sealed promotion decision."""
import argparse
import math
import shutil
import time

import cv2
import torch
from torch import nn

from . import survface_clean_v3_controls as d
from . import survface_recipe_inputs as source_files
from .survface_recipe_inputs import ROOT, BASE, DEG, require_hash, verify_inputs
from .checkpoint_manager import compute_sha256
from .shared_storage import artifact_lock

KEEP_RAW_RESULTS = False
C = "C_full_lr001"
EARLY = "degrade_1_3"
LATE = "degrade_4_10"
BRANCH = {EARLY: DEG, LATE: BASE}
SCHEDULE = {
    C: dict(start=1, stop=40, lr=[.001]*3, features_from=1, bn_through=40, degradation_epochs=[]),
    EARLY: dict(start=4, stop=10, lr=[.0002,.0001,.0001], features_from=4, bn_through=3,
                degradation_epochs=[1,2,3]),
    LATE: dict(start=4, stop=10, lr=[.0002,.0001,.0001], features_from=4, bn_through=3,
               degradation_epochs=list(range(4,11))),
}


def recipe(arm):
    schedule = SCHEDULE[arm]
    r = d.arm_settings("adaface",3487,166432,d.ARMS[BASE],schedule["stop"])
    r["head_lr"],r["bn_lr"],r["backbone_lr"] = schedule["lr"]
    r["warmup_epochs"] = schedule["features_from"]-1
    if (r["optimizer"]!="Adam" or r["batch"]!=64 or r["dropout"]!=.6 or r["weight_decay"]!=0
            or list(r["milestones"])!=[10,20,30] or r["gamma"]!=.1
            or r.get("drop_last",False) or r.get("max_grad_norm") is not None):
        raise ValueError("Reference training recipe differs")
    return r


def configure(model, optimizer, arm, epoch):
    """Keep LR, feature freeze and BN affine/running statistics independent."""
    cfg = SCHEDULE[arm]
    model.train()
    groups = optimizer.param_groups
    decay = .1 ** sum(epoch > milestone for milestone in (10,20,30))
    for group,rate in zip(groups,cfg["lr"],strict=True):
        group["lr"] = rate * decay
    for parameter in groups[2]["params"]:
        parameter.requires_grad_(epoch >= cfg["features_from"])
    layers = [m for m in model.backbone.modules() if isinstance(m,nn.BatchNorm2d)]
    for layer in layers:
        layer.train(epoch <= cfg["bn_through"]).requires_grad_(epoch <= cfg["bn_through"])
    output = model.backbone.bn
    if (not layers or output.bias.requires_grad or output.bias.detach().count_nonzero().item()
            or not output.training or not output.weight.requires_grad):
        raise ValueError("Invalid BN state")
    return layers


def counters(layers):
    return [int(x) for x in torch.stack([m.num_batches_tracked for m in layers]).tolist()]


def run_epoch(model, opt, arm, loader, epoch):
    start = time.perf_counter()
    layers = configure(model,opt,arm,epoch)
    before = counters(layers+[model.backbone.bn])
    loader.batch_sampler.set_epoch(epoch,0)
    loss_sum, seen = 0., 0
    for step,(x,y) in enumerate(loader,1):
        opt.zero_grad(set_to_none=True)
        y = y.cuda(non_blocking=True)
        logits, reg = model(x.cuda(non_blocking=True),y)
        loss = nn.functional.cross_entropy(logits,y)
        if reg is not None:
            loss = loss + reg.mean()
        loss.backward()
        norm = nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None],float("inf"))
        value,gradient = torch.stack((loss.detach(),norm.detach())).tolist()
        if not (math.isfinite(value) and math.isfinite(gradient)):
            raise FloatingPointError(f"{arm} epoch {epoch} batch {step}: {value=} {gradient=}")
        opt.step()
        loss_sum += value*len(y)
        seen += len(y)
        if step%500==0:
            print(f"{arm} ep {epoch} batch {step}/{len(loader)} loss {loss_sum/seen:.5f}",flush=True)
    after = counters(layers+[model.backbone.bn])
    bn_active = epoch <= SCHEDULE[arm]["bn_through"]
    feature = epoch >= SCHEDULE[arm]["features_from"]
    if (seen!=len(loader.dataset) or len(layers)!=49 or not all(
            layer.training==bn_active and all(p.requires_grad==bn_active for p in layer.parameters())
            for layer in layers) or not all(p.requires_grad==feature for p in opt.param_groups[2]["params"])
            or any(b-a != (len(loader) if bn_active else 0) for a,b in zip(before[:-1],after[:-1]))
            or after[-1]-before[-1]!=len(loader) or model.backbone.bn.bias.count_nonzero().item()):
        raise ValueError(f"Training contract drifted for {arm} at epoch {epoch}")
    return dict(epoch=epoch,loss=loss_sum/seen,finite=True,seconds=time.perf_counter()-start,
                lrs=[g["lr"] for g in opt.param_groups],feature_frozen=not feature,output_bias_zero=True,
                bn2d_layers=len(layers),bn2d_training=bn_active,bn2d_requires_grad=bn_active,
                bn2d_start_min=min(before[:-1]),bn2d_start_max=max(before[:-1]),
                bn2d_end_min=min(after[:-1]),bn2d_end_max=max(after[:-1]),
                output_bn_start=before[-1],output_bn_end=after[-1],images=seen,batches=len(loader))


def settings(arm, train, parent_plan, keep):
    schedule = SCHEDULE[arm]
    ref = BRANCH.get(arm)
    warm = None
    if ref:
        ref_state = d.read_json(ROOT/"inputs"/ref/"progress.json")
        warm = dict(arm=ref,epoch=3,checkpoint=ref_state["checkpoints"]["3"],
                    source_plan_sha256=ref_state["plan_sha256"])
    return dict(arm=arm,head="adaface",stage="development",parent_sha256=d.PARENT_SHA,
                train_sha256=d.digest(train),run_plan_sha256=d.digest(parent_plan),recipe=recipe(arm),
                schedule=schedule,warmup=warm,keep_raw_results=keep)


def train_one(arm,source,rows,parent,plan,keep):
    stage = settings(arm,rows,plan,keep)
    path = ROOT/"training"/arm
    path.mkdir(parents=True,exist_ok=True)
    d.bind_json(path/"plan.json",stage)
    key = d.digest(stage)
    cfg = stage["schedule"]
    progress = path/"progress.json"
    state = dict(plan_sha256=key,epochs=[],checkpoints={},latest=None)
    if progress.exists():
        state = d.read_json(progress)
        if (state["plan_sha256"]!=key or [e["epoch"] for e in state["epochs"]]!=list(range(1,len(state["epochs"])+1))
                or len(state["epochs"])>cfg["stop"] or any(not e["finite"] for e in state["epochs"])):
            raise ValueError("Interrupted run configuration or epoch sequence changed")
        require_hash(path/state["latest"]["file"],state["latest"]["sha256"])
    marker = path/"COMPLETED"
    if marker.exists():
        require_hash(progress,marker.read_text().strip())
        if len(state["epochs"])!=cfg["stop"]:
            raise ValueError("Truncated completed run")
        return
    d.set_seed(d.SEED)
    model = d.clean.make_model("finetune",stage["recipe"],parent)
    opt = d.clean.optimizer_for(model,"finetune",stage["recipe"])
    if state["epochs"]:
        d.restore_model(model,opt,path,state["latest"],key,len(state["epochs"]))
    elif stage["warmup"]:
        warm = stage["warmup"]
        ref = ROOT/"inputs"/warm["arm"]
        d.restore_model(model,opt,ref,warm["checkpoint"],warm["source_plan_sha256"],3)
        state["epochs"] = d.read_json(ref/"progress.json")["epochs"][:3]
    # Each new segment has one augmentation policy. Prefix epochs are restored, never replayed.
    active = [e in cfg["degradation_epochs"] for e in range(cfg["start"],cfg["stop"]+1)]
    if len(set(active))!=1 or len(state["epochs"])<cfg["start"]-1:
        raise ValueError("Invalid augmentation segment")
    loader = torch.utils.data.DataLoader(
        d.TrainingDataset(source,rows,"resize_only",active[0]),
        batch_sampler=d.EpochBatchSampler(len(rows),64,d.SEED),num_workers=4,prefetch_factor=4,
        pin_memory=True,persistent_workers=True,multiprocessing_context="spawn",
        worker_init_fn=d.initialize_worker,generator=torch.Generator().manual_seed(d.SEED))
    for epoch in range(len(state["epochs"])+1,cfg["stop"]+1):
        print(f"{arm} epoch {epoch}/{cfg['stop']}",flush=True)
        row = run_epoch(model,opt,arm,loader,epoch)
        state["epochs"].append(row)
        # Publish one new progress record. Never replace it just to prune an older entry.
        retired = []
        if not keep:
            for epoch_key in list(state["checkpoints"]):
                if int(epoch_key) not in d.MILESTONES:
                    retired.append(state["checkpoints"].pop(epoch_key)["file"])
        d.save_epoch(path,model,opt,state,key)
        for item in retired:
            (path/item).unlink(missing_ok=True)
        print(f"{arm} finished {epoch}: loss {row['loss']:.5f}, {row['seconds']:.1f}s",flush=True)
    marker.write_text(compute_sha256(progress)+"\n",encoding="utf-8")


def cohort():
    verify_inputs(ROOT/"inputs")
    source,train,dev,desc = d.dev_cohort()
    plan = d.read_json(ROOT/"inputs/development_plan.json")
    if (desc["cohort_sha256"]!=plan["cohort"]["cohort_sha256"] or len(train)!=166432 or len(dev)!=6144
            or d.digest(train)!=d.read_json(ROOT/"inputs"/BASE/"plan.json")["cohort_sha256"]):
        raise ValueError("Unexpected selection cohort")
    return source,train,dev,desc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["check","train"])
    parser.add_argument("--keep-raw-results",action="store_true",default=KEEP_RAW_RESULTS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    source,train,dev,desc = cohort()
    for arm in SCHEDULE:
        recipe(arm)
    print("AdaFace development identities",desc["identities"],"arms",list(SCHEDULE),flush=True)
    if args.command=="check":
        return
    with artifact_lock(ROOT/"training"):
        if shutil.disk_usage(ROOT).free < (7 if args.keep_raw_results else 3) << 30:
            raise OSError("Insufficient disk space")
        plan = dict(input_sha256=compute_sha256(ROOT/"inputs/manifest.json"),
                    parent_sha256=d.PARENT_SHA,cohort=desc,seed=d.SEED,arms=SCHEDULE,
                    training_source_sha256=compute_sha256(__file__),
                    input_source_sha256=compute_sha256(source_files.__file__),
                    control_sha256=compute_sha256(d.__file__),
                    scheduler_order=["head","bn","backbone"],runtime=d.use_cuda(),
                    keep_raw_results=args.keep_raw_results,
                    role="Exploratory development only. Does not select or modify main campaign models.",
                    evaluation=dict(targets=list(d.TARGETS),k=20,representations=list(d.VARIANTS),
                                    primary="raw development ROC and Global-safe at FPIR 10%",
                                    intervals="registered identity paired bootstrap, conditional on fitted thresholds"))
        d.bind_json(ROOT/"plan.json",plan)
        parent = d.frozen_parent()
        for arm in SCHEDULE:
            train_one(arm,source,train,parent,plan,args.keep_raw_results)
        print("Training finished",ROOT,flush=True)


if __name__=="__main__":
    main()
