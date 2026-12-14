"""Development only. Continue the sealed B3 E10 and train N1 from the same Parent."""
import argparse
import csv
import hashlib
import math
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from . import survface_clean_v3_controls as d
from . import survface_recipe_evaluation as ev
from . import survface_recipe_timing as t
from .checkpoint_manager import compute_sha256, load_checkpoint
from .shared_storage import artifact_lock
from .survface_recipe_inputs import DEG, INPUT_HASHES, ROOT, require_hash

WORK = Path("F:/models/facex/diagnostics/survface_adaface_head_lr_v1/b3-n1-s8972-v1")
OUTPUT = Path("F:/ronbun_results/facex_workflow/derived/survface_adaface_head_lr_v1")
BASE = ROOT/"inputs"/DEG
REFERENCE = ev.OUTPUT/"timing-6ec900e39370ad124fc2"
INPUT_SHA = "d6dd59f8fedb6d65ce104515fd1c118aae09f3e2e5842e56219c6bcc07d7a3e7"
REFERENCE_SHA = "c4387268a25c4598db0a57a076b13bbc3517165ed1f72f667e522b99fef384ae"
BASE_SHA = "987a0be2f97cd86e1d3f45f4155ecbc52d0df8e0ee85664efdd8fa0b285e59a5"
KEEP_RAW_RESULTS = False
ARMS = ("N1", "B3")
EPOCHS = (10, 20, 40)
TARGETS = (.10, .05, .01)
KST = timezone(timedelta(hours=9))
STEPS = 2601


def now():
    return datetime.now(KST).isoformat(timespec="seconds")


def log(message):
    print(f"{now()} {message}", flush=True)


def recipe(arm):
    if arm not in ARMS:
        raise ValueError("Only the two AdaFace development arms are defined")
    r = d.arm_settings("adaface", 3487, 166432, d.ARMS[DEG], 40)
    if (r["head_lr"], r["bn_lr"], r["backbone_lr"], r["warmup_epochs"], r["batch"],
            r["dropout"], r["weight_decay"], r["optimizer"], list(r["milestones"]), r["gamma"],
            r.get("drop_last", False)) != (.0002, .0001, .0001, 3, 64, .6, 0., "Adam", [10,20,30], .1, False):
        raise ValueError("Unexpected baseline optimizer or schedule")
    return dict(r, head_lr=.001 if arm == "N1" else .0002)


def rates(arm, epoch):
    if not 1 <= epoch <= 40:
        raise ValueError("Epoch outside this development comparison")
    r = recipe(arm)
    return [r[k] * (.1 ** ((epoch-1)//10)) for k in ("head_lr","bn_lr","backbone_lr")]


def order_hash(epoch):
    sampler = d.EpochBatchSampler(166432, 64, d.SEED)
    sampler.set_epoch(epoch, 0)
    h = hashlib.sha256()
    for batch in sampler:
        h.update(np.asarray(batch, dtype="<i4").tobytes())
    return h.hexdigest()


def contract(desc, keep):
    runtime = d.use_cuda()
    original = d.read_json(BASE/"plan.json")
    if (original["recipe"] != dict(recipe("B3"), epochs=10)
            or original["degradation"] != d.DEGRADATION or original["geometry"] != "resize_only"
            or original["warmup_source"] is not None or d.ARMS[DEG] != ("resize_only", 1e-4, True)
            or any(original[k] != v for k,v in runtime.items())
            or torch.cuda.device_count() != 1 or d.SEED != 8972
            or desc["identities"] != dict(train=3487, registered=256, **dict.fromkeys(d.DEV_UNKNOWN_ROLES,128))):
        raise ValueError("Mismatch with sealed B3 development inputs")
    return dict(schema="adaface-head-lr-dev-v1", seed=d.SEED, runtime=runtime,
                recipes={a:recipe(a) for a in ARMS}, sequential_order=ARMS, start_epoch={"B3":11,"N1":1},
                geometry=original["geometry"], degradation=original["degradation"], cohort=desc,
                train_sha256=original["cohort_sha256"], parent=str(d.PARENT), parent_sha256=d.PARENT_SHA,
                inputs_sha256=INPUT_SHA, b3_e10=str(BASE/"epoch_10.pt"), b3_sha256=BASE_SHA,
                b3_plan_sha256=d.digest(original), b3_progress_sha256=INPUT_HASHES[DEG],
                prior_result=str(REFERENCE), prior_sha256=REFERENCE_SHA, milestones=EPOCHS, targets=TARGETS,
                primary="raw TPIR@20, largest shared attainable FP count <= floor(1024 * target)",
                fixed="max(dev_threshold_fit boundary, dev_safety boundary), then dev_unknown_eval",
                paired="10000 registered identity resamples, conditional on thresholds and gallery",
                select_by_test=False, official_test_images_opened=False, official_calibration_images_opened=False,
                keep_raw_results=keep, retention="E10/20/40 plus latest. With keep also all new epochs and dev vectors.",
                implementation=d.clean.files_for_protocol(),
                code_sha256={Path(p).name:compute_sha256(p) for p in
                             (__file__, d.__file__, t.__file__, t.source_files.__file__, ev.__file__,
                              d.pilot.__file__, ev.g.__file__)})


def verify_payload(folder, receipt, key, arm, epoch):
    path = d.checkpoint(folder,epoch)
    if receipt["file"] != path.name:
        raise ValueError("Unexpected filename")
    require_hash(path,receipt["sha256"])
    z = load_checkpoint(str(path))
    if (z["epoch"] != epoch or z["plan_sha256"] != key or len(z["cuda_rng"]) != 1
            or not all(k in z for k in ("torch_rng","numpy_rng","python_rng"))):
        raise ValueError("Incomplete or mismatched resume payload")
    groups, state = z["optimizer"]["param_groups"], z["optimizer"]["state"]
    if ([len(g["params"]) for g in groups] != [1,99,83] or [g["lr"] for g in groups] != rates(arm,epoch)
            or any(g["weight_decay"] != 0 for g in groups)):
        raise ValueError("Unexpected Adam optimizer groups")
    updates = [epoch] + [min(epoch,3)]*98 + [epoch] + [max(0,epoch-3)]*83
    expected = {i:n*STEPS for i,n in zip((i for g in groups for i in g["params"]),updates,strict=True) if n}
    if set(state) != set(expected) or any(float(state[i]["step"]) != n for i,n in expected.items()):
        raise ValueError("Adam updates differ from the freeze schedule")
    tensors = list(z["model"].values()) + [item[k] for item in state.values() for k in ("exp_avg","exp_avg_sq")]
    if not all(torch.isfinite(x).all().item() for x in tensors):
        raise ValueError("Nonfinite model or optimizer state")


def observe(model, pixels, rows, arm, epoch, prior=None):
    vectors = d.extract(model.backbone,pixels)
    records, hits = ev.evaluate(vectors,rows)
    if prior is not None:
        ev.validate_replay(prior,epoch,records,hits)
        with (REFERENCE/"metrics.csv").open(encoding="utf-8",newline="") as f:
            reference = {(r["policy"],float(r["target"])):r for r in csv.DictReader(f)
                         if r["arm"]==DEG and r["epoch"]=="10" and r["variant"]=="raw"}
        for r in records:
            if r["variant"] == "raw":
                old = reference[r["policy"],r["target"]]
                if any(r[k]!=int(old[k]) for k in ("tp","fp","top20","rank_fail","threshold_fail")):
                    raise ValueError("B3 E10 changed from sealed development replay")
    raw = [r for r in records if r["variant"]=="raw" and r["target"] in TARGETS]
    for r in raw:
        if r["target"] == .1:
            log(f"{arm} E{epoch} {r['policy']} TP={r['tp']}/1536 FP={r['fp']}/1024")
    return raw


def network(parent, arm):
    d.set_seed(d.SEED)
    r = recipe(arm)
    model = d.clean.make_model("finetune",r,parent)
    return model, d.clean.optimizer_for(model,"finetune",r)


def preflight(parent, pixels, dev):
    require_hash(REFERENCE/"manifest.json",REFERENCE_SHA)
    ev.verify(REFERENCE)
    prior = d.read_json(BASE/"progress.json")
    if ((BASE/"COMPLETED").read_text().strip()!=INPUT_HASHES[DEG] or len(prior["epochs"])!=10
            or prior["latest"]!=prior["checkpoints"]["10"] or prior["latest"]["sha256"]!=BASE_SHA
            or any(x["lrs"]!=rates("B3",i) or not x["finite"] or x["feature_frozen"]!=(i<=3)
                   or not x["output_bias_zero"] for i,x in enumerate(prior["epochs"],1))):
        raise ValueError("Prior B3 state mismatch")
    verify_payload(BASE,prior["latest"],prior["plan_sha256"],"B3",10)
    net,opt = network(parent,"B3")
    d.restore_model(net,opt,BASE,prior["latest"],prior["plan_sha256"],10)
    raw = observe(net,pixels,dev,"B3",10,prior)
    log("B3 E10 verified. Parent, cohort, optimizer, RNG and development replay passed.")
    return prior, raw


def train_row(net, opt, arm, loader, epoch):
    layers = [m for m in net.backbone.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    before = t.counters(layers+[net.backbone.bn])
    start = time.perf_counter()
    log(f"{arm} E{epoch}/40 start LR={rates(arm,epoch)}")
    loss = d.clean.train_epoch(net,opt,"finetune",recipe(arm),loader,epoch)
    duration = time.perf_counter()-start
    after = t.counters(layers+[net.backbone.bn])
    warm = epoch <= 3
    if (not math.isfinite(loss) or len(layers)!=49 or len(loader)!=STEPS
            or [g["lr"] for g in opt.param_groups] != rates(arm,epoch)
            or any(m.training!=warm or any(p.requires_grad!=warm for p in m.parameters()) for m in layers)
            or any(p.requires_grad==warm for p in opt.param_groups[2]["params"])
            or net.backbone.bn.bias.requires_grad or net.backbone.bn.bias.detach().count_nonzero().item()!=0
            or [b-a for a,b in zip(before,after,strict=True)] != [STEPS*int(warm)]*49+[STEPS]):
        raise ValueError("Training health, BN or LR deviation")
    return dict(epoch=epoch, seconds=duration, loss=loss, finite=True, images=len(loader.dataset),
                batches=len(loader), feature_frozen=warm, bn2d_layers=len(layers), bn2d_training=warm,
                bn2d_start_min=min(before[:-1]), bn2d_start_max=max(before[:-1]),
                bn2d_end_min=min(after[:-1]), bn2d_end_max=max(after[:-1]),
                output_bn_start=before[-1],output_bn_end=after[-1], output_bias_zero=True,
                lrs=rates(arm,epoch), order_sha256=order_hash(epoch), finished_kst=now())


def check_state(folder, state, arm, key, complete):
    start = 11 if arm=="B3" else 1
    epochs = [r["epoch"] for r in state["epochs"]]
    if (state["plan_sha256"]!=key or not epochs or epochs!=list(range(start,epochs[-1]+1))
            or epochs[-1]>40 or state["latest"]!=state["checkpoints"][str(epochs[-1])]
            or (complete and (epochs[-1]!=40 or (folder/"COMPLETED").read_text().strip()
                              != compute_sha256(folder/"progress.json")))):
        raise ValueError(f"Unverified {arm} progress")
    for epoch in sorted(({epochs[-1]} | set(EPOCHS)).intersection(epochs)):
        verify_payload(folder,state["checkpoints"][str(epoch)],key,arm,epoch)


def train(work, plan, parent, source, rows, pixels, dev, prior, arm):
    folder = work/arm
    folder.mkdir(exist_ok=True)
    spec = dict(campaign_sha256=d.digest(plan), arm=arm, recipe=recipe(arm), first_epoch=plan["start_epoch"][arm])
    d.bind_json(folder/"plan.json",spec)
    key = d.digest(spec)
    state = dict(plan_sha256=key, epochs=[], checkpoints={}, latest=None)
    if (folder/"progress.json").exists():
        state = d.read_json(folder/"progress.json")
        completed = (folder/"COMPLETED").exists()
        check_state(folder,state,arm,key,completed)
        if completed:
            log(f"{arm} already complete and verified")
            return
    elif (folder/"COMPLETED").exists():
        raise ValueError("Missing completed state")
    model,opt = network(parent,arm)
    start = spec["first_epoch"]
    if state["latest"]:
        last = state["epochs"][-1]["epoch"]
        d.restore_model(model,opt,folder,state["latest"],key,last)
        start = last+1
    elif arm=="B3":
        d.restore_model(model,opt,BASE,prior["latest"],prior["plan_sha256"],10)
    log(f"{arm} next E{start}, source={'verified restart' if state['latest'] or arm=='B3' else 'clean_v3 Parent'}")
    loader = torch.utils.data.DataLoader(
        d.TrainingDataset(source,rows,"resize_only",True),
        batch_sampler=d.EpochBatchSampler(len(rows),64,d.SEED),
        num_workers=4,prefetch_factor=4,pin_memory=True,persistent_workers=True,
        multiprocessing_context="spawn",worker_init_fn=d.initialize_worker,
        generator=torch.Generator().manual_seed(d.SEED))
    for epoch in range(start,41):
        path = d.checkpoint(folder,epoch)
        if path.exists() or path.with_suffix(".tmp").exists():
            raise FileExistsError(f"Unreceipted checkpoint must be inspected: {path}")
        row = train_row(model,opt,arm,loader,epoch)
        if epoch in EPOCHS:
            row["development"] = observe(model,pixels,dev,arm,epoch)
        state["epochs"].append(row)
        d.save_epoch(folder,model,opt,state,key)
        if not plan["keep_raw_results"]:
            old = epoch-1
            if old not in EPOCHS and str(old) in state["checkpoints"]:
                receipt = state["checkpoints"].pop(str(old))
                old_path = d.checkpoint(folder,old)
                require_hash(old_path,receipt["sha256"])
                d.write_json(folder/"progress.json",state)
                old_path.unlink()
        log(f"{arm} E{epoch} saved {state['latest']['sha256']} loss={row['loss']:.5f} {row['seconds']:.1f}s")
    check_state(folder,state,arm,key,False)
    with (folder/"COMPLETED").open("x",encoding="utf-8") as f:
        f.write(compute_sha256(folder/"progress.json")+"\n")
    log(f"{arm} complete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("run","check"))
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--keep-raw-results",action="store_true",default=KEEP_RAW_RESULTS)
    args = p.parse_args()
    d.cv2.setNumThreads(1)
    torch.set_num_threads(2)
    log(f"PID={os.getpid()} work={args.work} runtime={d.use_cuda()}")
    require_hash(ROOT/"inputs/manifest.json",INPUT_SHA)
    source,rows,dev,desc = t.cohort()
    plan = contract(desc,args.keep_raw_results)
    parent = d.frozen_parent()
    pixels = d.prepare_geometry(source,dev,None,"resize_only",False,"head_lr_dev")
    prior,replay = preflight(parent,pixels,dev)
    if args.command=="check":
        return
    with artifact_lock(args.work):
        args.work.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(args.work).free < (7 if args.keep_raw_results else 2) * 2**30:
            raise OSError("Insufficient space for development checkpoints")
        d.bind_json(args.work/"plan.json",plan)
        d.bind_json(args.work/"b3_e10_replay.json",replay)
        for arm in ARMS:
            train(args.work,plan,parent,source,rows,pixels,dev,prior,arm)
        log("Both development arms finished. Paired reporting is a separate command.")


if __name__=="__main__":
    main()

