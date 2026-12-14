"""Run one predeclared AdaFace B3 model, from the clean_v3 parent, on full SurvFace."""
import hashlib
import math
import os
import shutil
import sys
import time

import numpy as np
import torch

from . import clean_protocols as paper
from . import survface_b3_full_inputs as src
from . import survface_clean_v3_controls as d
from .checkpoint_manager import load_checkpoint

ARM="B3_lowres_degradation_aug"
STEPS=math.ceil(src.COUNT/64)
SAVE=(10,20,40)
EVAL=(10,40)
TARGETS=(.20,.10,.05,.01)
KEEP_RAW_RESULTS=False
REFERENCE=(29.10,24.15,19.44,13.42)


def recipe():
    frozen=src.read(src.B3)
    r=d.arm_settings("adaface",src.CLASSES,src.COUNT,d.ARMS[ARM],40)
    if (d.SEED!=src.SEED or d.ARMS[ARM]!=("resize_only",.0001,True)
            or frozen["geometry"]!="resize_only" or frozen["degradation"]!=d.DEGRADATION
            or frozen["head"]!="adaface" or frozen["arm"]!=ARM
            or frozen["implementation"]!=d.clean.files_for_protocol()
            or src.sha(d.__file__)!=frozen["study_code_sha256"]
            or r!=dict(frozen["recipe"],classes=5319,images=220888,epochs=40)
            or (r["head_lr"],r["backbone_lr"],r["bn_lr"],r["warmup_epochs"],r["batch"],r["epochs"],
                r["weight_decay"],r["dropout"],r["optimizer"],r["milestones"],r["gamma"])
                !=(.0002,.0001,.0001,3,64,40,0.,.6,"Adam",[10,20,30],.1)
            or r.get("drop_last",False) or r.get("max_grad_norm") is not None
            or tuple(paper.TABLE_I["adaface"][2])!=REFERENCE):
        raise ValueError("B3 recipe, reference, or code mismatch")
    return r


def rates(epoch):
    if not 1<=epoch<=40:
        raise ValueError("Expected E1 to E40")
    return [rate*.1**((epoch-1)//10) for rate in (.0002,.0001,.0001)]


def settings(work,keep):
    torch.set_num_threads(2)
    d.cv2.setNumThreads(1)
    runtime=d.use_cuda()
    src.log(f"PID={os.getpid()} interpreter={sys.executable} runtime={runtime}")
    if torch.cuda.device_count()!=1 or runtime["device"]!="NVIDIA GeForce GTX 1080 Ti":
        raise RuntimeError("Expected a single GTX 1080 Ti")
    r=recipe()
    original=src.read(src.B3)
    if any(original[k]!=v for k,v in runtime.items()):
        raise RuntimeError("Environment changed from B3")
    rows,_,_,meta=src.population()
    audit=src.verify_audit(work,meta)
    context=paper.downstream(src.ROOT.parent,None,"survface","paper_table1")
    if (context["classes"]!=r["classes"] or context["images"]!=r["images"]
            or context["train_hash"]!=r["train_hash"] or context["manifest_hash"]!=r["manifest_hash"]
            or d.PARENT!=src.PARENT or d.PARENT_SHA!=src.PINS[src.PARENT]):
        raise ValueError("Incorrect 5,319-identity source")
    parent=d.frozen_parent()
    if int(parent["bn.num_batches_tracked"])!=589104:
        raise ValueError("Unexpected Parent E24 BN history")
    plan=dict(schema="survface-b3-5319-v1",arm=ARM,head="adaface",only_model="B3",recipe=r,
              parent=str(src.PARENT),parent_sha256=d.PARENT_SHA,parent_epoch=24,seed=d.SEED,
              model="MobileFaceNet",embedding=1024,initialization="original clean_v3 E24, fresh AdaFace head and Adam",
              input_audit_sha256=src.sha(work/"input_audit.json"),split=meta,train_order_sha256=d.digest(rows),
              training_inputs="raw crops, degradation before resampling. Prepared list used for provenance only.",
              original_source_hashes=audit["checks"]["ordered_sha256"],geometry="resize_only",
              degradation=d.DEGRADATION,epochs=40,batch=64,batches=STEPS,last_batch=len(rows)%64,
              workers=4,steps_verified=True,checkpoint_epochs=list(SAVE),evaluation_epochs=list(EVAL),
              primary_epoch=10,priority_fpir=.01,selection="B3 E10, development TP=75/1536 at 10/1024 FP",
              development_manifest=src.PINS[src.DEV/"manifest.json"],test_selection=False,targets=list(TARGETS),
              score="uncompressed 1024-D cosine, unprojected, per-identity normalized gallery means",
              fixed_threshold="not measured; full FR training includes the 1,064 historical calibration identities",
              table_I_adaface_pct=list(REFERENCE),keep_raw_results=keep,runtime=runtime,
              retention="E10/E20/E40 and latest valid recovery state. Optional all checkpoints and probe score arrays.",
              implementation=d.clean.files_for_protocol(),
              code_sha256={"training":src.sha(__file__),"inputs":src.sha(src.__file__),"controls":src.sha(d.__file__)})
    return rows,parent,plan


def order_hash(sampler,epoch):
    sampler.set_epoch(epoch,0)
    digest=hashlib.sha256()
    for batch in sampler:
        digest.update(np.asarray(batch,dtype="<i4").tobytes())
    return digest.hexdigest()


def check_epoch_state(z,epoch,key):
    if (z["epoch"]!=epoch or z["plan_sha256"]!=key or len(z["cuda_rng"])!=1
            or any(x not in z for x in ("python_rng","numpy_rng","torch_rng"))
            or tuple(z["model"]["head.kernel"].shape)!=(1024,5319)):
        raise ValueError("Wrong resume source, head shape, or RNG state")
    groups=z["optimizer"]["param_groups"]
    state=z["optimizer"]["state"]
    if ([len(g["params"]) for g in groups]!=[1,99,83] or [g["lr"] for g in groups]!=rates(epoch)
            or any(g["weight_decay"]!=0 for g in groups)):
        raise ValueError("Adam groups differ from B3")
    updates=[epoch]+[min(3,epoch)]*98+[epoch]+[max(0,epoch-3)]*83
    expected={k:n*STEPS for k,n in zip((k for g in groups for k in g["params"]),updates,strict=True) if n}
    if set(expected)!=set(state) or any(int(state[k]["step"])!=count for k,count in expected.items()):
        raise ValueError("Adam update count differs from the expected freeze schedule")
    tensors=list(z["model"].values())+[p[k] for p in state.values() for k in ("exp_avg","exp_avg_sq")]
    if not all(torch.isfinite(x).all().item() for x in tensors):
        raise ValueError("Invalid values in the model or Adam")
    counts=[int(v) for k,v in z["model"].items() if k.endswith(".num_batches_tracked") and k!="backbone.bn.num_batches_tracked"]
    if (counts!=[589104+min(3,epoch)*STEPS]*49
            or int(z["model"]["backbone.bn.num_batches_tracked"])!=589104+epoch*STEPS
            or z["model"]["backbone.bn.bias"].count_nonzero().item()!=0):
        raise ValueError("BN state differs from the requested B3 policy")


def payload(folder,receipt,epoch,key):
    path=d.checkpoint(folder,epoch)
    if path.name!=receipt["file"] or src.sha(path)!=receipt["sha256"]:
        raise ValueError(f"Unverified checkpoint {path}")
    z=load_checkpoint(str(path))
    check_epoch_state(z,epoch,key)
    return z


def verified_progress(folder,key,completed=False):
    state=src.read(folder/"progress.json")
    epochs=state["epochs"]
    last=len(epochs)
    if (state["plan_sha256"]!=key or not 1<=last<=40 or [r["epoch"] for r in epochs]!=list(range(1,last+1))
            or state["checkpoints"][str(last)]!=state["latest"]
            or any(not r["finite"] or r["lrs"]!=rates(r["epoch"]) or r["images"]!=src.COUNT for r in epochs)):
        raise ValueError("Inconsistent progress receipt")
    if completed and (last!=40 or (folder/"COMPLETED").read_text().strip()!=src.sha(folder/"progress.json")):
        raise ValueError("Invalid training completion marker")
    for e in sorted({last,*[n for n in SAVE if n<=last]}):
        payload(folder,state["checkpoints"][str(e)],e,key)
    return state


def loader_for(rows):
    return torch.utils.data.DataLoader(
        d.TrainingDataset(src.ROOT,rows,"resize_only",True),
        batch_sampler=d.EpochBatchSampler(len(rows),64,d.SEED),
        num_workers=4,prefetch_factor=4,pin_memory=True,persistent_workers=True,
        multiprocessing_context="spawn",worker_init_fn=d.initialize_worker,
        generator=torch.Generator().manual_seed(d.SEED))


def counters(layers):
    return [int(x) for x in torch.stack([m.num_batches_tracked for m in layers]).tolist()]


def run_epoch(net,opt,r,loader,epoch):
    order=order_hash(loader.batch_sampler,epoch)
    layers=[v for v in net.backbone.modules() if isinstance(v,torch.nn.BatchNorm2d)]
    before=counters(layers+[net.backbone.bn])
    start=time.perf_counter()
    src.log(f"B3 full E{epoch}/40 start LR={rates(epoch)} batches={len(loader)}")
    loss=d.clean.train_epoch(net,opt,"finetune",r,loader,epoch)
    elapsed=time.perf_counter()-start
    after=counters(layers+[net.backbone.bn])
    warm=epoch<=3
    if (not math.isfinite(loss) or len(layers)!=49 or len(loader)!=STEPS or len(loader.dataset)!=src.COUNT
            or [g["lr"] for g in opt.param_groups]!=rates(epoch)
            or any(m.training!=warm or any(p.requires_grad!=warm for p in m.parameters()) for m in layers)
            or any(p.requires_grad==warm for p in opt.param_groups[2]["params"])
            or net.backbone.bn.bias.requires_grad or net.backbone.bn.bias.detach().count_nonzero().item()
            or [b-a for a,b in zip(before,after,strict=True)]!=[STEPS*int(warm)]*49+[STEPS]):
        raise ValueError("Epoch deviated from the B3 control")
    return dict(epoch=epoch,seconds=elapsed,loss=loss,finite=True,images=len(loader.dataset),batches=len(loader),
                feature_frozen=warm,bn2d_training=warm,bn2d_layers=len(layers),bn2d_end_min=min(after[:-1]),
                bn2d_end_max=max(after[:-1]),output_bn_end=after[-1],output_bias_zero=True,lrs=rates(epoch),
                order_sha256=order,finished_kst=src.now())


def train(work,keep,resume=False):
    folder=work/"B3"
    folder.mkdir(exist_ok=True)
    if (folder/"COMPLETED").exists():
        raise FileExistsError("Completed B3 is immutable. Use evaluation-only recovery.")
    if (folder/"progress.json").is_file()!=resume:
        raise ValueError("Inconsistent resume request")
    if shutil.disk_usage(work).free<(6 if keep else 2)*2**30:
        raise OSError("Insufficient training workspace")
    rows,parent,plan=settings(work,keep)
    key=d.digest(plan)
    d.bind_json(work/"training_plan.json",plan)
    d.set_seed(d.SEED)
    r=plan["recipe"]
    net=d.clean.make_model("finetune",r,parent)
    opt=d.clean.optimizer_for(net,"finetune",r)
    if (net.head.kernel.shape!=(1024,5319) or len(opt.state)
            or not all(torch.equal(t.cpu(),parent[n]) for n,t in net.backbone.state_dict().items())):
        raise ValueError("Fresh full FR initialization is not exactly the original Parent")
    state=dict(plan_sha256=key,epochs=[],checkpoints={},latest=None)
    if resume:
        state=verified_progress(folder,key)
        d.restore_model(net,opt,folder,state["latest"],key,len(state["epochs"]))
        src.log(f"Verified same-campaign recovery from {state['latest']}")
    else:
        src.log(f"Original clean_v3 Parent E24 {d.PARENT_SHA} verified, new 5319-class AdaFace head and empty Adam")
    loader=loader_for(rows)
    for epoch in range(1+len(state["epochs"]),41):
        path=d.checkpoint(folder,epoch)
        if path.exists() or path.with_suffix(".tmp").exists():
            raise FileExistsError(f"Inspect orphaned unreceipted state: {path}")
        row=run_epoch(net,opt,r,loader,epoch)
        state["epochs"].append(row)
        d.save_epoch(folder,net,opt,state,key)
        payload(folder,state["latest"],epoch,key)
        if not keep and epoch>1 and epoch-1 not in SAVE:
            previous=state["checkpoints"].pop(str(epoch-1))
            prior=d.checkpoint(folder,epoch-1)
            if prior.name!=previous["file"] or src.sha(prior)!=previous["sha256"]:
                raise ValueError("Unexpected intermediate file")
            d.write_json(folder/"progress.json",state)
            prior.unlink()
        src.log(f"B3 full E{epoch} saved {state['latest']['sha256']} loss={row['loss']:.6f} {row['seconds']:.1f}s")
    verified_progress(folder,key)
    with (folder/"COMPLETED").open("x",encoding="utf8") as f:
        f.write(src.sha(folder/"progress.json")+"\n")
    src.log("B3 E1-E40 complete. Official evaluation is restricted to E10 and E40.")

