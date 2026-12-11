"""Isolated 3,487→4,255-ID clean_v3 SurvFace training and selection."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import clean_training as clean
from . import survface_magface_lr_pilot as pilot
from .checkpoint_manager import compute_sha256, load_checkpoint, verify_parent_checkpoint
from .dataset import apply_face_augmentation
from .input_pipeline import EpochBatchSampler, initialize_worker
from .shared_storage import artifact_lock
from .trainer import set_seed


KEEP_RAW_RESULTS = False
SEED = 8972
DATA = Path("F:/face_datasets")
ROOT = Path("F:/models/facex/diagnostics/survface_clean_v3_transfer_controls_v1")
WORK = ROOT / "clean-v3-controls-s8972-v1"
PARENT = Path("F:/models/facex/clean_ucface/clean_mfn1024_s8972_v3/parent/epoch_24_b12c419fc0a7.pt")
PARENT_SHA = "d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c"
HEADS = ("adaface", "magface")
FULL_HEADS = ("adaface", "arcface", "cosface", "magface")
C0 = "C0_clean_v3_baseline"
A1 = "A1_early_stop"
ARMS = {
    C0: ("resize_only", 1e-4, False),
    "A2_backbone_lr_1e5": ("resize_only", 1e-5, False),
    "A3_backbone_frozen": ("resize_only", 0., False),
    "B1_aspect_pad": ("aspect_pad", 1e-4, False),
    "B2_pfld_5pt_fallback": ("pfld_5pt_fallback", 1e-4, False),
    "B3_lowres_degradation_aug": ("resize_only", 1e-4, True),
}
EARLY = (1, 3, 4, 5, 10)
MILESTONES = (*EARLY, 20, 40)
TARGETS = (.01, .05, .10, .20)
DEV_UNKNOWN_COUNTS = (128, 128, 128, 128)
DEV_UNKNOWN_ROLES = ("dev_direction_fit", "dev_threshold_fit", "dev_safety", "dev_unknown_eval")
VARIANTS = ("raw", "auto_gate")
GATE = dict(operating_fpir=.10, max_global_mean_length=.50, min_top10_mean_length=.90,
            bootstrap_draws=10_000, minimum_paired_ci_low=0., comparison_epoch=40,
            variant_matching=True, adjustment="nominal paired 95%, exploratory across multiple arms")
DEGRADATION = dict(probability=.5, long_side_px=[12, 24], gaussian_kernel=3, sigma=.55,
                   downsample="area", upsample="bicubic", evaluation="resize_only")
GEOMETRY = dict(
    input="full already cropped SurvFace image; PFLD FP32 BGR bilinear 112",
    normalized_landmark_bounds=[0., 1.], interocular_fraction_min=.18,
    relative_similarity_scale=[.55, 2.5], horizontal_axis_angle_degrees_max=38.,
    reprojection_rms_pixels_max=8., minimum_order_gap_fraction=.025,
    projected_landmark_bounds_px=[8., 104.], minimum_image_coverage=.48,
    bins_long_side=[16, 24, 32], padding_value=128, fallback="aspect_pad",
)
TEMPLATE = np.asarray([(38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366),
                       (41.5493, 92.3655), (70.7299, 92.2041)], dtype=np.float64)
PFLD_INDICES = (104, 105, 54, 84, 90)
PFLD = (Path(__file__).resolve().parents[2] /
        "face_sdk/models/face_alignment/face_alignment_1.0/face_landmark_pfld.pkl")
PFLD_SHA = "5cb8410672e89ab87047114ba2dd4491d0ef82c412d4952d66d7f98e23c578f7"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as output:
        json.dump(obj, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)


def bind_json(path, obj):
    if path.is_file():
        if digest(read_json(path)) != digest(obj):
            raise ValueError(f"Existing run does not match its fixed contract: {path}")
    else:
        write_json(path, obj)


def use_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("This SurvFace study requires CUDA")
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                opencv=cv2.__version__, numpy=np.__version__)


def frozen_parent():
    state, parent_hash = verify_parent_checkpoint(str(PARENT), expected_hash=PARENT_SHA, expected_seed=SEED,
                                                  target_epoch=24, require_completed=True)
    if parent_hash != PARENT_SHA:
        raise ValueError("Parent provenance mismatch")
    return state["backbone_state_dict"]


def dev_cohort():
    source, cohorts, description = pilot.load_cohort(DATA, SEED, include_selection=True)
    train = cohorts["train"]
    reg = cohorts["registered"]
    ids = sorted({x[1] for x in cohorts["unknown"]},
                 key=lambda value: (hashlib.sha256(f"{SEED}:clean-v3:{value}".encode()).digest(), value))
    role_by_id = {}
    start = 0
    for role, count in zip(DEV_UNKNOWN_ROLES, DEV_UNKNOWN_COUNTS, strict=True):
        role_by_id.update({i: role for i in ids[start:start + count]})
        start += count
    dev = (*reg, *((role_by_id[i], i, lab, path) for _, i, lab, path in cohorts["unknown"]))
    sets = {role: {i for r, i, *_ in dev if r == role} for role in DEV_UNKNOWN_ROLES}
    sets["registered"] = {i for _, i, *_ in reg}
    sets["train"] = {i for _, i, *_ in train}
    if sum(map(len, sets.values())) != 4255 or len(set.union(*sets.values())) != 4255:
        raise ValueError("FR training and held-out development identities overlap")
    return source, train, dev, {**description, "identities": {r: len(ids) for r, ids in sets.items()},
                                "roles_sha256": pilot.ROLES_SHA256, "cohort_sha256": digest([train, dev])}


def full_cohort():
    source = DATA / "QMUL-SurvFace"
    role_file = source / pilot.ROLE_FILE
    if compute_sha256(role_file) != pilot.ROLES_SHA256:
        raise ValueError("The 4,255-ID protocol has changed")
    with role_file.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    allowed = {row["image_path"]: row["source_identity_id"] for row in rows if row["fr_train"] == "1"}
    train = []
    for line in (role_file.parent / "train_list.txt").read_text(encoding="utf-8").splitlines():
        path, label = line.rsplit(" ", 1)
        train.append(("train", allowed[path], int(label), path))
    if len(train) != 176205 or set(allowed) != {x[3] for x in train} or len(allowed) != len(train):
        raise ValueError("Full training list differs from the pinned 4255-ID protocol")
    labels = {(row[1], row[2]) for row in train}
    if len(labels) != 4255 or {lab for _, lab in labels} != set(range(4255)):
        raise ValueError("Full training labels are inconsistent")
    return source, train


def decode(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def aspect_pad(image):
    h, w = image.shape[:2]
    scale = 112 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    result = np.full((112, 112, 3), 128, dtype=np.uint8)
    y, x = (112-nh)//2, (112-nw)//2
    result[y:y+nh, x:x+nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)
    return result


def landmark_affine(normalized, h, w):
    if (normalized.shape != (5, 2) or not np.isfinite(normalized).all()
            or normalized.min() < 0. or normalized.max() > 1.):
        return None, "bounds"
    points = normalized * np.array([w,h])
    eye = points[1] - points[0]
    separation = np.linalg.norm(eye)
    if separation < GEOMETRY["interocular_fraction_min"]*w or eye[0] <= 0:
        return None, "eye_spacing"
    angle = abs(math.degrees(math.atan2(eye[1],eye[0])))
    if angle > GEOMETRY["horizontal_axis_angle_degrees_max"]:
        return None, "eye_rotation"
    vertical = np.array([-eye[1], eye[0]]) / separation
    projected_y = points @ vertical
    gap = GEOMETRY["minimum_order_gap_fraction"]*min(w,h)
    if not (projected_y[:2].max()+gap < projected_y[2] < projected_y[3:].min()-gap
            and points[3,0] < points[4,0]):
        return None, "ordering"
    src = points-points.mean(0)
    dst = TEMPLATE-TEMPLATE.mean(0)
    a = (src*dst).sum()/np.square(src).sum()
    b = (src[:,0]*dst[:,1]-src[:,1]*dst[:,0]).sum()/np.square(src).sum()
    scale = math.hypot(a,b)
    lo, hi = GEOMETRY["relative_similarity_scale"]
    if not lo <= scale*max(w,h)/112 <= hi:
        return None, "scale"
    transform = np.array([[a,-b],[b,a]])
    offset = TEMPLATE.mean(0)-transform@points.mean(0)
    affine = np.column_stack((transform,offset))
    placed = points@transform.T+offset
    lo, hi = GEOMETRY["projected_landmark_bounds_px"]
    if placed.min() < lo or placed.max() > hi:
        return None, "transformed_boundary"
    if np.sqrt(np.square(placed-TEMPLATE).sum(axis=1).mean()) > GEOMETRY["reprojection_rms_pixels_max"]:
        return None, "reprojection"
    mask = cv2.warpAffine(np.ones((h,w), np.uint8),affine,(112,112),flags=cv2.INTER_NEAREST)
    if mask.mean() < GEOMETRY["minimum_image_coverage"]:
        return None, "coverage"
    return affine, "aligned"


def pfld_model():
    # Load the local FaceX-Zoo native class from the SDK's documented pickle path.
    import sys

    sdk = PFLD.parents[3]
    if compute_sha256(PFLD) != PFLD_SHA:
        raise ValueError("Local PFLD checkpoint provenance mismatch")
    site = str(sdk)
    if site not in sys.path:
        sys.path.insert(0, site)
    model = torch.load(PFLD, map_location="cpu", weights_only=False)
    return model.eval().cuda()


@torch.inference_mode()
def align_batch(model, images):
    crops = np.stack([cv2.resize(image,(112,112),interpolation=cv2.INTER_LINEAR) for image in images])
    x = torch.from_numpy(crops).cuda().permute(0,3,1,2).float().div_(255)
    _, landmarks = model(x)
    points = landmarks.reshape(len(images),106,2)[:,PFLD_INDICES].cpu().numpy()
    result = []
    for image, pred in zip(images, points, strict=True):
        h,w = image.shape[:2]
        affine, reason = landmark_affine(pred,h,w)
        if affine is None:
            crop = aspect_pad(image)
        else:
            crop = cv2.warpAffine(image,affine,(112,112),flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0))
        result.append((crop, reason))
    return result


def size_bin(image):
    side = max(image.shape[:2])
    if side < 16:
        return "<16"
    if side < 24:
        return "16–23"
    if side < 32:
        return "24–31"
    return ">=32"


def camera_degradation(image, rng):
    if rng.random() >= DEGRADATION["probability"]:
        return image
    h,w = image.shape[:2]
    target = min(max(h,w), rng.randint(*DEGRADATION["long_side_px"]))
    size = (max(1,round(w*target/max(h,w))),max(1,round(h*target/max(h,w))))
    low = cv2.resize(image,size,interpolation=cv2.INTER_AREA)
    enlarged = cv2.resize(low,(112,112),interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(enlarged,(3,3),sigmaX=DEGRADATION["sigma"])


class TrainingDataset(torch.utils.data.Dataset):
    def __init__(self, source, rows, geometry, degradation, cached_pixels=None):
        self.source, self.rows, self.geometry = source, rows, geometry
        self.degradation, self.cached_pixels = degradation, cached_pixels
        self._pixels = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        i, epoch = key
        _, _, label, path = self.rows[i]
        if self.cached_pixels is None:
            image = decode(self.source/path)
            geom_rng = random.Random(f"{SEED}:degradation:{epoch}:{i}")
            if self.degradation:
                image = camera_degradation(image,geom_rng)
            image = (aspect_pad(image) if self.geometry=="aspect_pad"
                     else cv2.resize(image,(112,112),interpolation=cv2.INTER_CUBIC))
        else:
            if self._pixels is None:
                self._pixels = np.load(self.cached_pixels,mmap_mode="r",allow_pickle=False)
            image = np.array(self._pixels[i],copy=True)
        # Separate streams make the added degradation the only changed draw.
        rng = random.Random((SEED << 40) ^ (epoch << 32) ^ i)
        image = apply_face_augmentation(image,rng=rng,options=clean.DEFAULT_AUGMENTATION)
        return torch.from_numpy((image.transpose(2,0,1).astype(np.float32)-127.5)/128.), label


def cosine_bound(values, target):
    values = np.asarray(values,dtype=np.float64)
    _, ties = np.unique(values,return_counts=True)
    allowed = np.cumsum(ties[::-1]) <= math.floor(len(values)*target)
    levels = np.unique(values)[::-1]
    return float(np.nextafter(levels[int(allowed.sum())],np.inf))


def safe_boundary(fit, safety, target):
    fit_cut = cosine_bound(fit,target)
    safety_cut = cosine_bound(safety,target)
    return max(fit_cut,safety_cut)


def template_scores(vectors, roles, ids):
    gallery = roles == "gallery"
    enrolled, indices = np.unique(ids[gallery],return_inverse=True)
    templates = np.zeros((len(enrolled),vectors.shape[1]),dtype=np.float32)
    np.add.at(templates,indices,vectors[gallery])
    templates /= np.linalg.norm(templates,axis=1,keepdims=True)
    scores = vectors[~gallery] @ templates.T
    registered = roles[~gallery] == "probe"
    positions = np.searchsorted(enrolled,ids[~gallery][registered])
    if not np.array_equal(enrolled[positions],ids[~gallery][registered]):
        raise ValueError("A registered development probe has no gallery mate")
    genuine = scores[registered][np.arange(registered.sum()),positions]
    ranks = (scores[registered] >= genuine[:,None]).sum(axis=1)
    return scores.max(axis=1), genuine.astype(np.float64), ranks


def choose_direction(fitted, scores):
    selected = scores.astype(np.float64) >= cosine_bound(scores,.10)
    average = fitted[selected].mean(axis=0,dtype=np.float64)
    high = float(np.linalg.norm(average))
    all_length = float(np.linalg.norm(fitted.mean(axis=0,dtype=np.float64)))
    applies = all_length < GATE["max_global_mean_length"] and high >= GATE["min_top10_mean_length"]
    return (average/high).astype(np.float32) if applies else None, dict(
        fit_all_length=all_length,fit_top10_length=high,selected=int(selected.sum()),applies=applies)


def apply_direction(vectors, axis):
    result = vectors-(vectors @ axis)[:,None]*axis
    norms = np.linalg.norm(result,axis=1,keepdims=True)
    if (norms <= 0).any():
        raise ValueError("Projection leaves a zero-vector embedding")
    return result/norms


def evaluate_development(vectors, rows):
    roles = np.array([row[0] for row in rows])
    ids = np.array([row[1] for row in rows])
    query_roles = roles[roles != "gallery"]
    direction = roles == DEV_UNKNOWN_ROLES[0]
    fit,safety,audit = (query_roles == role for role in DEV_UNKNOWN_ROLES[1:])
    unknown = np.isin(query_roles,DEV_UNKNOWN_ROLES)
    best,genuine,ranks = template_scores(vectors,roles,ids)
    axis, evidence = choose_direction(vectors[direction],best[query_roles==DEV_UNKNOWN_ROLES[0]])
    conditions = {"raw":None,"auto_gate":axis}
    results, selected_hits = [], {}
    for variant, u in conditions.items():
        sent = vectors if u is None else apply_direction(vectors,u)
        if u is not None:
            best,genuine,ranks = template_scores(sent,roles,ids)
        negatives = best[unknown]
        unknown_vectors = sent[roles != "gallery"][unknown]
        high = negatives.astype(np.float64) >= cosine_bound(negatives,.10)
        # This cohort influences neither the projection nor either threshold fit.
        for target in TARGETS:
            tau = safe_boundary(best[fit],best[safety],target)
            hits = (ranks<=20)&(genuine>=tau)
            fp = int((best[audit].astype(np.float64)>=tau).sum())
            tp = int(hits.sum())
            results.append(dict(variant=variant,target=target,threshold=tau,tp=tp,fp=fp,registered=len(hits),
                non_mated=int(audit.sum()),tpir=tp/len(hits),realized_fpir=fp/int(audit.sum()),
                fit_fpir=float((best[fit].astype(np.float64)>=tau).mean()),
                safety_fpir=float((best[safety].astype(np.float64)>=tau).mean()),
                rank1=int((ranks==1).sum()),top20=int((ranks<=20).sum()),
                rank_fail=int((ranks>20).sum()),threshold_fail=int(((ranks<=20)&~hits).sum()),
                unknown_ge_095=int((negatives>=.95).sum()),
                unknown_all_length=float(np.linalg.norm(unknown_vectors.mean(axis=0,dtype=np.float64))),
                unknown_top10_length=float(np.linalg.norm(unknown_vectors[high].mean(axis=0,dtype=np.float64))),
                transformed=u is not None,**{f"direction_{k}":v for k,v in evidence.items()}))
            if target == .10:
                selected_hits[variant] = hits.tolist()
    return results,selected_hits


@torch.inference_mode()
def extract(backbone,pixels,batch=128):
    backbone.eval()
    output = []
    for start in range(0,len(pixels),batch):
        x = torch.from_numpy(np.array(pixels[start:start+batch],copy=True)).cuda().permute(0,3,1,2)
        y = backbone((x.float()-127.5)/128.)
        z = torch.nn.functional.normalize(y,dim=1).cpu().numpy()
        if not np.isfinite(z).all() or not np.allclose(np.linalg.norm(z,axis=1),1.,atol=1e-5):
            raise ValueError("Nonfinite or zero development embedding")
        output.append(z)
    return np.concatenate(output)


def prepare_geometry(source, rows, folder, policy, keep, label):
    if policy != "pfld_5pt_fallback":
        return np.stack([aspect_pad(decode(source/r[3])) if policy=="aspect_pad"
                         else pilot._pixels(source/r[3]) for r in rows]) if label.endswith("dev") else None
    folder.mkdir(parents=True,exist_ok=True)
    plan = dict(cohort_sha256=digest(rows),pfld=PFLD_SHA,geometry=GEOMETRY,keep_raw_results=keep)
    bind_json(folder/f"{label}_plan.json",plan)
    receipt = folder/f"{label}_geometry.json"
    output = folder/f"{label}.npy"
    if receipt.exists():
        saved = read_json(receipt)
        if saved["plan_sha256"]!=digest(plan) or compute_sha256(output)!=saved["pixels_sha256"]:
            raise ValueError("Prepared geometry receipt mismatch")
        return np.load(output,mmap_mode="r") if label.endswith("dev") else output
    needed = len(rows)*112*112*3 + 4096
    if shutil.disk_usage(folder).free < needed:
        raise OSError(f"Insufficient geometry scratch space for {needed} bytes")
    from collections import Counter, defaultdict
    from concurrent.futures import ThreadPoolExecutor

    tally = defaultdict(Counter)
    model = pfld_model()
    partial = output.with_suffix(".partial.npy")
    array = np.lib.format.open_memmap(partial,mode="w+",dtype=np.uint8,shape=(len(rows),112,112,3))
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for start in range(0,len(rows),128):
                images = list(pool.map(decode,[source/r[3] for r in rows[start:start+128]]))
                aligned = align_batch(model,images)
                array[start:start+len(images)] = [item[0] for item in aligned]
                for image,(_,reason) in zip(images,aligned,strict=True):
                    tally[size_bin(image)][reason] += 1
                    tally["all"][reason] += 1
                if (start//128)%128 == 0:
                    print(f"{label} PFLD {start+len(images)}/{len(rows)}",flush=True)
        array.flush()
    finally:
        array._mmap.close()
    partial.replace(output)
    summary = {}
    for group,counter in tally.items():
        n = sum(counter.values())
        summary[group] = dict(images=n,reasons=dict(counter),aligned=counter["aligned"],
                              fallback=n-counter["aligned"],align_rate=counter["aligned"]/n,
                              fallback_rate=(n-counter["aligned"])/n)
    write_json(receipt,dict(plan_sha256=digest(plan),pixels_sha256=compute_sha256(output),summary=summary))
    return np.load(output,mmap_mode="r") if label.endswith("dev") else output


def checkpoint(folder, epoch):
    return folder / f"epoch_{epoch:02d}.pt"


def save_epoch(folder, model, opt, state, plan_hash):
    epoch = state["epochs"][-1]["epoch"]
    path = checkpoint(folder,epoch)
    temp = path.with_suffix(".tmp")
    torch.save(dict(epoch=epoch,plan_sha256=plan_hash,model=model.state_dict(),
                    optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),
                    numpy_rng=np.random.get_state()),temp)
    temp.replace(path)
    receipt = dict(file=path.name,sha256=compute_sha256(path))
    state["checkpoints"][str(epoch)] = receipt
    state["latest"] = receipt
    write_json(folder/"progress.json",state)


def restore_model(model,opt,folder,receipt,expected_plan,epoch):
    file = folder/receipt["file"]
    if compute_sha256(file)!=receipt["sha256"]:
        raise ValueError(f"Checkpoint does not match receipt: {file}")
    state = load_checkpoint(str(file))
    if (state["plan_sha256"],state["epoch"])!=(expected_plan,epoch):
        raise ValueError(f"Checkpoint has another run plan or epoch: {file}")
    model.load_state_dict(state["model"],strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])


def arm_settings(head, classes, images, config, end):
    return dict(clean.recipe("finetune"), **{
        **clean.HEAD_OPTIONS[head], "head":head, "classes":classes, "images":images, "epochs":end,
        "backbone_lr":config[1],
    })


def train_one(folder, source, rows, head, name, config, parent, *, end, keep,
              stage, pixels=None, dev=None, warmup=None):
    folder.mkdir(parents=True,exist_ok=True)
    classes = len({r[1] for r in rows})
    settings = arm_settings(head,classes,len(rows),config,end)
    plan = dict(parent_sha256=PARENT_SHA,roles_sha256=pilot.ROLES_SHA256,
                cohort_sha256=digest(rows),stage=stage,head=head,arm=name,recipe=settings,
                geometry=config[0],degradation=DEGRADATION if config[2] else None,
                implementation=clean.files_for_protocol(),study_code_sha256=compute_sha256(__file__),
                keep_raw_results=keep,seed=SEED,
                warmup_source=str(warmup) if warmup is not None else None,**use_cuda())
    bind_json(folder/"plan.json",plan)
    plan_hash = digest(plan)
    state = dict(plan_sha256=plan_hash,epochs=[],checkpoints={},latest=None)
    if (folder/"COMPLETED").exists():
        state = read_json(folder/"progress.json")
        if (state["plan_sha256"]!=plan_hash or len(state["epochs"])!=end
                or (folder/"COMPLETED").read_text().strip()!=compute_sha256(folder/"progress.json")):
            raise ValueError("Completed training arm has inconsistent lineage")
        last = state["latest"]
        if compute_sha256(folder/last["file"])!=last["sha256"]:
            raise ValueError("Completed training checkpoint differs")
        return state
    set_seed(SEED)
    model = clean.make_model("finetune",settings,parent)
    optimizer = clean.optimizer_for(model,"finetune",settings)
    if (folder/"progress.json").exists():
        state = read_json(folder/"progress.json")
        if state["plan_sha256"] != plan_hash:
            raise ValueError("Interrupted state refers to different settings")
        restore_model(model,optimizer,folder,state["latest"],plan_hash,state["epochs"][-1]["epoch"])
    elif warmup is not None:
        origin = read_json(warmup/"progress.json")
        restore_model(model,optimizer,warmup,origin["checkpoints"]["3"],origin["plan_sha256"],3)
        state["epochs"] = origin["epochs"][:3]
        state["warmup_checkpoint_sha256"] = origin["checkpoints"]["3"]["sha256"]
        save_epoch(folder,model,optimizer,state,plan_hash)
    loader = torch.utils.data.DataLoader(
        TrainingDataset(source,rows,config[0],config[2],pixels),
        batch_sampler=EpochBatchSampler(len(rows),settings["batch"],SEED),
        num_workers=4,prefetch_factor=4,pin_memory=True,persistent_workers=True,
        multiprocessing_context="spawn",worker_init_fn=initialize_worker,
        generator=torch.Generator().manual_seed(SEED))
    for epoch in range(len(state["epochs"])+1,end+1):
        start = time.perf_counter()
        print(f"{stage} {head} {name}: epoch {epoch}/{end}",flush=True)
        epoch_settings = settings if epoch>3 else dict(settings,backbone_lr=1e-4)
        group = optimizer.param_groups[2]
        parameters = group["params"]
        freeze = config[1]==0. and epoch>3
        if freeze:
            for parameter in parameters:
                parameter.requires_grad_(False)
                parameter.grad = None
            group["params"] = []
        try:
            loss = clean.train_epoch(model,optimizer,"finetune",epoch_settings,loader,epoch)
        except FloatingPointError as error:
            write_json(folder/"health_failure.json",dict(epoch=epoch,detail=str(error),finite=False))
            raise
        finally:
            group["params"] = parameters
        row = dict(epoch=epoch,loss=loss,finite=math.isfinite(loss),seconds=time.perf_counter()-start,
                   lrs=[g["lr"] for g in optimizer.param_groups],
                   feature_frozen=bool(not any(p.requires_grad for p in parameters)),
                   output_bias_zero=bool(model.backbone.bn.bias.detach().count_nonzero().item()==0))
        if not row["output_bias_zero"]:
            raise ValueError("Output BN bias escaped the frozen clean_v3 contract")
        if dev is not None and epoch in MILESTONES:
            vectors = extract(model.backbone,dev[0])
            row["development"],row["paired_hits"] = evaluate_development(vectors,dev[1])
            if keep:
                np.save(folder/f"epoch_{epoch:02d}_dev.npy",vectors)
        state["epochs"].append(row)
        save_epoch(folder,model,optimizer,state,plan_hash)
        if not keep:
            for key in list(state["checkpoints"]):
                old_epoch = int(key)
                if old_epoch != epoch and old_epoch not in MILESTONES:
                    (folder/state["checkpoints"][key]["file"]).unlink(missing_ok=True)
                    del state["checkpoints"][key]
            write_json(folder/"progress.json",state)
        print(f"{stage} {head} {name}: finished epoch {epoch}, loss {loss:.4f}, {row['seconds']:.1f}s",flush=True)
    (folder/"COMPLETED").write_text(compute_sha256(folder/"progress.json")+"\n",encoding="utf-8")
    return state


def run_development(folder,keep):
    parent = frozen_parent()
    source, rows, dev, provenance = dev_cohort()
    policies = {value[0] for value in ARMS.values()}
    # Fixed split and methods are persisted before any validation score is observed.
    bind_json(folder/"development_plan.json",dict(
        parent=str(PARENT),parent_sha256=PARENT_SHA,cohort=provenance,seed=SEED,gate=GATE,
        unknown_counts=DEV_UNKNOWN_COUNTS,controls=ARMS,geometry=GEOMETRY,degradation=DEGRADATION,
        keep_raw_results=keep,runtime=use_cuda(),train_images=len(rows),
        development_images=len(dev),planned_fixed_epoch=MILESTONES,
        official_calibration_images_opened=False,official_test_images_opened=False))
    for policy in sorted(policies,key=lambda name: (name!="resize_only",name)):
        arms = [name for name,setting in ARMS.items() if setting[0]==policy]
        geometry_folder = folder/"geometry"
        dev_pixels = prepare_geometry(source,dev,geometry_folder,policy,keep,"stage1_dev")
        train_pixels = prepare_geometry(source,rows,geometry_folder,policy,keep,"stage1_train")
        for name in arms:
            for head in HEADS:
                root = folder/"development"/head
                warmup = root/C0 if name.startswith(("A2","A3")) else None
                train_one(root/name,source,rows,head,name,ARMS[name],parent,end=40 if name==C0 else 10,
                          keep=keep,stage="development",pixels=train_pixels,dev=(dev_pixels,dev),warmup=warmup)
        if getattr(dev_pixels,"_mmap",None) is not None:
            dev_pixels._mmap.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("development",))
    parser.add_argument("--keep-raw-results",action="store_true",default=KEEP_RAW_RESULTS)
    args = parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with artifact_lock(WORK/args.phase):
        run_development(WORK,args.keep_raw_results)


if __name__ == "__main__":
    main()
