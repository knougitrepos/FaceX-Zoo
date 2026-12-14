"""Audit and bind the original 5,319-ID training list and unchanged identification test roles."""
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .shared_storage import artifact_lock

WORK = Path("F:/models/facex/diagnostics/survface_b3_5319_v1/adaface-b3-s8972-v1")
OUTPUT = Path("F:/ronbun_results/facex_workflow/derived/survface_b3_5319_v1")
ROOT = Path("F:/face_datasets/QMUL-SurvFace")
PAPER = ROOT/"protocols/paper_baseline_v1/5319_full_fr_v1"
SHARED = ROOT/"protocols/shared_v1/9aeb13b96df3ae0e1912"
PREP = ROOT/"processed/paper_baseline_v1_resize_only"
PARENT = Path("F:/models/facex/clean_ucface/clean_mfn1024_s8972_v3/parent/epoch_24_b12c419fc0a7.pt")
B3 = Path("F:/models/facex/diagnostics/survface_recipe_timing_v1/adaface-s8972-v1/inputs/B3_lowres_degradation_aug/plan.json")
DEV = Path("F:/ronbun_results/facex_workflow/derived/survface_adaface_head_lr_v2/ada-four-61cf26b0db8332394eca")
PINS = {
    PAPER/"protocol.json":"7e47827c469e6393c7b02bf291eb2a7168acc518a08aa5d36b62e22c10d588f2",
    PAPER/"roles.csv":"edc09ab3acfeb0a0be451b8fd619ed26794c1d882874f0e4fba2f67ffe6cf9bd",
    PAPER/"train_list.txt":"2679dff508ee48bfdcf152f782f19759840a2b3d9e8c89f0f9bf05b48751a78b",
    SHARED/"roles.csv":"be171ed212db0c8115230a91d80df9db3a93cd5ea017218626cbc37dcd8dce4c",
    PREP/"train_list.txt":"5bb88f70d3981c2d4c8e4d6ba90c75ddc8d5fc775e0c0b189b397f12a863ece5",
    PREP/"manifest.jsonl":"af7a7954c5cd7474ee55d998c8d55fb3412a4d5a915c994bf35230fea11e4ab5",
    PREP/"report.json":"e4bc9eb13012a630e7e6a33f3256ffe0a6ec3ed41914842b0385f983d05ac110",
    PARENT:"d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c",
    B3:"bd42c71d325df49ba1f751147c8aba859b1c8b52dd0faeef2d413e1dcc49e940",
    DEV/"manifest.json":"cb6eb03d7ef0156e3b9db5734929e40f704ffda27c18ab3d9a2f7a399acfc12c",
}
TEST = {"test_gallery":60294,"test_registered_probe":60423,"test_unknown_probe":121736}
COUNT = 220888
CLASSES = 5319
SEED = 8972
KST = timezone(timedelta(hours=9))


def now():
    return datetime.now(KST).isoformat(timespec="seconds")


def log(text):
    print(f"{now()} {text}",flush=True)


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_pins():
    for path,expected in PINS.items():
        if sha(path)!=expected:
            raise ValueError(f"Input SHA256 mismatch, {path}")
    m=read(DEV/"manifest.json")
    if (m["status"]!="completed" or m["run_uid"]!=DEV.name
            or (DEV/"COMPLETED").read_text().strip()!=PINS[DEV/"manifest.json"]):
        raise ValueError("Development selection source is not sealed")
    for name in ("A_matched_fp.csv","evaluation_plan.json","source_training_plan.json"):
        if sha(DEV/name)!=m["files"][name]["sha256"]:
            raise ValueError("Development reference differs")
    src=read(DEV/"source_training_plan.json")
    b3=read(B3)
    if (src["recipes"]["B3"]!=dict(b3["recipe"],epochs=40) or b3["parent_sha256"]!=PINS[PARENT]
            or src["parent_sha256"]!=PINS[PARENT] or b3["seed"]!=SEED or src["seed"]!=SEED):
        raise ValueError("Original B3/parent recipe mismatch")
    with (DEV/"A_matched_fp.csv").open(encoding="utf-8",newline="") as f:
        prior=[r for r in csv.DictReader(f) if r["arm"]=="B3" and r["epoch"]=="10" and float(r["target"])==.01]
    if len(prior)!=1 or (int(prior[0]["tp"]),int(prior[0]["fp"]))!=(75,10):
        raise ValueError("B3 development selection source changed")
    return {str(path):v for path,v in PINS.items()}


def manifest_rows():
    with (PAPER/"train_list.txt").open(encoding="utf-8") as train, (PREP/"manifest.jsonl").open(encoding="utf-8") as manifest:
        for i,(entry,record) in enumerate(zip(train,manifest,strict=True)):
            path,label=entry.strip().rsplit(" ",1)
            data=json.loads(record)
            if (data["index"]!=i or Path(data["source"])!=ROOT/path or data["label"]!=int(label)
                    or data["status"]!="prepared" or data["transform"]!="resize_only"):
                raise ValueError(f"Original and prepared training lists disagree at {i}")
            yield path,int(label),data["source_sha256"]


def population():
    pins=check_pins()
    protocol=read(PAPER/"protocol.json")
    if (protocol["policy"]!="paper_full_fr_training_v1" or protocol["calibration_unseen_in_fr"] is not False
            or protocol["num_classes"]!=CLASSES or protocol["images"]!=COUNT or not protocol["identity_disjoint"]
            or protocol["train_sha256"]!=PINS[PAPER/"train_list.txt"] or protocol["split_seed"]!=SEED):
        raise ValueError("Full FR scope is not the pinned 5,319-person protocol")
    ids=defaultdict(set)
    counts=Counter()
    fr={}
    panel=[]
    paths=set()
    anonymous=0
    with (PAPER/"roles.csv").open(encoding="utf-8-sig",newline="") as f, (SHARED/"roles.csv").open(encoding="utf-8-sig",newline="") as g:
        for r,s in zip(csv.DictReader(f),csv.DictReader(g),strict=True):
            role,identity,name=r["role"],r["source_identity_id"],r["image_path"]
            if name in paths or ".." in Path(name).parts or Path(name).is_absolute():
                raise ValueError("Repeated path or invalid source identity")
            paths.add(name)
            counts[role]+=1
            if identity:
                ids[role].add(identity)
            elif (role=="test_unknown_probe" and not r["identity_id"]
                  and name.startswith("Face_Identification_Test_Set/unmated_probe/distractors_")):
                anonymous+=1
            else:
                raise ValueError("Missing identity outside the anonymous distractors")
            if role in TEST:
                if r!=s or r["fr_train"]!="0" or not name.startswith("Face_Identification_Test_Set/"):
                    raise ValueError("Test panel differs from the original evaluation")
                panel.append((role,name))
            else:
                if (r["fr_train"]!="1" or not name.startswith(f"training_set/{identity}/")
                        or any(v!=s[k] for k,v in r.items() if k!="fr_train")):
                    raise ValueError("Non-training image in official training roles")
                fr[name]=identity
    train_ids=set(fr.values())
    gallery=ids["test_gallery"]
    unknown=ids["test_unknown_probe"]
    if (len(train_ids)!=CLASSES or len(fr)!=COUNT or len(gallery)!=3000 or len(unknown)!=2319
            or gallery!=ids["test_registered_probe"] or gallery & unknown or (gallery|unknown)&train_ids
            or any(counts[k]!=n for k,n in TEST.items()) or len(panel)!=sum(TEST.values())
            or anonymous!=28476 or len(ids["calibration_fit"]|ids["calibration_safety"])!=1064):
        raise ValueError("Unexpected identities, overlap or panel counts")
    for role,info in protocol["role_counts"].items():
        if (counts[role],len(ids[role]))!=(info["images"],info["identities"]):
            raise ValueError("Role counts differ")
    ordered=protocol["training_identity_ids"]
    if len(ordered)!=CLASSES or set(ordered)!=train_ids:
        raise ValueError("Wrong identity index")
    train,expected=[],[]
    for path,label,digest in manifest_rows():
        identity=fr.pop(path)
        if not 0<=label<CLASSES or ordered[label]!=identity:
            raise ValueError("Class label and identity differ")
        train.append(("train",identity,label,path))
        expected.append(digest)
    if fr or len(train)!=COUNT:
        raise ValueError("Incomplete training")
    meta=dict(pins=pins,policy=protocol["policy"],train_images=len(train),train_ids=CLASSES,roles=protocol["role_counts"],
              test_role_order_matches_shared=True,known_train_test_id_overlap=0,train_test_path_overlap=0,
              anonymous_unmated_included=anonymous,anonymous_identity_overlap="not observable",
              parent_identity_overlap=protocol["parent_identity_overlap"],calibration_in_training=1064,
              independent_calibration=False,training_source="raw training_set crops in paper train_list order")
    return train,expected,panel,meta


def scan(train,expected,panel):
    sources=[("train",r[3]) for r in train]+panel
    hashes=defaultdict(set)
    ordered=defaultdict(hashlib.sha256)
    def measure(item):
        return hashlib.sha256((ROOT/item[1]).read_bytes()).digest()
    with ThreadPoolExecutor(8) as pool:
        for start in range(0,len(sources),2048):
            block=sources[start:start+2048]
            for i,value in enumerate(pool.map(measure,block),start):
                role,name=sources[i]
                if role=="train" and expected[i]!=value.hex():
                    raise ValueError(f"Raw training-file hash changed at row {i} ({name})")
                hashes[role].add(value)
                ordered[role].update(value)
            if start%40960==0:
                log(f"Raw data integrity {start+len(block)}/{len(sources)}")
    return dict(ordered_sha256={k:v.hexdigest() for k,v in ordered.items()},
                distinct_content={k:len(v) for k,v in hashes.items()},
                duplicate_content={a+" vs "+b:len(hashes[a]&hashes[b]) for i,a in enumerate(hashes) for b in list(hashes)[i+1:]},
                checked_images=len(sources),train_source_hashes_matched=COUNT)


def verify_audit(work,meta):
    target=work/"input_audit.json"
    result=read(target)
    if (sha(target)!=(work/"INPUTS_VERIFIED").read_text().strip() or result["status"]!="verified"
            or result["inputs"]!=meta or result["audit_code_sha256"]!=sha(__file__)
            or result["checks"]["train_source_hashes_matched"]!=COUNT
            or result["checks"]["checked_images"]!=COUNT+sum(TEST.values())):
        raise ValueError("Input audit receipt mismatch")
    return result


def audit(work):
    work.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(work).free<2*2**30:
        raise OSError("Insufficient checkpoint space")
    f=work/"input_audit.json"
    log(f"Input audit, PID {os.getpid()}")
    train,expected,panel,meta=population()
    if not (work/"INPUTS_VERIFIED").exists():
        checks=scan(train,expected,panel)
        result=dict(status="verified",checked_kst=now(),inputs=meta,checks=checks,audit_code_sha256=sha(__file__))
        with f.open("x",encoding="utf8") as stream:
            json.dump(result,stream,indent=2,ensure_ascii=False)
        with (work/"INPUTS_VERIFIED").open("x",encoding="utf8") as stream:
            stream.write(sha(f)+"\n")
    log(str(verify_audit(work,meta)["checks"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=WORK)
    args=parser.parse_args()
    with artifact_lock(args.work):
        audit(args.work)

