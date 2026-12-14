"""Freeze the two completed development controls before the main campaign cleans scratch."""
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp

from . import survface_clean_v3_controls as d
from .checkpoint_manager import compute_sha256, load_checkpoint
from .shared_storage import artifact_lock

ROOT = Path("F:/models/facex/diagnostics/survface_recipe_timing_v1/adaface-s8972-v1")
BASE = d.C0
DEG = "B3_lowres_degradation_aug"
INPUT_HASHES = {
    BASE: "2d48bf8dcdc016e2954f42cdf885b25c4755e568e2dd6675297a6d55277fe10a",
    DEG: "1d330bbd163188a0a612c52c0685d0ae7d58dd6282fe30e3d1cf4736ce5db474",
}
DEV_MANIFEST = "60660dc534a250c576ae8595dd4ccdb8013bc6ae67e52976120b48ee247e8d45"
AUDIT = "00782acd749b9b455e192920df26cb980246eb05914897a15eca1a3715e21132"


def require_hash(path, expected):
    if compute_sha256(path) != expected:
        raise ValueError(f"Digest differs from the fixed reference: {path}")


def verify_inputs(folder):
    require_hash(folder/"manifest.json", (folder/"COMPLETED").read_text().strip())
    record = d.read_json(folder/"manifest.json")
    if record["status"] != "completed" or record["source"] != str(d.WORK):
        raise ValueError("Not the fixed development study")
    for name, meta in record["files"].items():
        require_hash(folder/name, meta["sha256"])
    require_hash(folder/"development_manifest.json", DEV_MANIFEST)
    require_hash(folder/"development_byte_audit.json", AUDIT)
    require_hash(folder/"development_plan.json", d.read_json(folder/"development_manifest.json")["development_plan_sha256"])
    audit = d.read_json(folder/"development_byte_audit.json")
    plan = d.read_json(folder/"development_plan.json")
    if (audit["status"] != "passed" or any(audit["cross_role_duplicate_bytes"].values())
            or audit["cohort_sha256"] != plan["cohort"]["cohort_sha256"]):
        raise ValueError("Invalid development audit")
    require_hash(d.PARENT, d.PARENT_SHA)
    for name, pinned in INPUT_HASHES.items():
        arm = folder/name
        require_hash(arm/"progress.json", pinned)
        params = d.read_json(arm/"plan.json")
        state = d.read_json(arm/"progress.json")
        if (state["plan_sha256"] != d.digest(params) or params["parent_sha256"] != d.PARENT_SHA
                or params["implementation"] != d.clean.files_for_protocol()
                or params["head"] != "adaface" or params["stage"] != "development"
                or params["seed"] != d.SEED or params["arm"] != name):
            raise ValueError("Source checkpoint contract changed")
        require_hash(d.__file__, params["study_code_sha256"])
        for epoch in d.MILESTONES if name == BASE else d.EARLY:
            saved = state["checkpoints"][str(epoch)]
            require_hash(arm/saved["file"], saved["sha256"])
    return record


def prepare():
    final = ROOT/"inputs"
    with artifact_lock(final):
        if final.exists():
            return verify_inputs(final)
        if shutil.disk_usage(ROOT).free < 2 << 30:
            raise OSError("Less than 2 GiB available for the checkpoint snapshot")
        dev = d.WORK/"development_results"
        require_hash(dev/"manifest.json", DEV_MANIFEST)
        if (dev/"COMPLETED").read_text().strip() != DEV_MANIFEST:
            raise ValueError("Missing or mismatched development completion")
        work = Path(mkdtemp(prefix=".inputs-", dir=ROOT))
        shutil.copyfile(dev/"manifest.json", work/"development_manifest.json")
        for name in ("development_plan.json", "development_byte_audit.json"):
            shutil.copyfile(d.WORK/name, work/name)
        for name, pin in INPUT_HASHES.items():
            source = d.WORK/"development"/"adaface"/name
            require_hash(source/"progress.json", pin)
            if (source/"COMPLETED").read_text().strip() != pin:
                raise ValueError("Unsealed baseline")
            out = work/name
            out.mkdir()
            for meta in ("plan.json", "progress.json", "COMPLETED"):
                shutil.copyfile(source/meta, out/meta)
            state = d.read_json(out/"progress.json")
            for epoch, saved in state["checkpoints"].items():
                path = out/saved["file"]
                shutil.copyfile(source/saved["file"], path)
                require_hash(path, saved["sha256"])
                payload = load_checkpoint(str(path))
                if (payload["epoch"] != int(epoch) or payload["plan_sha256"] != state["plan_sha256"]
                        or not all(k in payload for k in ("model", "optimizer", "torch_rng", "cuda_rng",
                                                           "python_rng", "numpy_rng"))):
                    raise ValueError(f"Invalid recovery checkpoint: {path}")
                del payload
        files = {p.relative_to(work).as_posix(): dict(bytes=p.stat().st_size, sha256=compute_sha256(p))
                 for p in work.rglob("*") if p.is_file()}
        d.write_json(work/"manifest.json", dict(status="completed", source=str(d.WORK), files=files,
                     role="Fixed inputs for independent AdaFace development ablations"))
        (work/"COMPLETED").write_text(compute_sha256(work/"manifest.json")+"\n", encoding="utf-8")
        verify_inputs(work)
        os.rename(work, final)
        return verify_inputs(final)


if __name__ == "__main__":
    snapshot = prepare()
    print(ROOT/"inputs", len(snapshot["files"]), sum(v["bytes"] for v in snapshot["files"].values()))
