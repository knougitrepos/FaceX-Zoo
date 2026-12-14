"""Detached, single-GPU B3 supervisor. No other model or training scope is dispatchable."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

from . import survface_b3_full_inputs as src
from .shared_storage import artifact_lock


def atomic(path,record):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf8") as f:
        json.dump(record,f,indent=2,ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def last_checkpoint(work):
    progress=work/"B3/progress.json"
    if not progress.is_file():
        return None
    state=src.read(progress)
    receipt=state["latest"]
    epoch=len(state["epochs"])
    file=work/"B3"/f"epoch_{epoch:02d}.pt"
    return dict(epoch=epoch,receipt=receipt,sha256_ok=receipt["file"]==file.name and file.is_file()
                and src.sha(file)==receipt["sha256"],next_training_epoch=epoch+1 if epoch<40 else None)


def worker(args):
    lock=src.read(args.work.with_name(args.work.name+".lock"))
    if lock["pid"]!=os.getppid() or lock["token"]!=os.environ.get("B3_LOCK_TOKEN"):
        raise RuntimeError("B3 child has no valid parent lock")
    if args.worker=="train":
        from .survface_b3_full_train import train
        train(args.work,args.keep_raw_results,args.command=="resume")
    elif args.worker=="evaluate":
        from .survface_b3_full_eval import evaluate
        evaluate(args.work,args.output,args.keep_raw_results)
    else:
        raise ValueError("Unexpected worker")


def run(args):
    work=args.work
    if not (work/"INPUTS_VERIFIED").is_file():
        raise ValueError("Run the input audit first")
    if shutil.disk_usage(work).free<(6 if args.keep_raw_results else 2)*2**30:
        raise OSError("Not enough capacity for this run")
    args.output.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(args.output).free<512*2**20:
        raise OSError("Not enough capacity for the report")
    with artifact_lock(work):
        if (work/"OFFICIAL_COMPLETED.json").exists():
            raise FileExistsError("A sealed report already exists. Do not train or evaluate twice.")
        progress=work/"B3/progress.json"
        done=(work/"B3/COMPLETED").exists()
        if args.command=="run" and (progress.exists() or done):
            raise FileExistsError("Existing training state. Inspect before recovery.")
        if args.command=="resume" and (not progress.is_file() or done):
            raise ValueError("Resume requires verified incomplete B3 training")
        if args.command=="evaluate" and not done:
            raise ValueError("Official evaluation requires completed E40 training")
        lock=src.read(work.with_name(work.name+".lock"))
        record=dict(pid=os.getpid(),start_kst=src.now(),status="running",command=args.command,work=str(work),
                    output=str(args.output),interpreter=sys.executable,keep_raw_results=args.keep_raw_results,
                    supervisor_sha256=src.sha(__file__),phases=[],automatic_retry=False)
        attempt=work/f"attempt-{src.datetime.now(src.KST):%Y%m%d-%H%M%S}-{os.getpid()}.json"
        if attempt.exists():
            raise FileExistsError(attempt)
        env=dict(os.environ,B3_LOCK_TOKEN=lock["token"],PYTHONUTF8="1",PYTHONFAULTHANDLER="1",
                 PYTHONDONTWRITEBYTECODE="1")
        src.log(f"B3 supervisor PID={os.getpid()} {args.command} record={attempt}")
        try:
            for name in (("evaluate",) if args.command=="evaluate" else ("train","evaluate")):
                flags=["--keep-raw-results"] if args.keep_raw_results else []
                command=[sys.executable,"-B","-u","-X","faulthandler","-m","modules.survface_b3_full",
                         args.command,"--work",str(work),"--output",str(args.output),"--worker",name,*flags]
                child=subprocess.Popen(command,env=env,cwd=Path(__file__).resolve().parents[1],
                                       stdin=subprocess.DEVNULL,stdout=sys.stdout,stderr=sys.stderr,
                                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                stage=dict(name=name,pid=child.pid,start_kst=src.now())
                record["phases"].append(stage)
                atomic(attempt,record)
                src.log(f"B3 {name} PID={child.pid} started")
                code=child.wait()
                stage.update(exit_code=code,exit_hex=f"0x{code&0xffffffff:08x}",end_kst=src.now())
                record["last_checkpoint"]=last_checkpoint(work)
                atomic(attempt,record)
                if code:
                    raise RuntimeError(f"{name} stopped: {stage['exit_hex']}, last checkpoint={record['last_checkpoint']}")
                if name=="train" and not (work/"B3/COMPLETED").is_file():
                    raise ValueError("Training ended without a valid completion marker")
                src.log(f"B3 {name} PID={child.pid} exited normally")
            receipt=src.read(work/"OFFICIAL_COMPLETED.json")
            if src.sha(Path(receipt["bundle"])/"manifest.json")!=receipt["manifest_sha256"]:
                raise ValueError("Official result receipt differs")
            record.update(status="completed",receipt=receipt)
        except BaseException:
            record.update(status="failed",error=traceback.format_exc())
            raise
        finally:
            record["end_kst"]=src.now()
            atomic(attempt,record)
        src.log(f"Finished {record['status']} {receipt['bundle']}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("run","resume","evaluate"))
    p.add_argument("--work",type=Path,default=src.WORK)
    p.add_argument("--output",type=Path,default=src.OUTPUT)
    p.add_argument("--keep-raw-results",action="store_true")
    p.add_argument("--worker",choices=("train","evaluate"),help=argparse.SUPPRESS)
    args=p.parse_args()
    args.work=args.work.resolve()
    args.output=args.output.resolve()
    if args.worker:
        worker(args)
    else:
        run(args)


if __name__=="__main__":
    main()

