"""Safe Git and runtime provenance capture for SurvFace B3 reproduction."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile
from tempfile import NamedTemporaryFile

from .checkpoint_manager import compute_sha256 as sha

KST = timezone(timedelta(hours=9))
EXCLUDED_BINARY_SUFFIXES = frozenset({
    ".pt", ".pth", ".ckpt", ".bin", ".npy", ".npz", ".tar", ".gz", ".zip", ".7z",
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".sqlite", ".sqlite3", ".db", ".pem", ".key",
})
SENSITIVE_TOKENS = (".env", "secret", "token", "credential", "password", "database.local.yaml", "id_rsa")


def kst_now_iso() -> str:
    return datetime.now(KST).isoformat(timespec="seconds")


def _is_sensitive_path(rel_path: str) -> bool:
    normalized = str(rel_path).replace("\\", "/").strip()
    lower = normalized.lower()
    name = Path(normalized).name.lower()
    if any(tok in lower for tok in SENSITIVE_TOKENS):
        return True
    if name.startswith(".env"):
        return True
    suffix = Path(normalized).suffix.lower()
    if suffix in EXCLUDED_BINARY_SUFFIXES:
        return True
    return False


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _source_bytes(path):
    raw = path.read_bytes()
    if path.suffix == ".ipynb":
        # Cell source alone is stable across notebook autosaves. Never archive execution outputs.
        cells = json.loads(raw)["cells"]
        raw = json.dumps([{"cell_type": c["cell_type"], "source": c["source"]} for c in cells],
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return raw


def _sources(repo, files):
    result = {}
    for item in files:
        path = Path(item).resolve()
        rel = path.relative_to(repo).as_posix()
        if _is_sensitive_path(rel):
            continue
        if path.suffix != ".py" and path.name != "reference_recipe.json" and not (
                path.suffix == ".ipynb" and path.parent.name == "reproduction"):
            continue
        if path.stat().st_size > 8 * 2**20:
            raise ValueError(f"Unexpectedly large reproduction source: {rel}")
        result[rel] = _source_bytes(path)
    return dict(sorted(result.items()))


def _digests(files):
    return {name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()}


def _git_info(repo, files):
    # Only report paths on the explicit source list. Never embed arbitrary working tree patches.
    head = _git(repo, "rev-parse", "HEAD")
    available = head is not None and head.returncode == 0
    tracked_digests = _digests(files)
    exec_digests = {k: v for k, v in tracked_digests.items() if not k.endswith(".ipynb")}
    notebook_digests = {k: v for k, v in tracked_digests.items() if k.endswith(".ipynb")}
    result = dict(repo_name=repo.name, git_available=available, commit_sha=None, branch=None,
                  is_dirty=None, status_short=[], dirty_code_files=[], tracked_file_sha256=tracked_digests,
                  execution_file_sha256=exec_digests, notebook_file_sha256=notebook_digests,
                  diff_stat="", diff_sha256=None, diff_bytes=0, diff_truncated=False,
                  scope="execution_sources", live_integrity_scope="execution_code_and_recipe_only",
                  notebook_representation="cell_type_and_source_only",
                  recorded_at_kst=kst_now_iso())
    if not available:
        return result
    result["commit_sha"] = head.stdout.strip()
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    if branch and branch.returncode == 0:
        result["branch"] = branch.stdout.strip()
    status = _git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames")
    if status is None or status.returncode != 0:
        raise RuntimeError("Unable to record source status")
    lines = [line for line in status.stdout.split("\0") if line]
    relevant = [line for line in lines if line[3:] in files]
    result.update(is_dirty=bool(lines), status_short=relevant,
                  dirty_code_files=[line[3:] for line in relevant])
    tracked = [line[3:] for line in relevant if not line.startswith("??") and not line.endswith(".ipynb")]
    if tracked:
        # HEAD includes index-only edits. Untracked sources are preserved in the snapshot below.
        diff = _git(repo, "diff", "--no-ext-diff", "--no-textconv", "HEAD", "--", *tracked)
        if diff and diff.returncode == 0:
            raw = diff.stdout.encode("utf-8")
            result.update(diff_bytes=len(raw), diff_sha256=hashlib.sha256(raw).hexdigest())
    return result


def collect_git_info(repo_root, tracked_files=None):
    repo = Path(repo_root).resolve()
    return _git_info(repo, _sources(repo, tracked_files or ()))


def capture_sources(repo_root, files, run_dir, label):
    """Preserve the actual allowlisted checkout, including staged and untracked source."""
    repo = Path(repo_root).resolve()
    sources = _sources(repo, files)
    if not sources or not label.isidentifier():
        raise ValueError("Empty or invalid reproduction source selection")
    info = _git_info(repo, sources)
    folder = Path(run_dir) / "source_snapshot"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{label}.zip"
    if not archive.exists():
        with NamedTemporaryFile(dir=folder, prefix=".sources-", suffix=".tmp", delete=False) as f:
            temp = Path(f.name)
        try:
            with ZipFile(temp, "w", compression=ZIP_DEFLATED) as z:
                for name, raw in sources.items():
                    z.writestr(name, raw)
            temp.replace(archive)
        finally:
            temp.unlink(missing_ok=True)
    info["snapshot"] = dict(file=archive.relative_to(run_dir).as_posix(), sha256=sha(archive),
                            bytes=archive.stat().st_size, file_count=len(sources))
    verify_sources(run_dir, info, label, live_repo=repo)
    return info


def verify_sources(run_dir, info, label, *, live_repo=None):
    receipt = info["snapshot"]
    archive = Path(run_dir) / "source_snapshot" / f"{label}.zip"
    hashes = info["tracked_file_sha256"]
    if (receipt.get("file") != f"source_snapshot/{label}.zip" or not hashes
            or receipt.get("file_count") != len(hashes) or not archive.is_file()
            or archive.stat().st_size != receipt.get("bytes") or sha(archive) != receipt.get("sha256")):
        raise ValueError(f"Source snapshot seal mismatch: {label}")
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(hashes) or any(
                member.file_size > 8 * 2**20 or hashlib.sha256(z.read(member)).hexdigest() != hashes[member.filename]
                for member in z.infolist()):
            raise ValueError(f"Source snapshot contents differ: {label}")
    expected_exec = {k: v for k, v in hashes.items() if not k.endswith(".ipynb")}
    expected_nb = {k: v for k, v in hashes.items() if k.endswith(".ipynb")}
    if not expected_exec:
        raise ValueError(f"Source snapshot lacks execution code files: {label}")
    if "execution_file_sha256" in info and info["execution_file_sha256"] != expected_exec:
        raise ValueError(f"Execution file digest map mismatch: {label}")
    if "notebook_file_sha256" in info and info["notebook_file_sha256"] != expected_nb:
        raise ValueError(f"Notebook file digest map mismatch: {label}")
    if live_repo is not None:
        repo = Path(live_repo).resolve()
        live_paths = [repo / key for key in expected_exec]
        if any(not p.is_file() for p in live_paths):
            raise ValueError(f"Execution sources changed since start: {label}")
        if _digests(_sources(repo, live_paths)) != expected_exec:
            raise ValueError(f"Execution sources changed since start: {label}")


def _probe_version(module_name: str, attr: str = "__version__") -> str | None:
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        return None
    val = getattr(mod, attr, None)
    return None if val is None else str(val)


def collect_runtime_info(
    *,
    seed: int | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    settings: dict | None = None,
) -> dict:
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    cudnn_ver = None
    try:
        if torch.backends.cudnn.is_available():
            cudnn_ver = torch.backends.cudnn.version()
    except Exception:
        cudnn_ver = None
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    gpu_count = int(torch.cuda.device_count()) if cuda_ok else 0

    libraries = {
        "opencv": _probe_version("cv2"),
        "numpy": _probe_version("numpy"),
        "faiss": _probe_version("faiss"),
        "pandas": _probe_version("pandas"),
        "scipy": _probe_version("scipy"),
        "sklearn": _probe_version("sklearn"),
        "skimage": _probe_version("skimage"),
        "PIL": _probe_version("PIL"),
        "threadpoolctl": _probe_version("threadpoolctl"),
    }
    return dict(
        recorded_at_kst=kst_now_iso(),
        python_version=platform.python_version(),
        python_full=sys.version,
        platform=platform.platform(),
        os_name=os.name,
        machine=platform.machine(),
        torch=str(torch.__version__),
        cuda_available=cuda_ok,
        cuda_runtime=torch.version.cuda,
        cudnn=cudnn_ver,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        libraries=libraries,
        execution=dict(
            seed=seed,
            batch_size=batch_size,
            device=device if device is not None else (gpu_name if cuda_ok else "cpu"),
            settings=settings or {},
        ),
    )


def write_provenance(path: Path, payload: dict) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
        delete=False,
    ) as stream:
        temp = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp.replace(target)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)
    return sha(target)
