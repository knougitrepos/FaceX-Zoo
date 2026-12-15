"""Portable validation of clean_v3 inputs without changing the pinned trainers."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys
from tempfile import NamedTemporaryFile
import time

import cv2
import numpy as np

from . import clean_benchmarks as panels
from . import clean_training as clean
from .checkpoint_manager import compute_sha256 as sha
from .reproduction_provenance import kst_now_iso, write_provenance


def _parse_recorded_path(raw: str) -> PureWindowsPath | PurePosixPath:
    text = str(raw)
    if (len(text) >= 2 and text[1] == ":" and text[0].isalpha()) or text.startswith("\\\\") or "\\" in text:
        return PureWindowsPath(text)
    if text.startswith("/"):
        return PurePosixPath(text)
    return PureWindowsPath(text) if os.name == "nt" else PurePosixPath(text)


def _same_location(current_root: Path, recorded: PureWindowsPath | PurePosixPath) -> bool:
    resolved_current = Path(current_root).resolve()
    if os.name == "nt" and isinstance(recorded, PureWindowsPath):
        candidate = Path(str(recorded))
        if candidate.exists():
            return PureWindowsPath(resolved_current) == PureWindowsPath(candidate.resolve())
        return PureWindowsPath(resolved_current) == recorded
    if os.name != "nt" and isinstance(recorded, PurePosixPath):
        return PurePosixPath(resolved_current) == recorded
    return False


def check_panels(root, expected):
    root = Path(root).resolve()
    sdk = Path(__file__).resolve().parents[2] / "face_sdk"
    panels.checked(sdk / "models/face_alignment/face_alignment_1.0/face_landmark_pfld.pkl",
                   panels.SOURCES["tinyface"][1])
    eyes = panels.checked(root / "SCface_database/all.txt", panels.SOURCES["scface"][1])
    names = {line.split()[0] for line in eyes.read_text().splitlines() if len(line.split()) >= 5}
    paths, _ = panels.lfw_pairs(root)
    counts = {"lfw": len(paths)}
    for dataset in ("scface", "tinyface"):
        base, records = panels.evaluation_rows(root, dataset)
        images = [base / r["image_path"] for r in records]
        if dataset == "scface" and any(p.stem not in names for p in images):
            raise ValueError("Missing diagnostic eye coordinates")
        counts[dataset] = len(images)
        paths.extend(images)
    digest = hashlib.sha256()
    with ThreadPoolExecutor(6) as workers:
        for checksum in workers.map(sha, paths):
            digest.update(bytes.fromhex(checksum))
    if (expected["raw_images_sha256"] != digest.hexdigest() or counts != expected["unique_images"]
            or expected["lfw_alignment"] != panels.LFW_ALIGNMENT):
        raise ValueError("Parent diagnostic images or alignment changed")
    return counts


def check_policy(report, reference):
    policy = dict(report["policy"])
    expected = dict(reference["alignment"])
    for item in (policy, expected):
        archive = _parse_recorded_path(item.pop("landmark_archive"))
        if archive.parts[-3:] != ("VGGFace2", "meta", "bb_landmark.tar.gz"):
            raise ValueError("Unexpected landmark archive path")
    if policy != expected or report["source_list_sha256"] != reference["official_list_sha256"]:
        raise ValueError("VGGFace2 landmark policy or official roster changed")


def verify_rows(folder, recorded_root, reference, *, check_images=False, output=None):
    """Reconstruct the original Windows CRLF records byte for byte, changing only root prefixes."""
    folder = Path(folder).resolve()
    recipe = reference["parent"]
    original = PureWindowsPath(reference["historical_data_root"])
    recorded = (recorded_root if isinstance(recorded_root, (PureWindowsPath, PurePosixPath))
                else _parse_recorded_path(str(recorded_root)))
    path_cls = type(recorded)
    raw = recorded / "VGGFace2/extracted/official_train_v1"
    prepared = recorded / recipe["prepared"]
    manifest_hash = hashlib.sha256()
    list_hash = hashlib.sha256()
    count = 0
    with (folder / "manifest.jsonl").open(encoding="utf-8", newline=None) as records, \
            (folder / "train_list.txt").open(encoding="utf-8", newline=None) as listing:
        for index, (line, label_line) in enumerate(zip(records, listing, strict=True)):
            row = json.loads(line)
            path, label = label_line.rstrip("\r\n").rsplit(" ", 1)
            src = path_cls(row["source"]).relative_to(raw)
            dst = path_cls(row["output"]).relative_to(prepared)
            if (".." in src.parts or ".." in dst.parts or row["index"] != index
                    or row["status"] != "prepared" or str(row["label"]) != label
                    or path != (prepared / dst).as_posix()):
                raise ValueError(f"Invalid VGGFace2 source, label or order at {index}")
            rel_src = PureWindowsPath(*src.parts)
            rel_dst = PureWindowsPath(*dst.parts)
            row["source"] = str(original / "VGGFace2/extracted/official_train_v1" / rel_src)
            row["output"] = str(original / recipe["prepared"] / rel_dst)
            manifest_hash.update((json.dumps(row, ensure_ascii=False) + "\r\n").encode("utf-8"))
            historical = (original / recipe["prepared"] / rel_dst).as_posix()
            list_hash.update(f"{historical} {label}\r\n".encode("utf-8"))
            current = folder.joinpath(*dst.parts)
            if check_images:
                if not current.is_file() or sha(current) != row["output_sha256"]:
                    raise ValueError(f"Prepared image bytes differ at {index}")
            if output is not None:
                output.write(f"{current.as_posix()} {label}\n")
            count += 1
    if (count != recipe["images"] or manifest_hash.hexdigest() != recipe["manifest_hash"]
            or list_hash.hexdigest() != recipe["train_hash"]):
        raise ValueError("VGGFace2 relative paths, labels, image hashes or alignment differ")


def vgg_input(root, reference, *, run=None):
    root = Path(root).resolve()
    run = Path(run).resolve() if run is not None else None
    recipe = reference["parent"]
    folder = root / recipe["prepared"]
    report = json.loads((folder / "report.json").read_bytes())
    check_policy(report, reference)
    if (not (folder / "COMPLETED").is_file() or folder.with_name(folder.name + ".lock").exists()
            or not report["completed"] or report["failed"] or report["prepared"] != recipe["images"]):
        raise ValueError("Incomplete VGGFace2 input")
    for name, field in (("manifest.jsonl", "manifest_sha256"), ("train_list.txt", "train_list_sha256")):
        panels.checked(folder / name, report[field])
    recorded = _parse_recorded_path(report["raw_root"]).parents[2]
    listing = folder / "train_list.txt"
    is_exact_historical = (
        isinstance(recorded, PureWindowsPath)
        and recorded == PureWindowsPath(reference["historical_data_root"])
        and report["manifest_sha256"] == recipe["manifest_hash"]
        and report["train_list_sha256"] == recipe["train_hash"]
    )
    if is_exact_historical:
        clean.input_list(root, recipe)
        if run is None:
            return listing
    if run is None or _same_location(root, recorded):
        verify_rows(folder, recorded, reference, check_images=run is not None)
        return listing

    # Copied or cross-OS preparations contain old absolute paths. Keep those artifacts immutable.
    run.mkdir(parents=True, exist_ok=True)
    dest = run / "vgg_train_list.txt"
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".vgg_train_list.",
        suffix=".tmp",
        dir=run,
        delete=False,
    ) as stream:
        temp = Path(stream.name)
        try:
            verify_rows(folder, recorded, reference, check_images=True, output=stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if dest.exists():
                panels.checked(dest, sha(temp))
            else:
                temp.rename(dest)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)
    return dest


def verify_vgg_images(
    root,
    reference,
    *,
    progress_every: int = 5000,
    max_errors: int = 100,
    report_path: Path | None = None,
    stream=None,
    check_decode: bool = False,
) -> dict:
    """Standalone full SHA-256 and corruption check for prepared VGGFace2 images."""
    if max_errors < 0 or progress_every < 0:
        raise ValueError("max_errors and progress_every must be nonnegative")
    if report_path is not None and Path(report_path).exists():
        raise FileExistsError(f"Verification report already exists: {report_path}")
    out_stream = sys.stdout if stream is None else stream
    root = Path(root).resolve()
    recipe = reference["parent"]
    folder = root / recipe["prepared"]
    report = json.loads((folder / "report.json").read_bytes())
    check_policy(report, reference)
    if (not (folder / "COMPLETED").is_file() or folder.with_name(folder.name + ".lock").exists()
            or not report["completed"] or report["failed"] or report["prepared"] != recipe["images"]):
        raise ValueError("Incomplete VGGFace2 input")
    for name, field in (("manifest.jsonl", "manifest_sha256"), ("train_list.txt", "train_list_sha256")):
        panels.checked(folder / name, report[field])

    recorded = _parse_recorded_path(report["raw_root"]).parents[2]
    path_cls = type(recorded)
    original = PureWindowsPath(reference["historical_data_root"])
    raw = recorded / "VGGFace2/extracted/official_train_v1"
    prepared = recorded / recipe["prepared"]
    expected_total = int(recipe["images"])

    manifest_hash = hashlib.sha256()
    list_hash = hashlib.sha256()
    errors: list[dict] = []
    errors_by_reason: Counter[str] = Counter()
    processed = 0
    verified = 0
    started = time.monotonic()

    def record_error(index: int, path_str: str, reason: str, expected_sha: str | None, actual_sha: str | None) -> None:
        errors_by_reason[reason] += 1
        if len(errors) < max_errors:
            errors.append(dict(
                index=index,
                path=path_str,
                reason=reason,
                expected_sha256=expected_sha,
                actual_sha256=actual_sha,
            ))

    with (folder / "manifest.jsonl").open(encoding="utf-8", newline=None) as records, \
            (folder / "train_list.txt").open(encoding="utf-8", newline=None) as listing:
        for index, (line, label_line) in enumerate(zip_longest(records, listing)):
            processed += 1
            if line is None or label_line is None:
                record_error(index, f"row:{index}", "length_mismatch", None, None)
                continue
            try:
                row = json.loads(line)
                path_text, label = label_line.rstrip("\r\n").rsplit(" ", 1)
                src = path_cls(row["source"]).relative_to(raw)
                dst = path_cls(row["output"]).relative_to(prepared)
                if (".." in src.parts or ".." in dst.parts or row["index"] != index
                        or row["status"] != "prepared" or str(row["label"]) != label
                        or path_text != (prepared / dst).as_posix()):
                    raise ValueError("metadata_mismatch")
                rel_src = PureWindowsPath(*src.parts)
                rel_dst = PureWindowsPath(*dst.parts)
                row_norm = dict(row)
                row_norm["source"] = str(original / "VGGFace2/extracted/official_train_v1" / rel_src)
                row_norm["output"] = str(original / recipe["prepared"] / rel_dst)
                manifest_hash.update((json.dumps(row_norm, ensure_ascii=False) + "\r\n").encode("utf-8"))
                historical = (original / recipe["prepared"] / rel_dst).as_posix()
                list_hash.update(f"{historical} {label}\r\n".encode("utf-8"))
                current = folder.joinpath(*dst.parts)
                expected_sha = str(row["output_sha256"])
            except Exception as exc:
                record_error(index, f"row:{index}", f"metadata_error:{type(exc).__name__}", None, None)
                continue

            if not current.is_file():
                record_error(index, current.as_posix(), "missing", expected_sha, None)
            else:
                try:
                    blob = current.read_bytes()
                except OSError:
                    record_error(index, current.as_posix(), "read_error", expected_sha, None)
                else:
                    if not blob:
                        record_error(index, current.as_posix(), "empty_file", expected_sha, None)
                    else:
                        actual_sha = hashlib.sha256(blob).hexdigest()
                        if actual_sha != expected_sha:
                            record_error(index, current.as_posix(), "hash_mismatch", expected_sha, actual_sha)
                        elif check_decode:
                            try:
                                decoded = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
                            except cv2.error:
                                decoded = None
                            if decoded is None or decoded.shape != (112, 112, 3):
                                record_error(index, current.as_posix(), "decode_error", expected_sha, actual_sha)
                            else:
                                verified += 1
                        else:
                            verified += 1

            if progress_every > 0 and (processed % progress_every == 0 or processed == expected_total):
                elapsed = max(time.monotonic() - started, 1e-9)
                rate = processed / elapsed
                remaining = max(expected_total - processed, 0)
                eta = remaining / rate if rate > 0 else 0.0
                pct = 100.0 * processed / max(expected_total, 1)
                print(
                    f"[verify-vgg] {processed}/{expected_total} ({pct:.2f}%) | "
                    f"{rate:.1f} img/s | ETA {eta:.1f}s | errors={sum(errors_by_reason.values())}",
                    file=out_stream,
                    flush=True,
                )

    elapsed = max(time.monotonic() - started, 1e-9)
    manifest_ok = manifest_hash.hexdigest() == recipe["manifest_hash"]
    train_ok = list_hash.hexdigest() == recipe["train_hash"]
    if not manifest_ok:
        record_error(-1, (folder / "manifest.jsonl").as_posix(), "manifest_hash_mismatch",
                     recipe["manifest_hash"], manifest_hash.hexdigest())
    if not train_ok:
        record_error(-1, (folder / "train_list.txt").as_posix(), "train_hash_mismatch",
                     recipe["train_hash"], list_hash.hexdigest())
    if processed != expected_total:
        record_error(-1, folder.as_posix(), "count_mismatch", str(expected_total), str(processed))

    error_count = int(sum(errors_by_reason.values()))
    passed = processed == expected_total and error_count == 0 and manifest_ok and train_ok
    summary = dict(
        schema="vggface2-image-verification-v1",
        status="passed" if passed else "failed",
        full_verification_completed=bool(passed),
        expected_images=expected_total,
        processed_images=processed,
        verified_images=verified,
        error_count=error_count,
        errors_by_reason=dict(errors_by_reason),
        errors=errors,
        errors_truncated=error_count > len(errors),
        elapsed_seconds=round(elapsed, 4),
        images_per_second=round(processed / elapsed, 2),
        manifest_hash_matched=manifest_ok,
        train_hash_matched=train_ok,
        local_manifest_sha256=report["manifest_sha256"],
        local_train_list_sha256=report["train_list_sha256"],
        check_decode=bool(check_decode),
        recorded_at_kst=kst_now_iso(),
    )
    if report_path is not None:
        write_provenance(Path(report_path), summary)
    return summary


@contextmanager
def verified_parent_input(root, reference, run):
    # run_stage has no input hook. Scope the adapter to this notebook subprocess.
    root = Path(root).resolve()
    run = Path(run).resolve()
    listing = vgg_input(root, reference, run=run)
    original = clean.input_list

    def checked_input(requested_root, recipe):
        if Path(requested_root).resolve() != root or recipe != reference["parent"]:
            raise ValueError("Unexpected training input request")
        return listing

    clean.input_list = checked_input
    try:
        yield
    finally:
        clean.input_list = original
