"""MANIFEST.json and .READY: the one description of a finished bison-1 artifact directory.

Both the quantizer (bison.quant) and the artifact manager (bison.artifact) write and check artifacts through this
module, so there is a single schema and a single owner of the two files:

  MANIFEST.json   what the artifact is (id, precision, source revision) and every file in it with its size and,
                  unless hashing was skipped, its SHA-256.
  .READY          written last. It repeats the identity and pins the manifest by its SHA-256, so a directory that
                  was built for another id, preset or source revision, or whose manifest changed afterwards, is
                  never taken for a cache hit.

Standard library only: the weights init container checks a cached artifact without importing torch.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

SCHEMA_VERSION = 2
MANIFEST_NAME = "MANIFEST.json"
READY_NAME = ".READY"
CONTROL_FILES = (MANIFEST_NAME, READY_NAME)
PARTIAL_SUFFIX = ".partial"
CHUNK = 8 * 2**20

Progress = Callable[[int, int], None]


class ManifestError(Exception):
    """The directory is not the artifact that was asked for."""


def default_artifact_id(path: str | Path) -> str:
    """The id a directory is built for: its name, without the `.partial` suffix of a staging directory."""
    name = Path(path).name
    return name[: -len(PARTIAL_SUFFIX)] if name.endswith(PARTIAL_SUFFIX) else name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def artifact_files(root: Path) -> list[Path]:
    """Every file of the artifact, sorted by relative path, without the two control files."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            if fn in CONTROL_FILES or fn.endswith(".tmp"):
                continue
            out.append(Path(dirpath) / fn)
    return sorted(out, key=lambda p: p.relative_to(root).as_posix())


def build_manifest(root: Path, *, artifact_id: str, precision: str, source_rev: str | None = None,
                   source_repo: str | None = None, compute_sha256: bool = True,
                   progress: Progress | None = None) -> dict:
    """The manifest of `root` as it is on disk now (nothing is written)."""
    files = artifact_files(root)
    total = sum(p.stat().st_size for p in files)
    records, done = [], 0
    for p in files:
        size = p.stat().st_size
        rec: dict = {"path": p.relative_to(root).as_posix(), "size": size}
        if compute_sha256:
            rec["sha256"] = sha256_file(p)
        records.append(rec)
        done += size
        if progress is not None:
            progress(done, total)
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_id": artifact_id,
        "precision": precision,
        "source_repo": source_repo or "",
        "source_rev": source_rev or "",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": bool(compute_sha256),
        "total_bytes": total,
        "file_count": len(records),
        "files": records,
    }


def write_manifest(root: Path, manifest: dict) -> Path:
    path = root / MANIFEST_NAME
    _write_atomic(path, json.dumps(manifest, indent=2) + "\n")
    return path


def read_manifest(root: Path) -> dict:
    path = root / MANIFEST_NAME
    if not path.is_file():
        raise ManifestError(f"no {MANIFEST_NAME} in {root}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ManifestError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        got = manifest.get("schema_version") if isinstance(manifest, dict) else None
        raise ManifestError(f"{path} has schema_version {got!r}, this build reads {SCHEMA_VERSION} "
                            f"(seal the directory again with `python -m bison.artifact seal`)")
    if not isinstance(manifest.get("files"), list) or not manifest["files"]:
        raise ManifestError(f"{path} lists no files")
    return manifest


def manifest_sha256(root: Path) -> str:
    return sha256_file(root / MANIFEST_NAME)


def write_ready(root: Path, manifest: dict | None = None) -> dict:
    """Write .READY for the manifest on disk. Call it last: it pins that manifest by hash."""
    manifest = manifest if manifest is not None else read_manifest(root)
    ready = {
        "schema_version": SCHEMA_VERSION,
        "artifact_id": manifest["artifact_id"],
        "precision": manifest["precision"],
        "source_rev": manifest.get("source_rev") or "",
        "manifest_sha256": manifest_sha256(root),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_atomic(root / READY_NAME, json.dumps(ready, indent=2) + "\n")
    return ready


def read_ready(root: Path) -> dict | None:
    """The .READY record, or None when it is missing or in the old one-line format (a bare artifact id)."""
    path = root / READY_NAME
    if not path.is_file():
        return None
    try:
        ready = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    if not isinstance(ready, dict) or ready.get("schema_version") != SCHEMA_VERSION:
        return None
    return ready


def seal(root: Path, *, artifact_id: str, precision: str, source_rev: str | None = None,
         source_repo: str | None = None, compute_sha256: bool = True, progress: Progress | None = None) -> dict:
    """Write MANIFEST.json and then .READY for a complete artifact directory. Every other file must already be in
    place: a file added later is not in the manifest."""
    stale = root / READY_NAME
    if stale.exists():
        stale.unlink()
    manifest = build_manifest(root, artifact_id=artifact_id, precision=precision, source_rev=source_rev,
                              source_repo=source_repo, compute_sha256=compute_sha256, progress=progress)
    write_manifest(root, manifest)
    write_ready(root, manifest)
    return manifest


def check_identity(manifest: dict, *, artifact_id: str | None = None, precision: str | None = None,
                   source_rev: str | None = None) -> None:
    """Raise unless the manifest is for this id, precision and source revision (None or "" skips a check)."""
    for field, want in (("artifact_id", artifact_id), ("precision", precision), ("source_rev", source_rev)):
        if want and manifest.get(field) != want:
            raise ManifestError(f"{field} is {manifest.get(field)!r}, expected {want!r}")


def check_ready(root: Path, manifest: dict) -> dict:
    """Raise unless .READY belongs to exactly this manifest."""
    ready = read_ready(root)
    if ready is None:
        raise ManifestError(f"no current {READY_NAME} in {root} (missing, or written by an older build)")
    for field in ("artifact_id", "precision", "source_rev"):
        if (ready.get(field) or "") != (manifest.get(field) or ""):
            raise ManifestError(f"{READY_NAME} {field} is {ready.get(field)!r}, the manifest says "
                                f"{manifest.get(field)!r}")
    if ready.get("manifest_sha256") != manifest_sha256(root):
        raise ManifestError(f"{MANIFEST_NAME} changed after {READY_NAME} was written")
    return ready


def check_files(root: Path, manifest: dict, *, check_sha256: bool = False, progress: Progress | None = None) -> int:
    """Raise unless every listed file is present with its size (and hash). Returns the bytes checked."""
    records = manifest["files"]
    if check_sha256 and not all(r.get("sha256") for r in records):
        raise ManifestError(f"{MANIFEST_NAME} has no SHA-256 for some files, so they cannot be verified")
    total = sum(int(r.get("size") or 0) for r in records)
    done = 0
    for rec in records:
        rel = rec.get("path")
        if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ManifestError(f"bad manifest path {rel!r}")
        p = root / rel
        if not p.is_file():
            raise ManifestError(f"missing file: {rel}")
        size = p.stat().st_size
        if size != int(rec.get("size", -1)):
            raise ManifestError(f"size mismatch for {rel}: expected {rec.get('size')}, got {size}")
        if check_sha256:
            digest = sha256_file(p)
            if digest != rec["sha256"]:
                raise ManifestError(f"sha256 mismatch for {rel}: expected {rec['sha256']}, got {digest}")
        done += size
        if progress is not None:
            progress(done, total)
    return done


def verify(root: Path, *, artifact_id: str | None = None, precision: str | None = None,
           source_rev: str | None = None, check_sha256: bool = False, require_ready: bool = True,
           progress: Progress | None = None) -> dict:
    """Check a whole artifact directory and return its manifest. Raises ManifestError with the first problem."""
    if not root.is_dir():
        raise ManifestError(f"directory does not exist: {root}")
    manifest = read_manifest(root)
    check_identity(manifest, artifact_id=artifact_id, precision=precision, source_rev=source_rev)
    if require_ready:
        check_ready(root, manifest)
    check_files(root, manifest, check_sha256=check_sha256, progress=progress)
    return manifest


def quant_precision(root: str | Path) -> str | None:
    """The precision a weights directory really holds, from its quant.json: a Format-3 preset (`fp8_mix`,
    `fp8_fast`, `q8_exact`), `q<bits>` for a Format-2 codebook, `bf16` for a released checkpoint without
    quant.json, None when the directory holds no weights at all."""
    d = Path(root)
    q = d / "quant.json"
    if q.is_file():
        meta = json.loads(q.read_text(encoding="utf-8"))
        return meta.get("preset") or f"q{meta['bits']}"
    if (d / "model.safetensors.index.json").is_file() or (d / "model.safetensors").is_file():
        return "bf16"
    return None


def throttled(log_fn: Callable[[str], None], label: str, every_s: float = 10.0) -> Progress:
    """A progress callback that logs at most every `every_s` seconds, with rate and time left."""
    t0 = time.monotonic()
    last = [t0]

    def report(done: int, total: int) -> None:
        now = time.monotonic()
        if now - last[0] < every_s:
            return
        last[0] = now
        rate = done / max(now - t0, 1e-6)
        left = (total - done) / rate if rate > 0 else 0.0
        log_fn(f"{label}: {done / 2**30:.2f} / {total / 2**30:.2f} GiB ({100.0 * done / max(total, 1):.0f}%), "
               f"{rate / 2**20:.0f} MiB/s, {left:.0f}s left")

    return report
