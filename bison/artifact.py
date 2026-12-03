"""Production artifact manager CLI for bison-1 (K8s init container and bootstrap prefetch).

Manages self-contained model artifacts on local NVMe/EBS (`BISON_MODEL_DIR`, default `/models`):
  Tier 1 (cache hit)        `<target>/.READY` is for this `BISON_ARTIFACT_ID`, `BISON_PRECISION` and
                            `BISON_SOURCE_REV`, pins the `MANIFEST.json` on disk, and every listed file has its
                            size -> exit 0 in under a second
  Tier 2 (pre-built pull)   pull from `BISON_ARTIFACT_S3_URI` (s5cmd / aws s3) or `BISON_ARTIFACT_HF_REPO`. The
                            pulled directory must bring its own MANIFEST.json for this id and precision; one
                            without is refused, never papered over with a manifest generated on the spot
  Tier 3 (build from BF16)  download `BISON_SOURCE_REPO`@`BISON_SOURCE_REV`, run `python -m bison.quant build`,
                            optionally publish to `BISON_PUBLISH_S3_URI`, optionally delete the BF16 source

A build or pull is staged in `<id>.partial` and renamed into place only after it verifies. MANIFEST.json and
.READY are written through bison.manifest, by the quantizer for a quantized build and here for a BF16 one.

Subcommands:
    python -m bison.artifact ensure   # make the active artifact ready (the init container entrypoint)
                                      # --no-build: cache hit or pull only, exit 3 when neither works (used on
                                      # the host by deploy/bootstrap-g6e.sh, which has no GPU stack to build with)
    python -m bison.artifact build    # force a build from the BF16 source
    python -m bison.artifact verify   # check MANIFEST.json, .READY, sizes and SHA-256
    python -m bison.artifact seal     # adopt a complete directory built by an older version (rewrites both files)
    python -m bison.artifact gc       # remove stale staging dirs and old artifacts (keep active + 1 rollback)
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

from . import manifest as mf

try:
    import fcntl
except ImportError:  # Windows / non-POSIX
    fcntl = None

log = logging.getLogger("bison_artifact")

GIB = 2**30
MIB = 2**20
QUANT_PRESETS = ("fp8_mix", "fp8_fast", "q8_exact")  # Format 3, `bison.quant build --preset`
PRECISIONS = QUANT_PRESETS + ("q5", "bf16")
DEFAULT_SOURCE_REPO = "baselabs/bison-1"
DEFAULT_SOURCE_REV = "bf8350b2c59eb6c36e95d02a2af870aec18724a7"
DEFAULT_ARTIFACT_ID = "bison-1-fp8-mix"

# Metadata/tokenizer/config files a quantized artifact needs, copied in before the quantizer seals it
METADATA_PATTERNS = (
    "config.json",
    "generation_config.json",
    "calibration.json",
    "REVISION",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "processor_config.json",
    "preprocessor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
)


class NothingPulled(Exception):
    """`ensure --no-build`: the artifact is not cached, could not be pulled, and building was ruled out."""


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _fmt_bytes(n: int) -> str:
    if n >= GIB:
        return f"{n / GIB:.2f} GiB"
    if n >= MIB:
        return f"{n / MIB:.1f} MiB"
    return f"{n} B"


@contextlib.contextmanager
def dir_lock(model_dir: Path, timeout_s: float = 0.0) -> Iterator[None]:
    """Exclusive advisory file lock in `model_dir` (graceful fallback on non-POSIX)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        log.debug("fcntl unavailable on this platform; proceeding without advisory flock")
        yield
        return
    lock_path = model_dir / ".bison_artifact.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        try:
            os.chmod(lock_path, 0o666)
        except OSError:
            pass
        t0 = time.monotonic()
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if timeout_s > 0 and (time.monotonic() - t0) > timeout_s:
                    raise TimeoutError(f"timed out waiting for lock {lock_path}")
                log.info("waiting for artifact lock %s ...", lock_path)
                time.sleep(2.0)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


def _dir_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            p = Path(root) / fn
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _chmod_readable(root: Path) -> None:
    """Ensure UID 10001 (non-root serving container) can read all files and traverse all dirs."""
    try:
        os.chmod(
            root,
            root.stat().st_mode
            | stat.S_IRUSR | stat.S_IXUSR
            | stat.S_IRGRP | stat.S_IXGRP
            | stat.S_IROTH | stat.S_IXOTH,
        )
    except OSError:
        pass
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        for d in dirnames:
            p = dp / d
            try:
                os.chmod(p, p.stat().st_mode | 0o555)
            except OSError:
                pass
        for fn in filenames:
            p = dp / fn
            try:
                os.chmod(p, p.stat().st_mode | 0o444)
            except OSError:
                pass


def verify_artifact(target: Path, check_sha256: bool = True, expected_id: str | None = None,
                    precision: str | None = None, source_rev: str | None = None,
                    require_ready: bool = True) -> tuple[bool, str]:
    """Validate `target` against its MANIFEST.json and .READY. Returns (ok, what was checked or what is wrong)."""
    progress = mf.throttled(log.info, "verify") if check_sha256 else None
    try:
        manifest = mf.verify(target, artifact_id=expected_id, precision=precision, source_rev=source_rev,
                             check_sha256=check_sha256, require_ready=require_ready, progress=progress)
        served = mf.quant_precision(target)
    except (mf.ManifestError, OSError, ValueError, KeyError) as exc:
        return False, str(exc)
    if served is not None and served != manifest["precision"]:
        return False, f"the manifest says precision {manifest['precision']!r} but the weights are {served!r}"
    return True, (f"verified {manifest['file_count']} files ({_fmt_bytes(manifest['total_bytes'])}, "
                  f"sha256={check_sha256})")


def _s3_sync(src: str, dst: str, label: str) -> None:
    """Sync between S3 and local filesystem using s5cmd (preferred) or aws s3 sync."""
    t0 = time.monotonic()
    s5cmd = shutil.which("s5cmd")
    aws = shutil.which("aws")
    if s5cmd:
        if src.startswith("s3://"):
            cmd = [s5cmd, "--numworkers", "32", "sync", src.rstrip("/") + "/*", dst.rstrip("/") + "/"]
        else:
            cmd = [s5cmd, "--numworkers", "32", "sync", src.rstrip("/") + "/", dst.rstrip("/") + "/"]
    elif aws:
        cmd = [aws, "s3", "sync", src.rstrip("/"), dst.rstrip("/"), "--only-show-errors"]
    else:
        raise RuntimeError("neither `s5cmd` nor `aws` CLI is installed in PATH for S3 sync")

    log.info("%s: running %s", label, " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    elapsed = max(time.monotonic() - t0, 1e-6)
    local_dir = Path(dst) if src.startswith("s3://") else Path(src)
    if local_dir.is_dir():
        size = _dir_size(local_dir)
        log.info("%s complete: %s in %.1fs (%.0f MB/s)", label, _fmt_bytes(size), elapsed, (size / MIB) / elapsed)
    else:
        log.info("%s complete in %.1fs", label, elapsed)


def _hf_download(repo_id: str, revision: str | None, local_dir: Path, label: str) -> None:
    """Download a Hugging Face repository snapshot into `local_dir`."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required to download models from Hugging Face") from exc

    t0 = time.monotonic()
    log.info("%s: downloading %s (rev=%s) -> %s", label, repo_id, revision or "main", local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    snapshot_download(
        repo_id=repo_id,
        revision=revision or None,
        local_dir=str(local_dir),
        token=token,
    )
    if revision:
        (local_dir / "REVISION").write_text(revision + "\n", encoding="utf-8")
    elapsed = max(time.monotonic() - t0, 1e-6)
    size = _dir_size(local_dir)
    log.info("%s complete: %s in %.1fs (%.0f MB/s)", label, _fmt_bytes(size), elapsed, (size / MIB) / elapsed)


def _source_present(source_dir: Path, expected_rev: str | None) -> bool:
    if not (source_dir / "config.json").is_file():
        return False
    has_weights = (
        (source_dir / "model.safetensors.index.json").is_file()
        or (source_dir / "model.safetensors").is_file()
    )
    if not has_weights:
        return False
    rev_file = source_dir / "REVISION"
    if expected_rev and rev_file.is_file():
        got = rev_file.read_text(encoding="utf-8").strip()
        if got and got != expected_rev:
            log.warning("existing source %s has REVISION %s != requested %s; will refresh",
                        source_dir, got, expected_rev)
            return False
    return True


def _copy_missing_metadata(source_dir: Path, target_dir: Path) -> int:
    copied = 0
    for name in METADATA_PATTERNS:
        src = source_dir / name
        dst = target_dir / name
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
            copied += 1
    return copied


def quant_command(source_dir: Path, precision: str, out_dir: Path, device: str, artifact_id: str,
                  source_rev: str | None, compute_sha256: bool) -> list[str]:
    """The quantizer invocation for one precision. The quantizer seals the directory itself, so it is told the
    artifact id (the staging directory is `<id>.partial`) and whether to hash."""
    cmd = [sys.executable, "-m", "bison.quant", "build", "--model", str(source_dir), "--out", str(out_dir),
           "--device", device, "--artifact-id", artifact_id]
    if precision in QUANT_PRESETS:
        cmd += ["--preset", precision]
    elif precision == "q5":
        cmd += ["--bits", "5"]
    else:
        raise ValueError(f"precision {precision!r} is not built by the quantizer")
    if source_rev:
        cmd += ["--source-rev", source_rev]
    if not compute_sha256:
        cmd.append("--no-sha256")
    return cmd


def _run_quant_build(source_dir: Path, precision: str, out_dir: Path, device: str, artifact_id: str,
                     source_rev: str | None, compute_sha256: bool) -> None:
    cmd = quant_command(source_dir, precision, out_dir, device, artifact_id, source_rev, compute_sha256)
    env = dict(os.environ)
    package_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (package_root, env.get("PYTHONPATH", "")) if p)

    t0 = time.monotonic()
    log.info("running quantizer: %s", " ".join(cmd))
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"bison.quant build failed with exit code {proc.returncode}")
    elapsed = max(time.monotonic() - t0, 1e-6)
    size = _dir_size(out_dir)
    log.info("quantization complete: %s in %.1fs (%.0f MB/s)", _fmt_bytes(size), elapsed, (size / MIB) / elapsed)


def _atomic_commit(partial: Path, target: Path) -> None:
    """Atomically move `partial` into `target`, safely replacing any previous `target`."""
    backup: Path | None = None
    if target.exists():
        backup = target.with_name(f"{target.name}.old.{int(time.time())}")
        target.rename(backup)
    try:
        partial.rename(target)
    except Exception:
        if backup is not None and backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _build_from_source(
    model_dir: Path,
    partial: Path,
    artifact_id: str,
    precision: str,
    source_repo: str,
    source_rev: str,
    source_dir_override: str | None,
    device: str,
    skip_sha256: bool,
) -> Path:
    """Download BF16 source (if absent) and build a sealed `precision` artifact in `partial`."""
    source_dir = Path(source_dir_override) if source_dir_override else (model_dir / "bison-1")
    if not _source_present(source_dir, source_rev):
        _hf_download(source_repo, source_rev, source_dir, "Tier 3 source download")
    else:
        log.info("reusing existing BF16 source at %s (%s)", source_dir, _fmt_bytes(_dir_size(source_dir)))

    partial.mkdir(parents=True, exist_ok=True)
    if precision == "bf16":
        log.info("staging BF16 artifact from %s -> %s", source_dir, partial)
        for item in source_dir.iterdir():
            if item.name in mf.CONTROL_FILES:
                continue
            dst = partial / item.name
            if item.is_dir():
                shutil.copytree(item, dst, dirs_exist_ok=True)
            else:
                try:
                    os.link(item, dst)
                except OSError:
                    shutil.copy2(item, dst)
        progress = None if skip_sha256 else mf.throttled(log.info, "manifest hash")
        mf.seal(partial, artifact_id=artifact_id, precision=precision, source_rev=source_rev,
                source_repo=source_repo, compute_sha256=not skip_sha256, progress=progress)
    else:
        # Metadata first: the quantizer writes MANIFEST.json last, and a file copied in after that would not be
        # in it.
        copied = _copy_missing_metadata(source_dir, partial)
        log.info("copied %d metadata/tokenizer files from %s into the staging directory", copied, source_dir)
        _run_quant_build(source_dir, precision, partial, device, artifact_id, source_rev, not skip_sha256)
    return source_dir


def _fresh(partial: Path) -> None:
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True, exist_ok=True)


def _accept_pulled(partial: Path, artifact_id: str, precision: str, source_rev: str, check_sha256: bool,
                   label: str) -> bool:
    """A pulled directory is used only if it is a sealed artifact for this id, precision and source revision."""
    if not (partial / mf.MANIFEST_NAME).is_file():
        log.warning("%s: the pulled directory has no %s; refusing it (publish artifacts with "
                    "`bison.artifact build --publish-s3-uri`, which uploads the manifest too)",
                    label, mf.MANIFEST_NAME)
        return False
    ok, detail = verify_artifact(partial, check_sha256=check_sha256, expected_id=artifact_id, precision=precision,
                                 source_rev=source_rev, require_ready=False)
    if not ok:
        log.warning("%s: the pulled artifact is not usable (%s); refusing it", label, detail)
        return False
    log.info("%s: %s", label, detail)
    return True


def cmd_ensure(args: argparse.Namespace, force_build: bool = False) -> int:
    model_dir = Path(args.model_dir)
    artifact_id = args.artifact_id
    precision = args.precision
    target = model_dir / artifact_id
    partial = model_dir / f"{artifact_id}{mf.PARTIAL_SUFFIX}"

    t_start = time.monotonic()
    with dir_lock(model_dir):
        # ------------------------------------------------------------------ Tier 1: cache hit
        if not force_build and target.is_dir():
            ok, detail = verify_artifact(target, check_sha256=args.verify_sha256, expected_id=artifact_id,
                                         precision=precision, source_rev=args.source_rev)
            if ok:
                log.info("Tier 1 cache hit: %s (%s) in %.2fs", target, detail, time.monotonic() - t_start)
                return 0
            log.warning("Tier 1 cache miss for %s: %s", target, detail)

        if partial.exists():
            log.info("removing stale partial directory %s", partial)
        _fresh(partial)

        source_dir: Path | None = None
        built_from_source = False

        try:
            # -------------------------------------------------------------- Tier 2: pre-built pull
            pulled = False
            pulls = []
            if not force_build and args.s3_uri:
                pulls.append(("Tier 2 S3 pull", lambda: _s3_sync(args.s3_uri, str(partial), "Tier 2 S3 pull")))
            if not force_build and args.hf_repo:
                pulls.append(("Tier 2 HF pull",
                              lambda: _hf_download(args.hf_repo, args.hf_rev, partial, "Tier 2 HF artifact pull")))
            for label, pull in pulls:
                try:
                    pull()
                    pulled = _accept_pulled(partial, artifact_id, precision, args.source_rev,
                                            check_sha256=not args.skip_sha256, label=label)
                except Exception as exc:
                    log.warning("%s failed (%s); falling back to the next tier", label, exc)
                if pulled:
                    break
                _fresh(partial)

            # -------------------------------------------------------------- Tier 3: build from BF16
            if not pulled and not force_build and getattr(args, "no_build", False):
                sources = [s for s in (args.s3_uri, args.hf_repo) if s]
                raise NothingPulled(f"{artifact_id} is not in {model_dir} and could not be pulled from "
                                    f"{' or '.join(sources) if sources else 'anywhere (no source is configured)'}")
            if not pulled:
                source_dir = _build_from_source(
                    model_dir=model_dir,
                    partial=partial,
                    artifact_id=artifact_id,
                    precision=precision,
                    source_repo=args.source_repo,
                    source_rev=args.source_rev,
                    source_dir_override=args.source_dir,
                    device=args.device,
                    skip_sha256=args.skip_sha256,
                )
                built_from_source = True
                ok, detail = verify_artifact(partial, check_sha256=False, expected_id=artifact_id,
                                             precision=precision, source_rev=args.source_rev, require_ready=False)
                if not ok:
                    raise RuntimeError(f"the built artifact does not verify: {detail}")
                log.info("staged artifact check passed: %s", detail)

            # .READY last (it pins the manifest), then permissions, then the atomic rename
            mf.write_ready(partial)
            _chmod_readable(partial)

            if built_from_source and args.publish_s3_uri:
                _s3_sync(str(partial), args.publish_s3_uri, "Publish artifact to S3")

            _atomic_commit(partial, target)
            log.info("artifact ready: %s (%s) in %.1fs",
                     target, _fmt_bytes(_dir_size(target)), time.monotonic() - t_start)

            # Optionally delete BF16 source AFTER atomic commit succeeds
            if built_from_source and args.delete_source_after_build and source_dir is not None:
                try:
                    same = source_dir.resolve() == target.resolve()
                except OSError:
                    same = source_dir == target
                if not same and source_dir.is_dir():
                    freed = _dir_size(source_dir)
                    log.info("deleting BF16 source %s to reclaim %s", source_dir, _fmt_bytes(freed))
                    shutil.rmtree(source_dir, ignore_errors=True)

            return 0
        except Exception:
            if partial.exists():
                log.warning("cleaning failed partial directory %s", partial)
                shutil.rmtree(partial, ignore_errors=True)
            raise


def cmd_verify(args: argparse.Namespace) -> int:
    target = Path(args.path) if args.path else (Path(args.model_dir) / args.artifact_id)
    ok, detail = verify_artifact(target, check_sha256=not args.fast, expected_id=args.expected_id or None)
    if ok:
        log.info("OK: %s: %s", target, detail)
        return 0
    log.error("FAILED: %s: %s", target, detail)
    return 1


def cmd_seal(args: argparse.Namespace) -> int:
    """Adopt a complete artifact directory that has no current MANIFEST.json / .READY (built by an older version,
    or copied by hand). The precision comes from the weights themselves, never from the environment."""
    target = Path(args.path) if args.path else (Path(args.model_dir) / args.artifact_id)
    served = mf.quant_precision(target) if target.is_dir() else None
    if served is None:
        log.error("%s holds no weights (no quant.json and no model.safetensors)", target)
        return 1
    if args.precision and args.precision != served:
        log.error("%s holds %s weights, not %s", target, served, args.precision)
        return 1
    artifact_id = args.artifact_id if not args.path else mf.default_artifact_id(target)
    rev_file = target / "REVISION"
    source_rev = args.source_rev or (rev_file.read_text(encoding="utf-8").strip() if rev_file.is_file() else "")
    with dir_lock(target.parent):
        manifest = mf.seal(target, artifact_id=artifact_id, precision=served, source_rev=source_rev,
                           compute_sha256=not args.skip_sha256,
                           progress=None if args.skip_sha256 else mf.throttled(log.info, "manifest hash"))
    log.info("sealed %s: artifact_id=%s precision=%s source_rev=%s (%d files, %s)", target, artifact_id, served,
             source_rev or "-", manifest["file_count"], _fmt_bytes(manifest["total_bytes"]))
    return 0


def _is_artifact_dir(p: Path) -> bool:
    return p.is_dir() and any((p / marker).exists() for marker in (mf.READY_NAME, mf.MANIFEST_NAME, "quant.json"))


def cmd_gc(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        log.info("model dir %s does not exist; nothing to gc", model_dir)
        return 0

    active = args.artifact_id
    keep_previous = max(0, int(args.keep_previous))
    reclaimed = 0

    with dir_lock(model_dir):
        # 1. Remove stale partial / old staging directories
        for p in sorted(model_dir.iterdir()):
            if p.is_dir() and (p.name.endswith(mf.PARTIAL_SUFFIX) or ".old." in p.name):
                sz = _dir_size(p)
                if args.dry_run:
                    log.info("[dry-run] would delete stale staging dir %s (%s)", p, _fmt_bytes(sz))
                else:
                    log.info("deleting stale staging dir %s (%s)", p, _fmt_bytes(sz))
                    shutil.rmtree(p, ignore_errors=True)
                reclaimed += sz

        # 2. Identify completed artifacts; preserve active + N most recent rollback artifacts
        artifacts = [p for p in model_dir.iterdir() if _is_artifact_dir(p)]
        others = [p for p in artifacts if p.name != active]
        others.sort(
            key=lambda p: (p / mf.READY_NAME).stat().st_mtime if (p / mf.READY_NAME).exists()
            else p.stat().st_mtime,
            reverse=True,
        )
        keep_set = {active} | {p.name for p in others[:keep_previous]}

        for p in others[keep_previous:]:
            sz = _dir_size(p)
            if args.dry_run:
                log.info("[dry-run] would delete old artifact %s (%s)", p, _fmt_bytes(sz))
            else:
                log.info("deleting old artifact %s (%s)", p, _fmt_bytes(sz))
                shutil.rmtree(p, ignore_errors=True)
            reclaimed += sz

        log.info(
            "gc complete: kept %s; reclaimed %s%s",
            sorted(keep_set), _fmt_bytes(reclaimed), " (dry-run)" if args.dry_run else "",
        )
    return 0


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model-dir", default=os.environ.get("BISON_MODEL_DIR", "/models"),
                   help="Root directory holding model artifacts (env: BISON_MODEL_DIR)")
    p.add_argument("--artifact-id", default=os.environ.get("BISON_ARTIFACT_ID", DEFAULT_ARTIFACT_ID),
                   help="Target artifact directory name (env: BISON_ARTIFACT_ID)")


def _add_ensure_args(p: argparse.ArgumentParser) -> None:
    _add_common_args(p)
    p.add_argument("--precision", default=os.environ.get("BISON_PRECISION", "fp8_mix"), choices=PRECISIONS,
                   help="Quantization preset / precision (env: BISON_PRECISION)")
    p.add_argument("--s3-uri", default=os.environ.get("BISON_ARTIFACT_S3_URI", ""),
                   help="Optional S3 URI of pre-built artifact (env: BISON_ARTIFACT_S3_URI)")
    p.add_argument("--hf-repo", default=os.environ.get("BISON_ARTIFACT_HF_REPO", ""),
                   help="Optional Hugging Face repo of pre-built artifact (env: BISON_ARTIFACT_HF_REPO)")
    p.add_argument("--hf-rev", default=os.environ.get("BISON_ARTIFACT_HF_REV", ""),
                   help="Optional revision for --hf-repo (env: BISON_ARTIFACT_HF_REV)")
    p.add_argument("--source-repo", default=os.environ.get("BISON_SOURCE_REPO", DEFAULT_SOURCE_REPO),
                   help="BF16 source HF repo (env: BISON_SOURCE_REPO)")
    p.add_argument("--source-rev", default=os.environ.get("BISON_SOURCE_REV", DEFAULT_SOURCE_REV),
                   help="Pinned BF16 source HF commit SHA; an artifact of another revision is not a cache hit "
                        "(env: BISON_SOURCE_REV)")
    p.add_argument("--source-dir", default=os.environ.get("BISON_SOURCE_DIR", ""),
                   help="Override local BF16 source directory (default: <model-dir>/bison-1)")
    p.add_argument("--publish-s3-uri", default=os.environ.get("BISON_PUBLISH_S3_URI", ""),
                   help="Optional S3 URI to upload newly built artifact (env: BISON_PUBLISH_S3_URI)")
    p.add_argument("--delete-source-after-build",
                   action=argparse.BooleanOptionalAction,
                   default=_env_bool("BISON_DELETE_SOURCE_AFTER_BUILD", True),
                   help="Delete BF16 source after successful build (env: BISON_DELETE_SOURCE_AFTER_BUILD)")
    p.add_argument("--device", default=os.environ.get("BISON_QUANT_DEVICE", "cuda:0"),
                   help="CUDA device for quantization build")
    p.add_argument("--no-build", action="store_true",
                   help="ensure only: use the cached artifact or pull a pre-built one, never build from the BF16 "
                        "source; exit status 3 when neither is possible")
    p.add_argument("--verify-sha256", action=argparse.BooleanOptionalAction,
                   default=_env_bool("BISON_VERIFY_SHA256", False),
                   help="Re-hash every file on a cache hit too (default: sizes only; a pulled artifact is "
                        "always hashed) (env: BISON_VERIFY_SHA256)")
    p.add_argument("--skip-sha256", action=argparse.BooleanOptionalAction,
                   default=_env_bool("BISON_SKIP_SHA256", False),
                   help="Do not hash: build manifests without SHA-256 and accept pulled artifacts on sizes alone "
                        "(env: BISON_SKIP_SHA256)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bison.artifact", description="bison-1 production artifact manager")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    p_ensure = sub.add_parser("ensure", help="Ensure artifact is cached, pulled, or built and ready")
    _add_ensure_args(p_ensure)

    p_build = sub.add_parser("build", help="Force-build artifact from BF16 source")
    _add_ensure_args(p_build)

    p_seal = sub.add_parser("seal", help="Write MANIFEST.json and .READY for a complete artifact directory")
    _add_common_args(p_seal)
    p_seal.add_argument("path", nargs="?", help="Optional explicit path to artifact directory")
    p_seal.add_argument("--precision", default="", choices=("",) + PRECISIONS,
                        help="Fail unless the weights are of this precision")
    p_seal.add_argument("--source-rev", default="", help="Source revision (default: the REVISION file)")
    p_seal.add_argument("--skip-sha256", action="store_true", help="Record sizes only")

    p_verify = sub.add_parser("verify", help="Verify MANIFEST.json, .READY, sizes and SHA-256 checksums")
    _add_common_args(p_verify)
    p_verify.add_argument("path", nargs="?", help="Optional explicit path to artifact directory")
    p_verify.add_argument("--expected-id", default="", help="Also require this artifact id")
    p_verify.add_argument("--fast", action="store_true", help="Check file sizes only, skip SHA-256")

    p_gc = sub.add_parser("gc", help="Garbage-collect stale staging dirs and old artifacts")
    _add_common_args(p_gc)
    p_gc.add_argument("--keep-previous", type=int, default=1,
                      help="Number of previous rollback artifacts to keep alongside active (default: 1)")
    p_gc.add_argument("--dry-run", action="store_true", help="Show what would be deleted without removing files")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [bison_artifact] %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    try:
        if args.command == "ensure":
            return cmd_ensure(args, force_build=False)
        if args.command == "build":
            return cmd_ensure(args, force_build=True)
        if args.command == "verify":
            return cmd_verify(args)
        if args.command == "seal":
            return cmd_seal(args)
        if args.command == "gc":
            return cmd_gc(args)
        return 2
    except NothingPulled as exc:
        log.warning("%s; not building (--no-build)", exc)
        return 3
    except Exception as exc:
        log.exception("command %s failed: %s", args.command, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
