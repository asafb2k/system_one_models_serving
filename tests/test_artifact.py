"""The artifact manager (bison.artifact), the quantizer's seal step (bison.quant) and the schema they share
(bison.manifest). No GPU and no torch: the quantizer's tensor work is replaced by a stand-in that writes a few
files, but its command line, its seal step and everything the manager does around it are the real code.

The manager normally starts the quantizer as a subprocess; here the same argument list is handed to
bison.quant.main() in-process, so the two sides are tested through their real contract: the command line."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

import bison.artifact as artifact
import bison.manifest as mf

ROOT = Path(__file__).resolve().parent.parent
ID = "bison-1-fp8-mix"
REV = "0123456789abcdef0123456789abcdef01234567"
METADATA = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


@pytest.fixture
def quant(monkeypatch):
    """bison.quant with its tensor work replaced. Without torch (the CPU test machine) a stand-in module lets it
    import; nothing here computes anything."""
    try:
        import torch  # noqa: F401
    except ImportError:
        stub = types.ModuleType("torch")
        stub.device = lambda name: name
        stub.Tensor = object
        monkeypatch.setitem(sys.modules, "torch", stub)
    import bison.quant as quant_module

    built: list[dict] = []

    def build_self_contained(model_dir, preset, out, device):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        built.append({"kind": "preset", "preset": preset, "out": out.name, "present": sorted(os.listdir(out))})
        (out / "quant.json").write_text(json.dumps({"format": 3, "preset": preset, "revision": REV}), encoding="utf-8")
        (out / "layers.safetensors").write_bytes(bytes(range(256)) * 16)
        (out / "base.safetensors").write_bytes(b"\x07" * 1024)
        return {}

    def build(model_dir, bits, out, device, embed_bits=None):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        built.append({"kind": "codebook", "bits": bits, "out": out.name, "present": sorted(os.listdir(out))})
        (out / "quant.json").write_text(json.dumps({"format": 2, "bits": bits, "revision": REV}), encoding="utf-8")
        (out / f"layers.q{bits}.bin").write_bytes(b"\x05" * 2048)
        return {}

    monkeypatch.setattr(quant_module, "build_self_contained", build_self_contained)
    monkeypatch.setattr(quant_module, "build", build)
    quant_module.built = built
    return quant_module


@pytest.fixture
def models(tmp_path, monkeypatch):
    """A model directory with the BF16 source checkpoint in it, and no BISON_* settings from the environment."""
    for name in list(os.environ):
        if name.startswith("BISON_"):
            monkeypatch.delenv(name)
    source = tmp_path / "models" / "bison-1"
    source.mkdir(parents=True)
    (source / "model.safetensors").write_bytes(b"\x00" * 8192)
    (source / "REVISION").write_text(REV + "\n", encoding="utf-8")
    for name in METADATA:
        (source / name).write_text(json.dumps({"file": name}), encoding="utf-8")
    return tmp_path / "models"


@pytest.fixture
def commands(monkeypatch, quant):
    """Runs the quantizer in-process with exactly the command line the manager would start it with. Returns the
    list of those command lines: its length is the number of builds."""
    ran: list[list[str]] = []

    def run(source_dir, precision, out_dir, device, artifact_id, source_rev, compute_sha256):
        cmd = artifact.quant_command(source_dir, precision, out_dir, device, artifact_id, source_rev, compute_sha256)
        assert cmd[0] == sys.executable and cmd[1:4] == ["-m", "bison.quant", "build"]
        ran.append(cmd)
        assert quant.main(cmd[3:]) == 0

    monkeypatch.setattr(artifact, "_run_quant_build", run)
    return ran


def ensure(models: Path, *extra: str, artifact_id: str = ID, precision: str = "fp8_mix", rev: str = REV,
           command: str = "ensure") -> int:
    return artifact.main([command, "--model-dir", str(models), "--artifact-id", artifact_id, "--precision", precision,
                          "--source-rev", rev, "--device", "cpu", "--no-delete-source-after-build", *extra])


def option(cmd: list[str], name: str) -> str | None:
    return cmd[cmd.index(name) + 1] if name in cmd else None


def sealed(path: Path, artifact_id: str, precision: str = "fp8_mix", rev: str = REV, sha256: bool = True) -> Path:
    """A finished artifact directory, as a build leaves it."""
    path.mkdir(parents=True)
    meta = {"format": 2, "bits": int(precision[1:])} if precision.startswith("q5") else {"format": 3, "preset": precision}
    (path / "quant.json").write_text(json.dumps(meta), encoding="utf-8")
    (path / "layers.safetensors").write_bytes(b"\x03" * 4096)
    (path / "config.json").write_text("{}", encoding="utf-8")
    mf.seal(path, artifact_id=artifact_id, precision=precision, source_rev=rev, compute_sha256=sha256)
    return path


# =========================================================================== the restart rebuild loop (P0-1)
def test_the_staging_name_is_never_the_artifact_id(tmp_path, quant):
    assert mf.default_artifact_id(tmp_path / "bison-1-fp8-mix.partial") == "bison-1-fp8-mix"
    assert mf.default_artifact_id("bison-1-fp8-mix") == "bison-1-fp8-mix"
    # the quantizer's own command line, building into a staging directory without being told an id
    staging = tmp_path / "bison-1-fp8-mix.partial"
    assert quant.main(["build", "--preset", "fp8_mix", "--model", str(tmp_path / "src"), "--out", str(staging),
                       "--device", "cpu"]) == 0
    manifest = mf.read_manifest(staging)
    assert manifest["artifact_id"] == "bison-1-fp8-mix" and manifest["precision"] == "fp8_mix"
    assert manifest["source_rev"] == REV, "without --source-rev the revision is the one the build recorded"
    assert mf.read_ready(staging)["artifact_id"] == "bison-1-fp8-mix"


def test_a_restart_is_a_cache_hit_not_a_rebuild(models, commands):
    assert ensure(models) == 0
    target = models / ID
    assert target.is_dir() and not (models / f"{ID}.partial").exists()
    assert len(commands) == 1 and option(commands[0], "--artifact-id") == ID
    assert Path(option(commands[0], "--out")).name == f"{ID}.partial"

    manifest = json.loads((target / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["artifact_id"] == ID, "the staging name leaked into the manifest"
    ready = json.loads((target / ".READY").read_text(encoding="utf-8"))
    assert {k: ready[k] for k in ("artifact_id", "precision", "source_rev", "manifest_sha256")} == {
        "artifact_id": ID, "precision": "fp8_mix", "source_rev": REV,
        "manifest_sha256": mf.sha256_file(target / "MANIFEST.json")}

    # the pod restarts: twice more, and nothing is built again
    assert ensure(models) == 0 and ensure(models) == 0
    assert len(commands) == 1, "the second start rebuilt an artifact that was already there"
    assert artifact.verify_artifact(target, expected_id=ID, precision="fp8_mix", source_rev=REV)[0]


def test_metadata_is_in_place_before_the_manifest_is_written(models, commands, quant):
    assert ensure(models) == 0
    target = models / ID
    assert set(METADATA) <= set(quant.built[0]["present"]), "the quantizer sealed before the metadata was copied"
    listed = {record["path"] for record in mf.read_manifest(target)["files"]}
    on_disk = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()} - set(mf.CONTROL_FILES)
    assert listed == on_disk and set(METADATA) <= listed and "quant.json" in listed
    mf.verify(target, artifact_id=ID, precision="fp8_mix", source_rev=REV, check_sha256=True)


def test_quant_command_dispatch(quant):
    src, out = Path("/models/bison-1"), Path("/models/x.partial")
    for preset in ("fp8_mix", "fp8_fast", "q8_exact"):
        cmd = artifact.quant_command(src, preset, out, "cuda:0", "x", REV, True)
        assert option(cmd, "--preset") == preset and "--bits" not in cmd and "--no-sha256" not in cmd
        assert option(cmd, "--artifact-id") == "x" and option(cmd, "--source-rev") == REV
        args = quant.build_parser().parse_args(cmd[3:])
        assert (args.preset, args.artifact_id, args.source_rev, args.no_sha256) == (preset, "x", REV, False)
    q5 = artifact.quant_command(src, "q5", out, "cuda:0", "bison-1-q5", None, False)
    assert option(q5, "--bits") == "5" and "--preset" not in q5, "q5 is the codebook format, not a preset"
    assert "--no-sha256" in q5 and "--source-rev" not in q5
    args = quant.build_parser().parse_args(q5[3:])
    assert (args.preset, args.bits, args.no_sha256, args.artifact_id) == (None, 5, True, "bison-1-q5")
    with pytest.raises(ValueError, match="bf16"):
        artifact.quant_command(src, "bf16", out, "cuda:0", "x", None, True)


def test_q5_is_built_as_a_codebook_and_cached(models, commands, quant):
    assert ensure(models, artifact_id="bison-1-q5", precision="q5") == 0
    assert quant.built == [{"kind": "codebook", "bits": 5, "out": "bison-1-q5.partial",
                            "present": sorted(METADATA + ("REVISION",))}]
    manifest = mf.read_manifest(models / "bison-1-q5")
    assert (manifest["artifact_id"], manifest["precision"]) == ("bison-1-q5", "q5")
    assert mf.quant_precision(models / "bison-1-q5") == "q5"
    assert ensure(models, artifact_id="bison-1-q5", precision="q5") == 0 and len(commands) == 1


def test_bf16_is_sealed_by_the_manager_without_the_quantizer(models, commands):
    assert ensure(models, artifact_id="bison-1-bf16", precision="bf16") == 0
    manifest = mf.read_manifest(models / "bison-1-bf16")
    assert (manifest["artifact_id"], manifest["precision"], manifest["source_rev"]) == ("bison-1-bf16", "bf16", REV)
    assert commands == [] and ensure(models, artifact_id="bison-1-bf16", precision="bf16") == 0
    assert (models / "bison-1").is_dir(), "--no-delete-source-after-build keeps the source"


def test_skip_sha256_reaches_the_quantizer(models, commands):
    assert ensure(models, "--skip-sha256") == 0
    assert "--no-sha256" in commands[0]
    manifest = mf.read_manifest(models / ID)
    assert manifest["sha256"] is False and not any("sha256" in record for record in manifest["files"])
    assert ensure(models) == 0 and len(commands) == 1, "sizes are enough for a cache hit"
    ok, detail = artifact.verify_artifact(models / ID, check_sha256=True)
    assert not ok and "cannot be verified" in detail, "asking for hashes of an unhashed artifact must not pass"


def test_a_failed_build_leaves_nothing_behind(models, monkeypatch):
    def fail(*args):
        raise RuntimeError("bison.quant build failed with exit code 137")

    monkeypatch.setattr(artifact, "_run_quant_build", fail)
    assert ensure(models) == 1
    assert not (models / ID).exists() and not (models / f"{ID}.partial").exists()


# =========================================================================== what counts as a cache hit
def test_sha256_verification_detects_a_changed_file(models, commands):
    assert ensure(models) == 0
    target = models / ID
    weights = target / "layers.safetensors"
    raw = bytearray(weights.read_bytes())
    raw[100] ^= 0xFF  # same size, other content
    os.chmod(weights, 0o644)
    weights.write_bytes(bytes(raw))

    assert artifact.verify_artifact(target, check_sha256=False)[0], "sizes alone cannot see it"
    ok, detail = artifact.verify_artifact(target, check_sha256=True)
    assert not ok and "sha256 mismatch for layers.safetensors" in detail
    assert artifact.main(["verify", "--model-dir", str(models), "--artifact-id", ID]) == 1
    assert artifact.main(["verify", "--fast", "--model-dir", str(models), "--artifact-id", ID]) == 0
    assert ensure(models, "--verify-sha256") == 0 and len(commands) == 2, "the corrupt artifact was rebuilt"
    assert artifact.main(["verify", str(target), "--expected-id", ID]) == 0
    assert artifact.main(["verify", str(target), "--expected-id", "another-id"]) == 1


def _edit_manifest(target: Path) -> None:
    path = target / "MANIFEST.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["created_at"] = "2000-01-01T00:00:00+00:00"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _truncate(target: Path) -> None:
    os.chmod(target / "base.safetensors", 0o644)
    (target / "base.safetensors").write_bytes(b"\x07" * 10)


@pytest.mark.parametrize("damage, word", [
    (lambda t: (t / ".READY").unlink(), "no current .READY"),
    (lambda t: (t / ".READY").write_text(ID + "\n", encoding="utf-8"), "no current .READY"),   # the old format
    (lambda t: (t / "MANIFEST.json").unlink(), "no MANIFEST.json"),
    (_edit_manifest, "changed after .READY"),
    (lambda t: (t / "tokenizer.json").unlink(), "missing file: tokenizer.json"),
    (_truncate, "size mismatch for base.safetensors"),
], ids=["no-ready", "legacy-ready", "no-manifest", "manifest-edited", "file-missing", "file-truncated"])
def test_a_damaged_artifact_is_not_a_cache_hit(models, commands, damage, word):
    assert ensure(models) == 0
    damage(models / ID)
    ok, detail = artifact.verify_artifact(models / ID, check_sha256=False, expected_id=ID, precision="fp8_mix",
                                          source_rev=REV)
    assert not ok and word in detail, detail
    assert ensure(models) == 0 and len(commands) == 2
    assert artifact.verify_artifact(models / ID, expected_id=ID, precision="fp8_mix", source_rev=REV)[0]


def test_another_revision_or_precision_is_not_a_cache_hit(models, commands):
    assert ensure(models) == 0
    other = "f" * 40
    ok, detail = artifact.verify_artifact(models / ID, expected_id=ID, precision="fp8_mix", source_rev=other)
    assert not ok and "source_rev" in detail
    (models / "bison-1" / "REVISION").write_text(other + "\n", encoding="utf-8")  # the source was refreshed too
    assert ensure(models, rev=other) == 0 and len(commands) == 2
    assert mf.read_ready(models / ID)["source_rev"] == other

    ok, detail = artifact.verify_artifact(models / ID, expected_id=ID, precision="fp8_fast", source_rev=other)
    assert not ok and "precision" in detail
    assert ensure(models, rev=other, precision="fp8_fast") == 0 and len(commands) == 3
    assert option(commands[2], "--preset") == "fp8_fast"
    assert mf.read_manifest(models / ID)["precision"] == "fp8_fast"

    ok, detail = artifact.verify_artifact(models / ID, expected_id="some-other-id")
    assert not ok and "artifact_id" in detail


def test_the_manifest_cannot_claim_another_precision_than_the_weights(tmp_path):
    path = tmp_path / ID
    path.mkdir()
    (path / "quant.json").write_text(json.dumps({"format": 3, "preset": "fp8_fast"}), encoding="utf-8")
    (path / "layers.safetensors").write_bytes(b"\x01" * 64)
    mf.seal(path, artifact_id=ID, precision="fp8_mix", source_rev=REV)
    ok, detail = artifact.verify_artifact(path, expected_id=ID, precision="fp8_mix")
    assert not ok and "'fp8_mix'" in detail and "'fp8_fast'" in detail


def test_manifest_paths_cannot_leave_the_directory(tmp_path):
    path = sealed(tmp_path / ID, ID)
    manifest = mf.read_manifest(path)
    for bad in ("../outside.bin", str((tmp_path / "abs.bin").resolve())):
        manifest["files"][0]["path"] = bad
        with pytest.raises(mf.ManifestError, match="bad manifest path"):
            mf.check_files(path, manifest)


# =========================================================================== pulled artifacts (tier 2)
def _pull_from(monkeypatch, published: Path) -> list[str]:
    pulls: list[str] = []

    def sync(src, dst, label):
        pulls.append(src)
        shutil.copytree(published, dst, dirs_exist_ok=True)

    monkeypatch.setattr(artifact, "_s3_sync", sync)
    return pulls


def test_a_pulled_artifact_without_a_manifest_is_refused(models, commands, monkeypatch, tmp_path):
    published = sealed(tmp_path / "bucket" / ID, ID)
    (published / "MANIFEST.json").unlink()
    (published / ".READY").unlink()
    (published / "marker-from-the-bucket").write_text("x", encoding="utf-8")
    pulls = _pull_from(monkeypatch, published)

    assert artifact._accept_pulled(published, ID, "fp8_mix", REV, True, "test") is False
    assert ensure(models, "--s3-uri", "s3://bucket/bison-1-fp8-mix") == 0
    assert pulls == ["s3://bucket/bison-1-fp8-mix"] and len(commands) == 1, "the build must take over"
    assert not (models / ID / "marker-from-the-bucket").exists(), "nothing of the refused pull may be served"
    assert artifact.verify_artifact(models / ID, expected_id=ID, precision="fp8_mix", source_rev=REV)[0]


def test_a_pulled_artifact_with_its_manifest_is_verified_and_used(models, commands, monkeypatch, tmp_path):
    published = sealed(tmp_path / "bucket" / ID, ID)
    _pull_from(monkeypatch, published)
    assert ensure(models, "--s3-uri", "s3://bucket/bison-1-fp8-mix") == 0
    assert commands == [], "a good pull needs no build"
    target = models / ID
    assert artifact.verify_artifact(target, check_sha256=True, expected_id=ID, precision="fp8_mix", source_rev=REV)[0]
    assert mf.read_ready(target)["manifest_sha256"] == mf.sha256_file(target / "MANIFEST.json")
    assert ensure(models, "--s3-uri", "s3://bucket/bison-1-fp8-mix") == 0 and commands == []


def test_no_build_pulls_or_gives_up_but_never_builds(models, commands, monkeypatch, tmp_path):
    """deploy/bootstrap-g6e.sh runs `ensure --no-build` on the host, where nothing can be built."""
    assert ensure(models, "--no-build") == 3, "nothing cached, nothing to pull: exit 3, not a build"
    refused = sealed(tmp_path / "refused" / ID, "someone-elses")
    _pull_from(monkeypatch, refused)
    assert ensure(models, "--no-build", "--s3-uri", "s3://bucket/bison-1-fp8-mix") == 3
    assert commands == [] and not (models / ID).exists() and not (models / f"{ID}.partial").exists()

    _pull_from(monkeypatch, sealed(tmp_path / "bucket" / ID, ID))
    assert ensure(models, "--no-build", "--s3-uri", "s3://bucket/bison-1-fp8-mix") == 0
    assert commands == [] and artifact.verify_artifact(models / ID, check_sha256=True, expected_id=ID)[0]
    assert ensure(models, "--no-build") == 0, "a cache hit needs no source at all"
    assert ensure(models) == 0 and commands == [], "and the init container finds it in place"


@pytest.mark.parametrize("case", ["corrupt", "other-id", "other-revision", "other-precision"])
def test_a_pulled_artifact_that_is_not_the_one_asked_for_is_refused(models, commands, monkeypatch, tmp_path, case):
    published = sealed(tmp_path / "bucket" / ID,
                       artifact_id="someone-elses" if case == "other-id" else ID,
                       precision="fp8_fast" if case == "other-precision" else "fp8_mix",
                       rev="e" * 40 if case == "other-revision" else REV)
    if case == "corrupt":
        (published / "layers.safetensors").write_bytes(b"\x04" * 4096)  # same size, other bytes
    _pull_from(monkeypatch, published)
    assert ensure(models, "--s3-uri", "s3://bucket/bison-1-fp8-mix") == 0
    assert len(commands) == 1, f"the {case} pull was accepted"
    assert (models / ID / "layers.safetensors").read_bytes() != (published / "layers.safetensors").read_bytes()
    assert artifact.verify_artifact(models / ID, check_sha256=True, expected_id=ID, precision="fp8_mix",
                                    source_rev=REV)[0]


# =========================================================================== seal, gc and the entry points
def test_seal_adopts_a_directory_built_by_an_older_version(models):
    legacy = models / ID
    legacy.mkdir()
    (legacy / "quant.json").write_text(json.dumps({"format": 3, "preset": "fp8_mix"}), encoding="utf-8")
    (legacy / "layers.safetensors").write_bytes(b"\x02" * 512)
    (legacy / "REVISION").write_text(REV + "\n", encoding="utf-8")
    (legacy / ".READY").write_text(f"{ID}.partial\n", encoding="utf-8")
    (legacy / "MANIFEST.json").write_text(json.dumps({"artifact_id": f"{ID}.partial", "files": []}), encoding="utf-8")
    assert not artifact.verify_artifact(legacy, expected_id=ID)[0]

    assert artifact.main(["seal", "--model-dir", str(models), "--artifact-id", ID, "--precision", "fp8_fast"]) == 1
    assert artifact.main(["seal", "--model-dir", str(models), "--artifact-id", ID]) == 0
    assert artifact.verify_artifact(legacy, check_sha256=True, expected_id=ID, precision="fp8_mix", source_rev=REV)[0]
    assert artifact.main(["seal", "--model-dir", str(models), "--artifact-id", "bison-1"]) == 0   # the BF16 source
    assert mf.read_manifest(models / "bison-1")["precision"] == "bf16"
    (models / "empty").mkdir()
    assert artifact.main(["seal", "--model-dir", str(models), "--artifact-id", "empty"]) == 1


def test_gc_keeps_the_active_artifact_and_one_rollback(models):
    active = sealed(models / ID, ID)
    older = sealed(models / "bison-1-fp8-fast", "bison-1-fp8-fast", "fp8_fast")
    newer = sealed(models / "bison-1-q8-exact", "bison-1-q8-exact", "q8_exact")
    os.utime(older / ".READY", (1_000_000, 1_000_000))
    os.utime(newer / ".READY", (2_000_000, 2_000_000))
    staging = models / "bison-1-fp8-fast.partial"
    staging.mkdir()
    (staging / "half-written.bin").write_bytes(b"\x00" * 100)
    replaced = models / f"{ID}.old.1700000000"
    replaced.mkdir()
    (models / "notes.txt").write_text("not a directory", encoding="utf-8")
    everything = (active, older, newer, staging, replaced, models / "bison-1", models / "notes.txt")

    assert artifact.main(["gc", "--model-dir", str(models), "--artifact-id", ID, "--dry-run"]) == 0
    assert all(p.exists() for p in everything), "--dry-run deleted something"

    assert artifact.main(["gc", "--model-dir", str(models), "--artifact-id", ID]) == 0
    assert active.is_dir() and newer.is_dir(), "the active artifact and the newest other one are kept"
    assert not older.exists() and not staging.exists() and not replaced.exists()
    assert (models / "bison-1").is_dir() and (models / "notes.txt").is_file(), "the BF16 source is not an artifact"
    assert artifact.verify_artifact(active, expected_id=ID)[0]

    assert artifact.main(["gc", "--model-dir", str(models), "--artifact-id", ID, "--keep-previous", "0"]) == 0
    assert active.is_dir() and not newer.exists()
    assert artifact.main(["gc", "--model-dir", str(models / "nowhere"), "--artifact-id", ID]) == 0


def test_one_schema_for_the_quantizer_and_the_manager(quant, tmp_path):
    assert quant.mf is mf and artifact.mf is mf
    path = tmp_path / "bison-1-q5.partial"
    path.mkdir()
    (path / "quant.json").write_text(json.dumps({"format": 2, "bits": 5, "revision": REV}), encoding="utf-8")
    (path / "layers.q5.bin").write_bytes(b"\x05" * 128)
    by_quantizer = quant.seal(path, "q5", compute_sha256=False)
    assert by_quantizer["schema_version"] == mf.SCHEMA_VERSION == mf.read_ready(path)["schema_version"]
    assert (by_quantizer["artifact_id"], by_quantizer["source_rev"], by_quantizer["sha256"]) == ("bison-1-q5", REV, False)
    assert artifact.verify_artifact(path, check_sha256=False, expected_id="bison-1-q5", precision="q5",
                                    source_rev=REV) == (True, artifact.verify_artifact(path, check_sha256=False)[1])


@pytest.mark.parametrize("entry", [["-m", "bison.artifact"], ["scripts/bison_artifact.py"]],
                         ids=["module", "scripts-shim"])
def test_the_command_line_entry_points(tmp_path, entry):
    """What the init container runs (`python -m bison.artifact`) and what a developer runs from a checkout. The
    tool must start without torch: checking a cached artifact imports the standard library only."""
    path = sealed(tmp_path / ID, ID)
    probe = "import sys, runpy; sys.modules['torch'] = None; sys.argv = sys.argv[1:]; " + (
        "runpy.run_module('bison.artifact', run_name='__main__')" if entry[0] == "-m"
        else "runpy.run_path(sys.argv[0], run_name='__main__')")
    name = "bison.artifact" if entry[0] == "-m" else entry[0]
    run = lambda *args: subprocess.run([sys.executable, "-c", probe, name, *args], cwd=ROOT,  # noqa: E731
                                       capture_output=True, text=True, timeout=120)
    ok = run("verify", str(path), "--expected-id", ID)
    assert ok.returncode == 0, ok.stderr
    assert "OK:" in ok.stderr and "verified 3 files" in ok.stderr
    assert run("verify", str(tmp_path / "nowhere")).returncode == 1
    assert run("ensure", "--help").returncode == 0
