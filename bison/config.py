"""Server configuration: every BISON_* setting in one dataclass, and which weights directory they select.

Nothing here imports torch or FastAPI, so the configuration and the model resolution are testable on their own.
"""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path

from . import manifest as mf

GIB = 2**30
MIB = 2**20
MODEL_NAME = "bison-1"
ALIASES = ("baseten-bison-latest", "decision-models/baseten-bison-latest")
PRECISIONS = ("fp8_mix", "fp8_fast", "q8_exact", "q5", "bf16")
PRECISION_TO_ARTIFACT = {
    "fp8_mix": "bison-1-fp8-mix",
    "fp8_fast": "bison-1-fp8-fast",
    "q8_exact": "bison-1-q8-exact",
    "q5": "bison-1-q5",
    "bf16": "bison-1",
}
AUTO_ARTIFACT_ORDER = ("bison-1-fp8-mix", "bison-1-fp8-fast", "bison-1-q8-exact", "bison-1-q5")
# Extra seconds a drain may take beyond drain_timeout_s before /healthz reports the process as stuck.
DRAIN_LIVENESS_GRACE_S = 15.0


class ConfigError(RuntimeError):
    """The configuration asks for something that is not there. Raised at load, never papered over."""


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None or raw.strip() == "" else int(raw)


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None or raw.strip() == "" else float(raw)


def env_opt_int(name: str) -> int | None:
    raw = os.environ.get(name)
    return None if raw is None or raw.strip() == "" else int(raw)


def is_loopback(host: str | None) -> bool:
    """True for 127.0.0.0/8, ::1 and `localhost`. Everything else, an unparsable value included, is not."""
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    mapped = getattr(addr, "ipv4_mapped", None)
    return (mapped or addr).is_loopback


@dataclass
class ServerConfig:
    # ---- where to listen
    host: str = "0.0.0.0"
    port: int = 8010
    mgmt_host: str = "0.0.0.0"
    mgmt_port: int = 9010                  # /healthz, /readyz, /metrics, /drain; 0 turns the listener off
    expose_mgmt_on_api_port: bool = False  # also answer /healthz, /readyz, /metrics on `port`
    # ---- which weights
    model: str = ""                        # the released BF16 checkpoint (default <model_dir>/bison-1)
    model_dir: str = "/models"
    artifact_id: str = ""
    quant_dir: str = ""
    precision: str = ""                    # what the operator expects to be served; checked against the weights
    exact: bool = False
    require_resident: bool = False         # fail the load unless every layer is in VRAM (nothing streamed)
    require_fast_attn: bool = False        # fail the load unless the Triton attention kernels run
    # ---- admission and limits
    max_queue: int = 16
    max_body: int = 64 * MIB
    max_batch_items: int = 16
    max_coalesced_questions: int = 64
    max_questions: int = 64
    max_images: int = 16
    max_video_frames: int = 32
    max_image_pixels: int = 25_000_000
    coalesce_window_ms: float = 0.0
    vision_cache_mib: int | None = None    # None: the engine picks (2048 MiB from 38 GiB of VRAM, else 256)
    # ---- time budgets
    request_timeout_s: float = 120.0
    drain_timeout_s: float = 30.0          # after SIGTERM: in-flight requests get this long to finish
    watchdog_s: float = 180.0
    warmup: bool = True
    exit_on_load_error: bool = False
    # ---- who may call
    api_key: str = ""
    ui_password: str = ""
    allow_unauthenticated: bool = False
    metrics_auth: bool = False
    cpu_workers: int = min(8, os.cpu_count() or 4)

    @property
    def has_credentials(self) -> bool:
        return bool(self.api_key or self.ui_password)

    @property
    def loopback_bind(self) -> bool:
        return is_loopback(self.host)

    @property
    def auth_mode(self) -> str:
        """`credentials`, `open` (BISON_ALLOW_UNAUTHENTICATED=1), `loopback` (no credentials, bound to loopback:
        only loopback peers without proxy headers get in) or `closed` (no credentials on a public bind: every
        request is refused)."""
        if self.has_credentials:
            return "credentials"
        if self.allow_unauthenticated:
            return "open"
        return "loopback" if self.loopback_bind else "closed"


def config_from_env() -> ServerConfig:
    return ServerConfig(
        host=os.environ.get("BISON_HOST", "0.0.0.0"),
        port=env_int("BISON_PORT", 8010),
        mgmt_host=os.environ.get("BISON_MGMT_HOST", "0.0.0.0"),
        mgmt_port=env_int("BISON_MGMT_PORT", 9010),
        expose_mgmt_on_api_port=env_bool("BISON_EXPOSE_MGMT_ON_API_PORT", False),
        model=os.environ.get("BISON_MODEL", ""),
        model_dir=os.environ.get("BISON_MODEL_DIR", "/models"),
        artifact_id=os.environ.get("BISON_ARTIFACT_ID", ""),
        quant_dir=os.environ.get("BISON_QUANT_DIR", ""),
        precision=os.environ.get("BISON_PRECISION", ""),
        exact=env_bool("BISON_EXACT", False),
        require_resident=env_bool("BISON_REQUIRE_RESIDENT", False),
        require_fast_attn=env_bool("BISON_REQUIRE_FAST_ATTN", False),
        max_queue=env_int("BISON_MAX_QUEUE", 16),
        max_body=env_int("BISON_MAX_BODY_MB", 64) * MIB,
        max_batch_items=env_int("BISON_MAX_BATCH_ITEMS", 16),
        max_coalesced_questions=env_int("BISON_MAX_COALESCED_QUESTIONS", 64),
        max_questions=env_int("BISON_MAX_QUESTIONS", 64),
        max_images=env_int("BISON_MAX_IMAGES", 16),
        max_video_frames=env_int("BISON_MAX_VIDEO_FRAMES", 32),
        max_image_pixels=env_int("BISON_MAX_IMAGE_PIXELS", 25_000_000),
        coalesce_window_ms=env_float("BISON_COALESCE_WINDOW_MS", 0.0),
        vision_cache_mib=env_opt_int("BISON_VISION_CACHE_MIB"),
        request_timeout_s=env_float("BISON_REQUEST_TIMEOUT_S", 120.0),
        drain_timeout_s=env_float("BISON_DRAIN_TIMEOUT_S", 30.0),
        watchdog_s=env_float("BISON_WATCHDOG_S", 180.0),
        warmup=env_bool("BISON_WARMUP", True),
        exit_on_load_error=env_bool("BISON_EXIT_ON_LOAD_ERROR", False),
        api_key=os.environ.get("BISON_API_KEY", ""),
        ui_password=os.environ.get("BISON_UI_PASSWORD", ""),
        allow_unauthenticated=env_bool("BISON_ALLOW_UNAUTHENTICATED", False),
        metrics_auth=env_bool("BISON_METRICS_AUTH", False),
    )


@dataclass(frozen=True)
class ResolvedModel:
    model_path: str        # what StreamDecisionEngine gets as model_path
    quant_dir: str | None  # its quant_dir (None for the released BF16 weights)
    artifact_id: str
    precision: str         # read from the weights (quant.json), not from the configuration


def _weights_dir(path: Path, what: str) -> str:
    """The precision of the weights in `path`, which has to exist and hold some."""
    if not path.is_dir():
        raise ConfigError(f"{what}: {path} does not exist")
    precision = mf.quant_precision(path)
    if precision is None:
        raise ConfigError(f"{what}: {path} holds no weights (no quant.json and no model.safetensors)")
    return precision


def _resolved(path: Path, precision: str, base_model: Path) -> ResolvedModel:
    if precision == "bf16":
        return ResolvedModel(str(path), None, path.name, precision)
    if (path / "config.json").is_file():  # self-contained (Format 3)
        return ResolvedModel(str(path), str(path), path.name, precision)
    if not (base_model / "config.json").is_file():  # Format 2 reads config, tokenizer and vision from the BF16 dir
        raise ConfigError(f"{path} is not self-contained and the BF16 checkpoint {base_model} it needs is missing")
    return ResolvedModel(str(base_model), str(path), path.name, precision)


def resolve_model(cfg: ServerConfig) -> ResolvedModel:
    """The weights directory the configuration selects, and the precision it really holds.

    Whatever is named explicitly (BISON_QUANT_DIR, BISON_ARTIFACT_ID, BISON_PRECISION, BISON_EXACT) has to exist:
    there is no fallback to another artifact or to BF16, because a server that quietly serves different weights
    than it was configured for cannot be told apart from a healthy one. With nothing named, the best quantized
    artifact in the model directory is used, then the BF16 checkpoint. If BISON_PRECISION is set it must match
    what the directory holds."""
    model_dir = Path(cfg.model_dir)
    base_model = Path(cfg.model) if cfg.model else (model_dir / "bison-1")
    want = "bf16" if cfg.exact else cfg.precision
    if want and want not in PRECISIONS:
        raise ConfigError(f"BISON_PRECISION={want!r} is not one of {PRECISIONS}")

    if cfg.quant_dir:
        path = Path(cfg.quant_dir)
        found = _resolved(path, _weights_dir(path, f"BISON_QUANT_DIR={cfg.quant_dir}"), base_model)
    elif cfg.artifact_id:
        path = model_dir / cfg.artifact_id
        found = _resolved(path, _weights_dir(path, f"BISON_ARTIFACT_ID={cfg.artifact_id}"), base_model)
    elif want == "bf16":
        found = _resolved(base_model, _weights_dir(base_model, "the BF16 checkpoint"), base_model)
    elif want:
        path = model_dir / PRECISION_TO_ARTIFACT[want]
        found = _resolved(path, _weights_dir(path, f"BISON_PRECISION={want}"), base_model)
    else:
        for name in AUTO_ARTIFACT_ORDER:
            if (model_dir / name / "quant.json").is_file():
                path = model_dir / name
                break
        else:
            path = base_model
        found = _resolved(path, _weights_dir(path, f"no artifact configured and none found in {model_dir}"),
                          base_model)

    if want and found.precision != want:
        raise ConfigError(f"configured precision is {want!r} but {found.quant_dir or found.model_path} holds "
                          f"{found.precision!r} weights")
    return found
