"""The CPU stage of a request: JSON, validation, limits, image decoding and the prefix key.

Runs in the server's thread pool, never on the event loop and never in the GPU worker: a 60 MB body is parsed and
its pictures are decoded here, in parallel with other requests, and the GPU worker receives RGB images.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import math
import warnings
from dataclasses import dataclass
from typing import Any

from ..config import ALIASES, MODEL_NAME, ServerConfig
from .errors import Problem

try:
    import orjson

    def json_loads(raw: bytes | str) -> Any:
        return orjson.loads(raw)

    def json_dumps(obj: Any) -> bytes:
        return orjson.dumps(obj)
except ImportError:
    orjson = None

    def json_loads(raw: bytes | str) -> Any:
        return json.loads(raw)

    def json_dumps(obj: Any) -> bytes:
        return json.dumps(obj, separators=(",", ":")).encode("utf-8")

IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
_ASCII_WHITESPACE = {ord(c): None for c in " \t\r\n\f\v"}


@dataclass(frozen=True)
class Limits:
    max_questions: int = 64
    max_images: int = 16
    max_video_frames: int = 32
    max_image_pixels: int = 25_000_000

    @classmethod
    def of(cls, cfg: ServerConfig) -> "Limits":
        return cls(cfg.max_questions, cfg.max_images, cfg.max_video_frames, cfg.max_image_pixels)


@dataclass
class Prepared:
    request: Any            # qev.schema.SystemOneRequest
    media: list[dict]       # engine media items with decoded RGB images
    prefix_key: str         # requests with the same key share one prefix: same state text, same media
    n_questions: int


def configure_pillow(limits: Limits) -> None:
    """Process-wide decompression-bomb guard: PIL.Image.MAX_IMAGE_PIXELS = BISON_MAX_IMAGE_PIXELS (25,000,000 by
    default). Pillow then refuses, while it reads the header, any picture over twice the limit; pictures between
    the limit and twice the limit are refused by _picture, with their size in the message. Called once at start."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = int(limits.max_image_pixels)
    warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)


def parse_body(raw: bytes) -> Any:
    """The JSON value of a request body. An empty or malformed body is a 400, not a 413 or a 500."""
    if not raw or not raw.strip():
        raise Problem(400, "the request body is empty; send a JSON object")
    try:
        return json_loads(raw)
    except ValueError as exc:  # orjson.JSONDecodeError and json.JSONDecodeError are both ValueErrors
        raise Problem(400, "the body is not valid JSON") from exc


def _picture(ref: Any, where: str, limits: Limits) -> tuple[dict, str]:
    """One picture of a request -> ({"image": RGB image, "sha256": digest}, digest of its encoded bytes)."""
    from PIL import Image

    data = ref.get("data") if isinstance(ref, dict) else ref
    if not isinstance(data, str) or not data or data.startswith(("http://", "https://")):
        raise ValueError(f"{where}: send the picture as base64 or a data: URI in `data`; URLs and paths are not read")
    if data.startswith("data:"):
        header, sep, payload = data.partition(",")
        if not header.lower().startswith("data:image/") or not sep:
            raise ValueError(f"{where}: the data: URI is not an image")
        if not header.lower().endswith(";base64"):
            raise ValueError(f"{where}: the data: URI must be base64-encoded")
    else:
        payload = data
    try:
        raw = base64.b64decode(payload.translate(_ASCII_WHITESPACE), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"{where}: the picture is not valid base64") from exc
    if not raw:
        raise ValueError(f"{where}: empty image payload")
    digest = hashlib.sha256(raw).hexdigest()
    try:
        # Image.open reads the header only: the size is known, and checked, before a single pixel is decoded.
        # Pillow's own guard (configure_pillow) refuses anything over twice the limit inside open().
        with Image.open(io.BytesIO(raw), formats=IMAGE_FORMATS) as im:
            width, height = im.size
            if width * height > limits.max_image_pixels:
                raise Problem(422, f"{where}: the picture is {width}x{height} pixels; the limit is "
                                   f"{limits.max_image_pixels} pixels")
            rgb = im.convert("RGB")
    except Problem:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise Problem(422, f"{where}: the picture has more than {limits.max_image_pixels} pixels") from exc
    except Exception as exc:
        raise ValueError(f"{where}: not a readable {'/'.join(IMAGE_FORMATS)} picture") from exc
    return {"image": rgb, "sha256": digest}, digest


def _media(raw_media: Any, limits: Limits) -> tuple[list[dict], list]:
    """Engine media items, and their structure for the prefix key: (kind, fps, hashes of its pictures) per item,
    so two images never share a key with a two-frame video, nor one video with the same frames at another fps."""
    if raw_media is None:
        return [], []
    if not isinstance(raw_media, list):
        raise ValueError("media must be a list of {type: image | video, ...} items")
    n_images = sum(1 for m in raw_media if isinstance(m, dict) and m.get("type") == "image")
    n_frames = sum(len(m["frames"]) for m in raw_media
                   if isinstance(m, dict) and m.get("type") == "video" and isinstance(m.get("frames"), list))
    if n_images > limits.max_images:
        raise ValueError(f"the request has {n_images} pictures; the limit is {limits.max_images}")
    if n_frames > limits.max_video_frames:
        raise ValueError(f"the request has {n_frames} video frames; the limit is {limits.max_video_frames}")

    media, structure = [], []
    for i, item in enumerate(raw_media):
        kind = item.get("type") if isinstance(item, dict) else None
        if kind == "image":
            pic, digest = _picture(item, f"media[{i}]", limits)
            media.append({"type": "image", **pic})
            structure.append(("image", None, (digest,)))
        elif kind == "video":
            frames = item.get("frames")
            if not isinstance(frames, list) or not frames:
                raise ValueError(f"media[{i}] (video) needs a non-empty frames list")
            fps = item.get("fps")
            if fps is None:
                fps = 1.0
            if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"media[{i}] (video): fps must be a positive number")
            pics, digests = [], []
            for j, frame in enumerate(frames):
                pic, digest = _picture(frame, f"media[{i}].frames[{j}]", limits)
                pics.append(pic)
                digests.append(digest)
            media.append({"type": "video", "fps": float(fps), "frames": pics})
            structure.append(("video", float(fps), tuple(digests)))
        else:
            raise ValueError(f"media[{i}] must be an object with type image or video")
    return media, structure


def prefix_key(state: Any, structure: list) -> str:
    """A key that is equal exactly when two requests render the same prefix: the state text as the prompt shows
    it (qev's render_state: a string as it is, anything else as indented JSON in the caller's key order, never
    re-sorted) and the media structure."""
    from qev.prompt import render_state

    blob = json.dumps({"state": render_state(state), "media": structure}, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def prepare(body: Any, limits: Limits) -> Prepared:
    """Validate one System One request body and decode its media. Raises Problem (or ValueError / pydantic's
    ValidationError, which the server reports as 422)."""
    from qev.schema import SystemOneRequest

    if not isinstance(body, dict):
        raise ValueError("the body must be a JSON object")
    name = body.get("model")
    if name is not None and name != MODEL_NAME and name not in ALIASES:
        raise Problem(404, f"model {name!r} is not served; available: {MODEL_NAME} plus aliases {sorted(ALIASES)}")
    questions = body.get("questions")
    if isinstance(questions, dict) and len(questions) > limits.max_questions:
        raise ValueError(f"the request has {len(questions)} questions; the limit is {limits.max_questions}")
    media, structure = _media(body.get("media"), limits)
    request = SystemOneRequest(state=body.get("state"), questions=questions or {})
    return Prepared(request, media, prefix_key(request.state, structure), len(request.questions))


def prepare_raw(raw: bytes, limits: Limits) -> Prepared:
    return prepare(parse_body(raw), limits)


def parse_batch(raw: bytes, max_items: int) -> list:
    body = parse_body(raw)
    if not isinstance(body, dict) or not isinstance(body.get("requests"), list):
        raise ValueError("batch body must be a JSON object with a `requests` list")
    items = body["requests"]
    if not items:
        raise ValueError("`requests` must contain at least 1 item")
    if len(items) > max_items:
        raise ValueError(f"`requests` exceeds maximum batch size of {max_items}")
    return items
