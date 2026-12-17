"""Canonical digest and fail-closed signature verification for the Aurelius kernel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical_kernel_digest(kernel: dict) -> str:
    body = {key: value for key, value in kernel.items() if key != "signature"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_kernel_signature(kernel: dict) -> dict:
    signature = kernel.get("signature")
    if not isinstance(signature, str) or signature == "placeholder":
        raise ValueError("kernel signature is missing or placeholder")
    if signature != canonical_kernel_digest(kernel):
        raise ValueError("kernel signature does not match canonical kernel body")
    return kernel


def load_kernel(path: str | Path) -> dict:
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"unable to read kernel file: {path}") from exc
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("kernel JSON must be an object")
    return verify_kernel_signature(data)
