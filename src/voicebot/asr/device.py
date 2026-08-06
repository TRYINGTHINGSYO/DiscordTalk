"""Device / compute-type selection for faster-whisper (CUDA with CPU fallback)."""

from __future__ import annotations


def cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
    except Exception:
        pass
    return 0


def resolve_asr_device(
    device: str,
    compute_type: str,
    *,
    cuda_count: int | None = None,
) -> tuple[str, str]:
    """
    Resolve ASR device and compute type.

    - Prefer CUDA + float16 when requested and available.
    - Fall back to CPU + int8 when CUDA is unavailable or float16 is requested on CPU.
    """
    requested_device = (device or "cuda").strip().lower()
    requested_compute = (compute_type or "float16").strip().lower()
    available = cuda_device_count() if cuda_count is None else cuda_count

    if requested_device == "cuda":
        if available > 0:
            compute = requested_compute if requested_compute else "float16"
            if compute == "int8":
                compute = "float16"
            return "cuda", compute
        return "cpu", _cpu_compute(requested_compute)

    if requested_device == "cpu":
        return "cpu", _cpu_compute(requested_compute)

    # Pass through exotic values (e.g. auto) with a safe CPU fallback if CUDA missing.
    if requested_device == "auto":
        if available > 0:
            return "cuda", requested_compute if requested_compute != "int8" else "float16"
        return "cpu", _cpu_compute(requested_compute)

    return requested_device, requested_compute


def _cpu_compute(requested: str) -> str:
    if requested in ("float16", "float32", ""):
        # float16 is poor on CPU in CTranslate2; int8 is the practical default.
        if requested == "float32":
            return "float32"
        return "int8"
    return requested
