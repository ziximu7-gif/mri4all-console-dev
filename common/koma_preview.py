"""Explicit, serializable CPU preview request. No scanner/hardware configuration."""
import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


MAX_PREVIEW_THREADS = 256
MAX_PREVIEW_TIMEOUT_S = 7200
DEFAULT_PREVIEW_TIMEOUT_S = 900


def available_cpu_count() -> int:
    """Use the process affinity, not the host CPU count, where supported."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError, NotImplementedError):
        count = os.cpu_count() or 1
    return max(1, min(count, MAX_PREVIEW_THREADS))


class KomaPreviewOptions(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)

    sampling: Literal['stratified', 'lattice'] = 'stratified'
    threads: int = Field(ge=1, le=MAX_PREVIEW_THREADS)
    timeout_s: int = Field(default=DEFAULT_PREVIEW_TIMEOUT_S, ge=1,
                           le=MAX_PREVIEW_TIMEOUT_S)


def default_koma_preview() -> KomaPreviewOptions:
    # The validated reference used 8 threads on a 12-vCPU VM. Cap the
    # default, without imposing the same fixed thread count on smaller VMs.
    return KomaPreviewOptions(threads=min(8, available_cpu_count()))


def validate_cpu_capacity(options: KomaPreviewOptions) -> KomaPreviewOptions:
    # Check again in the acquisition service: it can have a different affinity.
    # Never silently change the serialized simulation request.
    options = KomaPreviewOptions.model_validate(options.model_dump())
    if options.threads > available_cpu_count():
        raise ValueError(f'Koma request needs {options.threads} threads; '
                         f'only {available_cpu_count()} CPUs available')
    return options
