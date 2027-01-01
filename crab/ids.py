from __future__ import annotations

import re
from dataclasses import dataclass
from uuid import uuid4

_SAFE_ID_MAX_LEN = 128
_SAFE_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


def _validate_safe_id(value: object, *, label: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    if not value:
        raise ValueError(f"{label} must be non-empty")
    if (
        len(value) > _SAFE_ID_MAX_LEN
        or ".." in value
        or _SAFE_ID_RE.fullmatch(value) is None
    ):
        raise ValueError(
            f"invalid {label}: {value!r} "
            "(must be 1..128 chars matching ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ without '..')"
        )


@dataclass(frozen=True, order=True)
class SandboxId:
    value: str

    def __post_init__(self) -> None:
        _validate_safe_id(self.value, label="sandbox id")

    def __str__(self) -> str:
        return self.value

    @classmethod
    def new(cls, prefix: str = "sbx") -> "SandboxId":
        return cls(f"{prefix}-{uuid4().hex[:12]}")


@dataclass(frozen=True, order=True)
class CheckpointId:
    value: str

    def __post_init__(self) -> None:
        _validate_safe_id(self.value, label="checkpoint id")

    def __str__(self) -> str:
        return self.value

    @classmethod
    def new(cls, prefix: str = "ckpt") -> "CheckpointId":
        return cls(f"{prefix}-{uuid4().hex[:12]}")


@dataclass(frozen=True, order=True)
class JobId:
    value: str

    def __post_init__(self) -> None:
        _validate_safe_id(self.value, label="job id")

    def __str__(self) -> str:
        return self.value

    @classmethod
    def new(cls, prefix: str = "job") -> "JobId":
        return cls(f"{prefix}-{uuid4().hex[:12]}")
