"""Minimal GGUF metadata reader for local model files.

Only the metadata header is parsed, and only until the architecture fields
needed for KV-cache estimates are found, so large tokenizer arrays are not
loaded into memory.
"""

from __future__ import annotations

import os
import struct
from typing import Any, BinaryIO, Dict, Optional, Set

GGUF_MAGIC = b"GGUF"

_SCALAR_FORMATS = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_MAX_ARRAY_ITEMS = 4096


class GgufError(RuntimeError):
    """Raised when a GGUF file cannot be read or has an invalid header."""


def _read_exact(handle: BinaryIO, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise GgufError("Unexpected end of GGUF file.")
    return data


def _read_u32(handle: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(handle, 4))[0]


def _read_u64(handle: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(handle, 8))[0]


def _read_string(handle: BinaryIO) -> str:
    length = _read_u64(handle)
    if length > 16 * 1024 * 1024:
        raise GgufError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(handle, length)
    return raw.decode("utf-8", errors="replace")


def _skip_value(handle: BinaryIO, value_type: int) -> None:
    if value_type in _SCALAR_FORMATS:
        size = _SCALAR_FORMATS[value_type][1]
        handle.seek(size, os.SEEK_CUR)
        return
    if value_type == _TYPE_STRING:
        length = _read_u64(handle)
        handle.seek(length, os.SEEK_CUR)
        return
    if value_type == _TYPE_ARRAY:
        element_type = _read_u32(handle)
        count = _read_u64(handle)
        if element_type in _SCALAR_FORMATS:
            handle.seek(_SCALAR_FORMATS[element_type][1] * count, os.SEEK_CUR)
            return
        for _ in range(count):
            _skip_value(handle, element_type)
        return
    raise GgufError(f"Unknown GGUF value type: {value_type}")


def _read_value(handle: BinaryIO, value_type: int) -> Any:
    if value_type in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[value_type]
        return struct.unpack(fmt, _read_exact(handle, size))[0]
    if value_type == _TYPE_STRING:
        return _read_string(handle)
    if value_type == _TYPE_ARRAY:
        element_type = _read_u32(handle)
        count = _read_u64(handle)
        if count > _MAX_ARRAY_ITEMS:
            for _ in range(count):
                _skip_value(handle, element_type)
            return None
        return [_read_value(handle, element_type) for _ in range(count)]
    raise GgufError(f"Unknown GGUF value type: {value_type}")


def read_gguf_metadata(
    path: str,
    required_keys: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Read GGUF key/value metadata from ``path``.

    When ``required_keys`` is omitted, reading stops as soon as the fields
    needed for KV-cache estimation are available.
    """
    if not os.path.isfile(path):
        raise GgufError(f"GGUF file not found: {path}")
    auto_required = required_keys is None
    required: Set[str] = set(required_keys or ())
    metadata: Dict[str, Any] = {}
    try:
        with open(path, "rb") as handle:
            if _read_exact(handle, 4) != GGUF_MAGIC:
                raise GgufError("Not a GGUF file (invalid magic).")
            version = _read_u32(handle)
            if version not in (1, 2, 3):
                raise GgufError(f"Unsupported GGUF version: {version}")
            _tensor_count = _read_u64(handle)
            kv_count = _read_u64(handle)
            for _ in range(kv_count):
                key = _read_string(handle)
                value_type = _read_u32(handle)
                if key not in required and value_type in (_TYPE_ARRAY,) and auto_required:
                    # Parse small arrays (for example head_count_kv per layer),
                    # skip large ones such as tokenizer vocabularies.
                    position = handle.tell()
                    element_type = _read_u32(handle)
                    count = _read_u64(handle)
                    if element_type in _SCALAR_FORMATS and count > _MAX_ARRAY_ITEMS:
                        handle.seek(_SCALAR_FORMATS[element_type][1] * count, os.SEEK_CUR)
                        continue
                    handle.seek(position)
                value = _read_value(handle, value_type)
                metadata[key] = value
                if auto_required and key == "general.architecture" and isinstance(value, str):
                    arch = value
                    required = {
                        "general.architecture",
                        f"{arch}.block_count",
                        f"{arch}.attention.head_count",
                        f"{arch}.attention.head_count_kv",
                        f"{arch}.embedding_length",
                    }
                if required and required.issubset(metadata.keys()):
                    break
    except GgufError:
        raise
    except (OSError, struct.error) as exc:
        raise GgufError(f"Failed to read GGUF metadata: {exc}") from exc
    return metadata
