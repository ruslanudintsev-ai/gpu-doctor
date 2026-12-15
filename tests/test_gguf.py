from __future__ import annotations

import os
import struct
import tempfile
import unittest

from gpu_doctor.gguf import GgufError, read_gguf_metadata


def enc_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv_string(key: str, value: str) -> bytes:
    return enc_string(key) + struct.pack("<I", 8) + enc_string(value)


def kv_u32(key: str, value: int) -> bytes:
    return enc_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def kv_u32_array(key: str, values: list) -> bytes:
    raw = struct.pack("<I", 4) + struct.pack("<Q", len(values))
    raw += b"".join(struct.pack("<I", value) for value in values)
    return enc_string(key) + struct.pack("<I", 9) + raw


def gguf_header(kv_count: int) -> bytes:
    return b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", kv_count)


class GgufTests(unittest.TestCase):
    def test_reads_scalar_metadata_and_stops_early(self) -> None:
        entries = [
            kv_string("general.architecture", "llama"),
            kv_u32("llama.block_count", 32),
            kv_u32("llama.embedding_length", 4096),
            kv_u32("llama.attention.head_count", 32),
            kv_u32("llama.attention.head_count_kv", 8),
            # Declared in kv_count but truncated: reader must stop before this.
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.gguf")
            with open(path, "wb") as handle:
                handle.write(gguf_header(6) + b"".join(entries))
            metadata = read_gguf_metadata(path)
        self.assertEqual(metadata["general.architecture"], "llama")
        self.assertEqual(metadata["llama.block_count"], 32)
        self.assertEqual(metadata["llama.attention.head_count_kv"], 8)

    def test_reads_array_value(self) -> None:
        entries = [
            kv_string("general.architecture", "llama"),
            kv_u32("llama.block_count", 2),
            kv_u32("llama.embedding_length", 128),
            kv_u32("llama.attention.head_count", 8),
            kv_u32_array("llama.attention.head_count_kv", [4, 4]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.gguf")
            with open(path, "wb") as handle:
                handle.write(gguf_header(5) + b"".join(entries))
            metadata = read_gguf_metadata(path)
        self.assertEqual(metadata["llama.attention.head_count_kv"], [4, 4])

    def test_invalid_magic_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.gguf")
            with open(path, "wb") as handle:
                handle.write(b"NOPE" + b"\x00" * 20)
            with self.assertRaises(GgufError):
                read_gguf_metadata(path)

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(GgufError):
            read_gguf_metadata("definitely-missing-model.gguf")

    def test_truncated_header_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "short.gguf")
            with open(path, "wb") as handle:
                handle.write(b"GGUF\x03\x00")
            with self.assertRaises(GgufError):
                read_gguf_metadata(path)


if __name__ == "__main__":
    unittest.main()
