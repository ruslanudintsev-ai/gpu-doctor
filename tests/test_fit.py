from __future__ import annotations

import contextlib
import io
import json
import os
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

from gpu_doctor.cli import main
from gpu_doctor.fit import (
    FitCollection,
    FitResult,
    collect_fit,
    fit_model,
    fit_size,
    parse_size,
)
from gpu_doctor.report import format_fit, format_fit_collection

GIB = 1024 ** 3
GPU_CSV = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 1024 MiB, 5120 MiB, 621.47\n"


def completed(stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def fake_nvidia_smi() -> object:
    def runner(args, **kwargs):
        if any("compute-apps" in str(part) for part in args):
            return completed("")
        if any("--query-gpu" in str(part) for part in args):
            return completed(GPU_CSV)
        return completed("CUDA Version: 12.8\n")

    return runner


def _enc(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_llama_gguf(path: str) -> None:
    entries = [
        ("general.architecture", 8, _enc("llama")),
        ("llama.block_count", 4, struct.pack("<I", 32)),
        ("llama.embedding_length", 4, struct.pack("<I", 4096)),
        ("llama.attention.head_count", 4, struct.pack("<I", 32)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", 8)),
    ]
    data = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)
        + struct.pack("<Q", len(entries))
    )
    for key, value_type, raw in entries:
        data += _enc(key) + struct.pack("<I", value_type) + raw
    with open(path, "wb") as handle:
        handle.write(data)


class SizeParsingTests(unittest.TestCase):
    def test_parse_units(self) -> None:
        self.assertEqual(parse_size("4.5GiB"), int(4.5 * GIB))
        self.assertEqual(parse_size("4096MiB"), 4096 * 1024 ** 2)
        self.assertEqual(parse_size("1.5g"), int(1.5 * GIB))
        self.assertEqual(parse_size("1024"), 1024)
        self.assertEqual(parse_size("2 GB"), 2 * GIB)

    def test_invalid_sizes(self) -> None:
        for value in ("", "abc", "10XB", "-5GiB"):
            with self.assertRaises(ValueError):
                parse_size(value)


class FitModelTests(unittest.TestCase):
    def setUp(self) -> None:
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.dir = tempdir.name
        self.gguf = os.path.join(self.dir, "model.gguf")
        write_llama_gguf(self.gguf)

    def test_fit_model_recommends_largest_fitting_context(self) -> None:
        result = fit_model(self.gguf, free_bytes=GIB, contexts=[2048, 4096, 8192, 16384])
        self.assertEqual(result.model_name, "model.gguf")
        fits = {candidate.ctx_size: candidate.fits_vram for candidate in result.candidates}
        self.assertEqual(fits, {2048: True, 4096: True, 8192: False, 16384: False})
        self.assertEqual(result.recommended_ctx_size, 4096)
        self.assertTrue(result.fits_vram)
        self.assertAlmostEqual(result.kv_per_1k_tokens_gib or 0, 0.125)
        data = result.to_dict()
        self.assertEqual(data["recommended_ctx_size"], 4096)
        text = format_fit(result)
        self.assertIn("GPU Doctor Fit", text)
        self.assertIn("Recommended ctx_size: 4096", text)

    def test_fit_model_without_free_vram(self) -> None:
        result = fit_model(self.gguf, free_bytes=None, contexts=[2048])
        self.assertTrue(all(candidate.fits_vram is None for candidate in result.candidates))
        self.assertIsNone(result.recommended_ctx_size)
        self.assertTrue(any("Free VRAM is unknown" in note for note in result.notes))

    def test_fit_model_bad_gguf_skips_kv(self) -> None:
        bad = os.path.join(self.dir, "bad.gguf")
        with open(bad, "wb") as handle:
            handle.write(b"not a gguf")
        result = fit_model(bad, free_bytes=GIB, contexts=[2048])
        self.assertEqual(result.candidates, [])
        self.assertIsNone(result.recommended_ctx_size)
        self.assertTrue(any("GGUF metadata unavailable" in note for note in result.notes))

    def test_fit_size(self) -> None:
        fits = fit_size(4 * GIB, 5 * GIB)
        self.assertTrue(fits.fits_vram)
        self.assertEqual(fits.candidates, [])
        too_big = fit_size(6 * GIB, 5 * GIB)
        self.assertFalse(too_big.fits_vram)
        self.assertTrue(any("exceed free VRAM" in note for note in too_big.notes))
        unknown = fit_size(4 * GIB, None)
        self.assertIsNone(unknown.fits_vram)


class CollectFitTests(unittest.TestCase):
    def setUp(self) -> None:
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.dir = tempdir.name
        for name in ("a.gguf", "b.gguf"):
            write_llama_gguf(os.path.join(self.dir, name))

    def test_directory_collection(self) -> None:
        collection = collect_fit(
            path=self.dir,
            contexts=[2048, 4096],
            nvidia_smi_runner=fake_nvidia_smi(),
            wddm_memory=None,
        )
        self.assertAlmostEqual(collection.free_vram_gib or 0, 5.0)
        self.assertEqual([result.model_name for result in collection.results], ["a.gguf", "b.gguf"])
        self.assertIsNotNone(collection.results[0].recommended_ctx_size)
        data = collection.to_dict()
        self.assertEqual(len(data["models"]), 2)
        text = format_fit_collection(collection)
        self.assertIn("GPU Doctor Fit", text)
        self.assertIn("a.gguf", text)

    def test_missing_path_raises(self) -> None:
        with self.assertRaises(ValueError):
            collect_fit(
                path=os.path.join(self.dir, "missing.gguf"),
                nvidia_smi_runner=fake_nvidia_smi(),
                wddm_memory=None,
            )

    def test_empty_directory_note(self) -> None:
        empty = os.path.join(self.dir, "empty")
        os.makedirs(empty)
        collection = collect_fit(
            path=empty,
            nvidia_smi_runner=fake_nvidia_smi(),
            wddm_memory=None,
        )
        self.assertEqual(collection.results, [])
        self.assertTrue(any("No .gguf files found" in note for note in collection.notes))

    def test_size_collection(self) -> None:
        collection = collect_fit(
            size_bytes=4 * GIB,
            nvidia_smi_runner=fake_nvidia_smi(),
            wddm_memory=None,
        )
        self.assertEqual(len(collection.results), 1)
        self.assertTrue(collection.results[0].fits_vram)


class FitCliTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch("gpu_doctor.cli.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def sample_collection(self) -> FitCollection:
        result = FitResult(
            model_path="model.gguf",
            model_name="model.gguf",
            weights_gib=4.0,
            free_vram_gib=5.0,
            recommended_ctx_size=4096,
            notes=[],
        )
        return FitCollection(free_vram_gib=5.0, results=[result], notes=[])

    def test_fit_json(self) -> None:
        out = io.StringIO()
        with mock.patch(
            "gpu_doctor.cli.collect_fit", return_value=self.sample_collection()
        ) as collect_mock:
            with contextlib.redirect_stdout(out):
                code = main(["fit", "model.gguf", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["models"][0]["model_name"], "model.gguf")
        self.assertEqual(collect_mock.call_args.kwargs["path"], "model.gguf")
        self.assertIsNone(collect_mock.call_args.kwargs["size_bytes"])

    def test_fit_size_text(self) -> None:
        out = io.StringIO()
        with mock.patch(
            "gpu_doctor.cli.collect_fit", return_value=self.sample_collection()
        ) as collect_mock:
            with contextlib.redirect_stdout(out):
                code = main(["fit", "--size", "4GiB"])
        self.assertEqual(code, 0)
        self.assertEqual(collect_mock.call_args.kwargs["size_bytes"], 4 * GIB)
        self.assertIn("GPU Doctor Fit", out.getvalue())

    def test_fit_requires_exactly_one_source(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["fit"]), 2)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["fit", "model.gguf", "--size", "4GiB"]), 2)

    def test_fit_invalid_size(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["fit", "--size", "nope"])
        self.assertEqual(code, 2)
        self.assertIn("Invalid size", err.getvalue())


if __name__ == "__main__":
    unittest.main()
