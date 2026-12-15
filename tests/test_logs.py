from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gpu_doctor.logs import (
    analyze_log_text,
    default_ollama_log_paths,
    scan_ollama_logs,
)


class LogAnalysisTests(unittest.TestCase):
    def test_cuda_fallback_messages(self) -> None:
        text = "time=... level=WARN msg=\"CUDA error: no device found\"\nmsg=\"falling back to CPU\"\n"
        codes = analyze_log_text(text)
        self.assertIn("ollama_log_cuda_fallback", codes)
        self.assertNotIn("ollama_log_memory_error", codes)

    def test_memory_error_messages(self) -> None:
        text = "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4096 MiB failed\nCUDA error: out of memory\n"
        self.assertIn("ollama_log_memory_error", analyze_log_text(text))

    def test_clean_log_has_no_codes(self) -> None:
        self.assertEqual(analyze_log_text("server started\nmodel loaded\n"), [])


class LogScanTests(unittest.TestCase):
    def test_scan_files_with_match_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "server.log"
            path.write_text(
                "CUDA error: driver insufficient\nfalling back to CPU\nall good\n",
                encoding="utf-8",
            )
            findings = scan_ollama_logs([path, Path(tmp) / "missing.log"])
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "ollama_log_cuda_fallback")
        self.assertEqual(findings[0].log_name, "server.log")
        self.assertGreaterEqual(findings[0].matches, 1)

    def test_default_paths(self) -> None:
        windows = default_ollama_log_paths(
            env={"LOCALAPPDATA": r"C:\Users\me\AppData\Local"}, platform="win32"
        )
        self.assertTrue(any(path.name == "server.log" for path in windows))
        linux = default_ollama_log_paths(env={}, platform="linux")
        self.assertTrue(any("ollama" in str(path).lower() for path in linux))


if __name__ == "__main__":
    unittest.main()
