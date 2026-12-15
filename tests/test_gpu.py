from __future__ import annotations

import subprocess
import unittest

from gpu_doctor.gpu import (
    NvidiaSmiError,
    parse_gpus,
    parse_processes,
    query_gpus,
    query_processes,
)


def completed(stdout: str = "", stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


class ParseGpuTests(unittest.TestCase):
    def test_parse_single_gpu(self) -> None:
        output = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 1024 MiB, 5120 MiB, 621.47\n"
        gpus = parse_gpus(output)
        self.assertEqual(len(gpus), 1)
        gpu = gpus[0]
        self.assertEqual(gpu.name, "NVIDIA GeForce RTX 3060 Laptop GPU")
        self.assertEqual(gpu.memory_total_mib, 6144)
        self.assertAlmostEqual(gpu.memory_free_gib, 5.0)
        self.assertEqual(gpu.driver_version, "621.47")

    def test_parse_multiple_gpus_and_unknown_driver(self) -> None:
        output = (
            "NVIDIA GeForce RTX 3060, 12288 MiB, 100 MiB, 12188 MiB, 550.54\n"
            "NVIDIA GeForce GTX 1060, 6144 MiB, 0 MiB, 6144 MiB, [N/A]\n"
        )
        gpus = parse_gpus(output)
        self.assertEqual(len(gpus), 2)
        self.assertIsNone(gpus[1].driver_version)

    def test_parse_skips_malformed_lines(self) -> None:
        output = "garbage\nNVIDIA A10, 23028 MiB, 500 MiB, 22528 MiB, 535.1\n"
        gpus = parse_gpus(output)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].driver_version, "535.1")


class ParseProcessTests(unittest.TestCase):
    def test_parse_processes(self) -> None:
        output = "1234, ollama.exe, 2048\n5678, python.exe, 256\n"
        processes = parse_processes(output)
        self.assertEqual([p.pid for p in processes], [1234, 5678])
        self.assertEqual(processes[0].process_name, "ollama.exe")
        self.assertAlmostEqual(processes[0].used_memory_gib, 2.0)

    def test_empty_process_output(self) -> None:
        self.assertEqual(parse_processes(""), [])


class QueryTests(unittest.TestCase):
    def test_query_gpus_calls_expected_command(self) -> None:
        calls = []

        def runner(args, **kwargs):
            calls.append(args)
            return completed("NVIDIA RTX 4090, 24564 MiB, 0 MiB, 24564 MiB, 560.35\n")

        gpus = query_gpus(runner=runner, executable="nvidia-smi")
        self.assertEqual(len(gpus), 1)
        self.assertIn("--query-gpu=name,memory.total,memory.used,memory.free,driver_version", calls[0])

    def test_missing_nvidia_smi_raises_helpful_error(self) -> None:
        def runner(args, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        with self.assertRaises(NvidiaSmiError) as ctx:
            query_gpus(runner=runner)
        self.assertIn("nvidia-smi", str(ctx.exception))

    def test_query_processes_returns_empty_on_failure(self) -> None:
        def runner(args, **kwargs):
            return completed(returncode=1, stderr="nvidia-smi failed")

        self.assertEqual(query_processes(runner=runner), [])


if __name__ == "__main__":
    unittest.main()
