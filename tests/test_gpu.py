from __future__ import annotations

import subprocess
import unittest

from gpu_doctor.gpu import (
    NvidiaSmiError,
    parse_amd_product_names,
    parse_amd_rocm_csv,
    parse_cuda_version,
    parse_gpus,
    parse_intel_xpu_discovery,
    parse_processes,
    query_amd_gpus,
    query_apple_gpu,
    query_cuda_version,
    query_fallback_gpus,
    query_gpus,
    query_intel_gpus,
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


class CudaVersionTests(unittest.TestCase):
    def test_parse_cuda_version(self) -> None:
        header = (
            "| NVIDIA-SMI 621.47     Driver Version: 621.47     CUDA Version: 12.8 |\n"
            "|-----------------------------------------+------------------------+------+\n"
        )
        self.assertEqual(parse_cuda_version(header), "12.8")
        self.assertEqual(
            parse_cuda_version("| NVIDIA-SMI 621.47   KMD Version: 621.47   CUDA UMD Version: 13.5 |"),
            "13.5",
        )
        self.assertIsNone(parse_cuda_version("no version here"))

    def test_query_cuda_version_returns_none_on_failure(self) -> None:
        def runner(args, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        self.assertIsNone(query_cuda_version(runner=runner))

    def test_query_cuda_version_runs_plain_nvidia_smi(self) -> None:
        calls = []

        def runner(args, **kwargs):
            calls.append(args)
            return completed("CUDA Version: 12.4\n")

        self.assertEqual(query_cuda_version(runner=runner, executable="nvidia-smi"), "12.4")
        self.assertEqual(calls[0], ["nvidia-smi"])


class ParseProcessTests(unittest.TestCase):
    def test_parse_processes(self) -> None:
        output = "1234, ollama.exe, 2048\n5678, python.exe, 256\n"
        processes = parse_processes(output)
        self.assertEqual([p.pid for p in processes], [1234, 5678])
        self.assertEqual(processes[0].process_name, "ollama.exe")
        self.assertAlmostEqual(processes[0].used_memory_gib, 2.0)

    def test_empty_process_output(self) -> None:
        self.assertEqual(parse_processes(""), [])


class NonNvidiaGpuTests(unittest.TestCase):
    def test_parse_amd_rocm_csv(self) -> None:
        output = (
            "device,VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
            "card0,17179869184,4294967296\n"
        )
        specs = parse_amd_rocm_csv(output)
        self.assertEqual(len(specs), 1)
        device, total_mib, used_mib = specs[0]
        self.assertEqual(device, "card0")
        self.assertAlmostEqual(total_mib, 16384.0)
        self.assertAlmostEqual(used_mib, 4096.0)

    def test_parse_amd_product_names(self) -> None:
        names = parse_amd_product_names("Card series: Radeon RX 7900 XTX\nCard model: 0x744c\n")
        self.assertEqual(names[0], "Radeon RX 7900 XTX")

    def test_query_amd_gpus(self) -> None:
        def runner(args, **kwargs):
            if "--showmeminfo" in args:
                return completed("device,VRAM Total Memory (B),VRAM Total Used Memory (B)\ncard0,17179869184,4294967296\n")
            if "--showproductname" in args:
                return completed("Card series: Radeon RX 7900 XTX\n")
            return completed(returncode=1)

        gpus = query_amd_gpus(runner=runner)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].vendor, "amd")
        self.assertEqual(gpus[0].name, "Radeon RX 7900 XTX")
        self.assertAlmostEqual(gpus[0].memory_total_mib, 16384.0)
        self.assertAlmostEqual(gpus[0].memory_free_mib, 12288.0)

    def test_query_apple_gpu(self) -> None:
        values = {
            "hw.memsize": "17179869184",
            "hw.pagesize": "16384",
            "vm.page_free_count": "524288",
        }

        def runner(args, **kwargs):
            if args[:2] == ["sysctl", "-n"]:
                return completed(values[args[2]] + "\n")
            return completed(returncode=1)

        self.assertEqual(query_apple_gpu(runner=runner, platform="linux"), [])
        gpus = query_apple_gpu(runner=runner, platform="darwin")
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].vendor, "apple")
        self.assertAlmostEqual(gpus[0].memory_total_mib, 16384.0)
        self.assertAlmostEqual(gpus[0].memory_free_mib, 8192.0)

    def test_parse_and_query_intel_gpus(self) -> None:
        payload = '[{"device_name": "Intel Arc A770", "memory_physical_size": 17179869184}]'
        specs = parse_intel_xpu_discovery(payload)
        self.assertEqual(specs[0][0], "Intel Arc A770")

        def runner(args, **kwargs):
            return completed(payload)

        gpus = query_intel_gpus(runner=runner)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].vendor, "intel")
        self.assertAlmostEqual(gpus[0].memory_total_mib, 16384.0)

    def test_query_fallback_order(self) -> None:
        def no_runner(args, **kwargs):
            raise FileNotFoundError("missing")

        self.assertEqual(query_fallback_gpus(runner=no_runner, platform="linux"), [])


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
