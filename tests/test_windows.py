from __future__ import annotations

import json
import subprocess
import unittest

from gpu_doctor.gpu import GpuInfo
from gpu_doctor.windows import (
    GpuAdapterMemory,
    WddmMemoryInfo,
    effective_free_vram_bytes,
    is_ollama_related_process,
    parse_gpu_events,
    parse_wddm_memory,
    query_gpu_reset_events,
    query_wddm_memory,
)

GIB = 1024 ** 3


def completed(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


class ParseWddmTests(unittest.TestCase):
    def sample_payload(self) -> dict:
        return {
            "adapters": [
                {
                    "Name": "luid_0x00000000_0x0000E7FB_phys_0",
                    "DedicatedUsage": 0,
                    "SharedUsage": 8192,
                    "TotalCommitted": 1949696,
                },
                {
                    "Name": "luid_0x00000000_0x0000D6B0_phys_0",
                    "DedicatedUsage": 466321408,
                    "SharedUsage": 890601472,
                    "TotalCommitted": 2908680192,
                },
            ],
            "processes": [
                {
                    "Name": "pid_20512_luid_0x00000000_0x0000D6B0_phys_0",
                    "Pid": 20512,
                    "ProcessName": "chrome",
                    "DedicatedUsage": 1015808,
                    "SharedUsage": 3657728,
                },
                {
                    "Name": "pid_22608_luid_0x00000000_0x0000D6B0_phys_0",
                    "Pid": 22608,
                    "ProcessName": "msedge",
                    "DedicatedUsage": 222412800,
                    "SharedUsage": 455393280,
                },
                {
                    "Name": "pid_70408_luid_0x00000000_0x0000E7FB_phys_0",
                    "Pid": 70408,
                    "ProcessName": "other",
                    "DedicatedUsage": 5000000,
                    "SharedUsage": 0,
                },
            ],
        }

    def test_primary_adapter_and_process_filtering(self) -> None:
        info = parse_wddm_memory(self.sample_payload())
        assert info is not None
        adapter = info.primary_adapter
        assert adapter is not None
        self.assertTrue(adapter.name.endswith("0x0000D6B0_phys_0"))
        self.assertAlmostEqual(adapter.dedicated_usage_gib, 466321408 / GIB)
        processes = info.primary_processes
        self.assertEqual([proc.process_name for proc in processes], ["msedge", "chrome"])
        self.assertEqual(processes[0].pid, 22608)

    def test_single_object_lists_are_accepted(self) -> None:
        payload = {
            "adapters": {"Name": "luid_0x1_0x2_phys_0", "DedicatedUsage": 100, "SharedUsage": 5},
            "processes": {
                "Name": "pid_7_luid_0x1_0x2_phys_0",
                "Pid": 7,
                "ProcessName": "ollama",
                "DedicatedUsage": 50,
                "SharedUsage": 1,
            },
        }
        info = parse_wddm_memory(payload)
        assert info is not None
        self.assertEqual(len(info.adapters), 1)
        self.assertEqual(info.primary_processes[0].process_name, "ollama")

    def test_pid_parsed_from_name_when_missing(self) -> None:
        payload = {
            "adapters": [{"Name": "luid_0x1_0x2_phys_0", "DedicatedUsage": 100, "SharedUsage": 0}],
            "processes": [
                {
                    "Name": "pid_42_luid_0x1_0x2_phys_0",
                    "DedicatedUsage": "10",
                    "SharedUsage": "20",
                }
            ],
        }
        info = parse_wddm_memory(payload)
        assert info is not None
        proc = info.primary_processes[0]
        self.assertEqual(proc.pid, 42)
        self.assertEqual(proc.dedicated_usage_bytes, 10)
        self.assertEqual(proc.shared_usage_bytes, 20)

    def test_parse_command_line(self) -> None:
        payload = {
            "adapters": [
                {"Name": "luid_0x1_0x2_phys_0", "DedicatedUsage": 100, "SharedUsage": 0}
            ],
            "processes": [
                {
                    "Name": "pid_10_luid_0x1_0x2_phys_0",
                    "Pid": 10,
                    "ProcessName": "ollama",
                    "CommandLine": "ollama runner --model secret.gguf",
                    "DedicatedUsage": 50,
                    "SharedUsage": 0,
                }
            ],
        }
        info = parse_wddm_memory(payload)
        assert info is not None
        self.assertEqual(
            info.primary_processes[0].command_line, "ollama runner --model secret.gguf"
        )

    def test_invalid_payloads(self) -> None:
        self.assertIsNone(parse_wddm_memory(None))
        self.assertIsNone(parse_wddm_memory({}))
        self.assertIsNone(parse_wddm_memory({"adapters": [], "processes": []}))


class QueryWddmTests(unittest.TestCase):
    def test_non_windows_skips_runner(self) -> None:
        calls = []

        def runner(args, **kwargs):
            calls.append(args)
            return completed("")

        self.assertIsNone(query_wddm_memory(runner=runner, platform="linux"))
        self.assertEqual(calls, [])

    def test_windows_parses_json(self) -> None:
        payload = {
            "adapters": [{"Name": "luid_0x1_0x2_phys_0", "DedicatedUsage": 100, "SharedUsage": 0}],
            "processes": [],
        }
        calls = []

        def runner(args, **kwargs):
            calls.append(args)
            return completed("\ufeff" + json.dumps(payload))

        info = query_wddm_memory(runner=runner, platform="win32")
        assert info is not None
        self.assertEqual(len(info.adapters), 1)
        self.assertEqual(calls[0][0], "powershell")

    def test_failures_return_none(self) -> None:
        def bad_runner(args, **kwargs):
            return completed("not json")

        self.assertIsNone(query_wddm_memory(runner=bad_runner, platform="win32"))

        def failing_runner(args, **kwargs):
            return completed(returncode=1)

        self.assertIsNone(query_wddm_memory(runner=failing_runner, platform="win32"))

        def missing_runner(args, **kwargs):
            raise FileNotFoundError("powershell")

        self.assertIsNone(query_wddm_memory(runner=missing_runner, platform="win32"))


class ProcessClassificationTests(unittest.TestCase):
    def test_ollama_related_names(self) -> None:
        from gpu_doctor.windows import GpuProcessMemory

        def proc(name: str) -> GpuProcessMemory:
            return GpuProcessMemory(
                pid=1, process_name=name, dedicated_usage_bytes=0, shared_usage_bytes=0
            )

        for name in ("ollama", "Ollama.exe", "llama-server", "llama_server", "llama.cpp-runner"):
            self.assertTrue(is_ollama_related_process(proc(name)), name)
        for name in ("chrome", "dwm", "python", ""):
            self.assertFalse(is_ollama_related_process(proc(name)), name)


class GpuEventsTests(unittest.TestCase):
    def test_parse_gpu_events(self) -> None:
        payload = [
            {
                "TimeCreated": "2026-12-01T10:00:00Z",
                "Id": 4101,
                "ProviderName": "Display",
                "LevelDisplayName": "Warning",
            }
        ]
        info = parse_gpu_events(payload, days=7)
        self.assertEqual(info.days, 7)
        self.assertEqual(len(info.events), 1)
        self.assertEqual(info.events[0].event_id, 4101)
        self.assertEqual(info.to_dict()["events"][0]["provider"], "Display")
        self.assertEqual(parse_gpu_events(None).events, [])
        single = parse_gpu_events({"TimeCreated": "t", "Id": 4101}, days=3)
        self.assertEqual(len(single.events), 1)

    def test_query_gpu_reset_events(self) -> None:
        payload = [
            {
                "TimeCreated": "2026-12-01T10:00:00Z",
                "Id": 4101,
                "ProviderName": "Display",
                "LevelDisplayName": "Warning",
            }
        ]

        def runner(args, **kwargs):
            self.assertEqual(args[0], "powershell")
            return completed(json.dumps(payload))

        info = query_gpu_reset_events(runner=runner, platform="win32")
        assert info is not None
        self.assertEqual(len(info.events), 1)
        self.assertIsNone(query_gpu_reset_events(runner=runner, platform="linux"))

    def test_query_gpu_reset_events_failures(self) -> None:
        def bad_runner(args, **kwargs):
            return completed("not json")

        self.assertIsNone(query_gpu_reset_events(runner=bad_runner, platform="win32"))

        def missing_runner(args, **kwargs):
            raise FileNotFoundError("powershell")

        self.assertIsNone(query_gpu_reset_events(runner=missing_runner, platform="win32"))

        def empty_runner(args, **kwargs):
            return completed("")

        info = query_gpu_reset_events(runner=empty_runner, platform="win32")
        assert info is not None
        self.assertEqual(info.events, [])


class EffectiveFreeTests(unittest.TestCase):
    def test_uses_wddm_dedicated_when_higher_than_nvidia_used(self) -> None:
        gpu = GpuInfo("RTX 3060", 6144, 100, 6000, "621.47")
        wddm = WddmMemoryInfo(
            adapters=[
                GpuAdapterMemory(
                    name="luid_0x1_0x2_phys_0",
                    dedicated_usage_bytes=2 * GIB,
                    shared_usage_bytes=0,
                )
            ]
        )
        self.assertEqual(effective_free_vram_bytes([gpu], wddm), 4 * GIB)

    def test_falls_back_to_nvidia_free_without_wddm(self) -> None:
        gpu = GpuInfo("RTX 3060", 6144, 1024, 5120, "621.47")
        self.assertEqual(effective_free_vram_bytes([gpu], None), 5120 * 1024 * 1024)

    def test_no_gpu_returns_none(self) -> None:
        self.assertIsNone(effective_free_vram_bytes([], None))


if __name__ == "__main__":
    unittest.main()
