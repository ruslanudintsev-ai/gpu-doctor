from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gpu_doctor.cli import main
from gpu_doctor.config import ConfigError, config_path, load_config


class ConfigPathTests(unittest.TestCase):
    def test_env_override(self) -> None:
        path = config_path(env={"GPU_DOCTOR_CONFIG": "C:/tmp/custom.json"}, platform="win32")
        self.assertEqual(path, Path("C:/tmp/custom.json"))

    def test_windows_appdata(self) -> None:
        path = config_path(env={"APPDATA": r"C:\Users\me\AppData\Roaming"}, platform="win32")
        self.assertEqual(
            path, Path(r"C:\Users\me\AppData\Roaming") / "gpu-doctor" / "config.json"
        )

    def test_xdg_config_home(self) -> None:
        path = config_path(env={"XDG_CONFIG_HOME": "/tmp/xdg"}, platform="linux")
        self.assertEqual(path, Path("/tmp/xdg") / "gpu-doctor" / "config.json")


class LoadConfigTests(unittest.TestCase):
    def test_missing_file_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_config(Path(tmp) / "missing.json"), {})

    def test_valid_object(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"host": "http://x:1", "tokens": 8}), encoding="utf-8")
            self.assertEqual(load_config(path), {"host": "http://x:1", "tokens": 8})

    def test_invalid_json_and_non_object(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(bad)
            array = Path(tmp) / "array.json"
            array.write_text("[]", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(array)


class ConfigCliTests(unittest.TestCase):
    def test_scan_uses_config_values(self) -> None:
        config = {
            "host": "http://cfg:1234",
            "llama_host": "http://cfg:8090",
            "contexts": [1024, 2048],
            "tokens": 12,
            "timeout": 5,
            "nvidia_smi": "cfg-nvidia-smi",
        }
        with mock.patch("gpu_doctor.cli.load_config", return_value=config), mock.patch(
            "gpu_doctor.cli.scan"
        ) as scan_mock:
            out = io.StringIO()
            scan_mock.return_value = mock.Mock(to_dict=lambda redact=False: {})
            with contextlib.redirect_stdout(out):
                code = main(["scan", "--benchmark", "--json"])
        self.assertEqual(code, 0)
        kwargs = scan_mock.call_args.kwargs
        self.assertEqual(kwargs["contexts"], [1024, 2048])
        self.assertEqual(kwargs["benchmark_tokens"], 12)
        self.assertEqual(kwargs["nvidia_smi_executable"], "cfg-nvidia-smi")
        self.assertEqual(kwargs["llama_host"], "http://cfg:8090")
        client = scan_mock.call_args.args[0]
        self.assertEqual(client.host, "http://cfg:1234")
        self.assertEqual(client.timeout, 5.0)

    def test_explicit_cli_values_override_config(self) -> None:
        config = {"host": "http://cfg:1234", "contexts": [1024], "tokens": 12}
        with mock.patch("gpu_doctor.cli.load_config", return_value=config), mock.patch(
            "gpu_doctor.cli.scan"
        ) as scan_mock:
            scan_mock.return_value = mock.Mock(to_dict=lambda redact=False: {})
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(
                    [
                        "scan",
                        "--host",
                        "http://cli:1",
                        "--contexts",
                        "4096",
                        "--tokens",
                        "8",
                        "--json",
                    ]
                )
        self.assertEqual(code, 0)
        kwargs = scan_mock.call_args.kwargs
        self.assertEqual(kwargs["contexts"], [4096])
        self.assertEqual(kwargs["benchmark_tokens"], 8)
        self.assertEqual(scan_mock.call_args.args[0].host, "http://cli:1")

    def test_tune_backend_and_host_from_config(self) -> None:
        config = {"backend": "llama-cpp", "llama_host": "http://cfg:8090"}
        result = mock.Mock()
        result.to_dict.return_value = {}
        result.model = "m"
        with mock.patch("gpu_doctor.cli.load_config", return_value=config), mock.patch(
            "gpu_doctor.cli.LlamaCppClient"
        ) as client_cls, mock.patch(
            "gpu_doctor.cli.tune_llama_cpp", return_value=result
        ):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["tune", "--json"])
        self.assertEqual(code, 0)
        client_cls.assert_called_once()
        self.assertEqual(client_cls.call_args.args[0], "http://cfg:8090")

    def test_invalid_config_timeout_returns_two(self) -> None:
        err = io.StringIO()
        with mock.patch("gpu_doctor.cli.load_config", return_value={"timeout": "nope"}):
            with contextlib.redirect_stderr(err):
                code = main(["scan"])
        self.assertEqual(code, 2)
        self.assertIn("Config 'timeout'", err.getvalue())

    def test_invalid_backend_returns_two(self) -> None:
        err = io.StringIO()
        with mock.patch("gpu_doctor.cli.load_config", return_value={"backend": "bogus"}):
            with contextlib.redirect_stderr(err):
                code = main(["benchmark"])
        self.assertEqual(code, 2)
        self.assertIn("Config 'backend'", err.getvalue())

    def test_config_error_returns_two(self) -> None:
        err = io.StringIO()
        with mock.patch(
            "gpu_doctor.cli.load_config", side_effect=ConfigError("broken config")
        ):
            with contextlib.redirect_stderr(err):
                code = main(["rules"])
        self.assertEqual(code, 2)
        self.assertIn("broken config", err.getvalue())

    def test_config_path_respects_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "my-config.json"
            path.write_text("{}", encoding="utf-8")
            env = dict(os.environ)
            env["GPU_DOCTOR_CONFIG"] = str(path)
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(config_path(), path)
                self.assertEqual(load_config(), {})


if __name__ == "__main__":
    unittest.main()
