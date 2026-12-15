from __future__ import annotations

import contextlib
import io
import unittest
from unittest import mock

from gpu_doctor.cli import main
from gpu_doctor.completion import SHELLS, build_completion, detect_shell


class CompletionScriptTests(unittest.TestCase):
    def test_all_shells_include_commands_and_flags(self) -> None:
        for shell in SHELLS:
            script = build_completion(shell)
            for command in ("scan", "benchmark", "tune", "fit", "rules", "completion"):
                self.assertIn(command, script, f"{shell}: missing {command}")
            self.assertIn("backend", script, f"{shell}: missing backend option")
            self.assertIn("json", script, f"{shell}: missing json option")

    def test_unsupported_shell_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_completion("tcsh")

    def test_detect_shell(self) -> None:
        self.assertEqual(detect_shell(env={}, platform="win32"), "powershell")
        self.assertEqual(detect_shell(env={"SHELL": "/bin/zsh"}, platform="linux"), "zsh")
        self.assertEqual(detect_shell(env={"SHELL": "/usr/bin/fish"}, platform="darwin"), "fish")
        self.assertEqual(detect_shell(env={"SHELL": "/bin/bash"}, platform="linux"), "bash")
        self.assertEqual(detect_shell(env={}, platform="linux"), "bash")


class CompletionCliTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch("gpu_doctor.cli.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_completion_explicit_shell(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["completion", "--shell", "bash"])
        self.assertEqual(code, 0)
        self.assertIn("complete -F _gpu_doctor_completion gpu-doctor", out.getvalue())

    def test_completion_autodetect(self) -> None:
        out = io.StringIO()
        with mock.patch("gpu_doctor.cli.detect_shell", return_value="fish"):
            with contextlib.redirect_stdout(out):
                code = main(["completion"])
        self.assertEqual(code, 0)
        self.assertIn("fish completion for gpu-doctor", out.getvalue())


if __name__ == "__main__":
    unittest.main()
