from __future__ import annotations

import ast
import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from gpu_doctor.cli import main
from gpu_doctor.logs import FINDING_CODES
from gpu_doctor.openai_compat import RUNTIME_FINDING_CODES
from gpu_doctor.rules import RULES, RULES_BY_CODE, all_rules, rule_codes

ROOT = Path(__file__).resolve().parents[1]


def finding_codes_from_source() -> set:
    tree = ast.parse((ROOT / "gpu_doctor" / "diagnose.py").read_text(encoding="utf-8"))
    codes = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "Finding"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            codes.add(node.args[1].value)
    return codes


class RulesCatalogTests(unittest.TestCase):
    def test_codes_are_unique(self) -> None:
        codes = rule_codes()
        self.assertEqual(len(codes), len(set(codes)))
        self.assertEqual(len(RULES), len(RULES_BY_CODE))

    def test_catalog_matches_emitted_finding_codes(self) -> None:
        emitted = finding_codes_from_source() | set(FINDING_CODES) | set(RUNTIME_FINDING_CODES)
        self.assertEqual(emitted, set(rule_codes()))

    def test_docs_mention_every_rule(self) -> None:
        docs = (ROOT / "docs" / "RULES.md").read_text(encoding="utf-8")
        for code in rule_codes():
            self.assertIn(f"`{code}`", docs)

    def test_every_rule_has_required_fields(self) -> None:
        for rule in all_rules():
            self.assertTrue(rule.code)
            self.assertIn(rule.severity, {"ok", "info", "warn", "error", "info|warn"})
            self.assertTrue(rule.category)
            self.assertTrue(rule.summary)


class RulesCliTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch("gpu_doctor.cli.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_rules_text(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["rules"])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("GPU Doctor Rules", text)
        self.assertIn("partial_cpu_offload", text)
        self.assertIn("llama_cpp_model_larger_than_vram", text)

    def test_rules_json(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["rules", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["schema_version"], 1)
        codes = [rule["code"] for rule in payload["rules"]]
        self.assertEqual(set(codes), set(rule_codes()))
        self.assertIn("severity", payload["rules"][0])
        self.assertIn("summary", payload["rules"][0])


if __name__ == "__main__":
    unittest.main()
