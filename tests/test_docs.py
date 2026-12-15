from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from gpu_doctor.rules import rule_codes

ROOT = Path(__file__).resolve().parents[1]


class DocsTests(unittest.TestCase):
    def test_rules_html_matches_catalog(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "build_docs", ROOT / "scripts" / "build_docs.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        generated = module.build_rules_html()
        on_disk = (ROOT / "docs" / "rules.html").read_text(encoding="utf-8")
        self.assertEqual(on_disk, generated)
        for code in rule_codes():
            self.assertIn(code, on_disk)

    def test_recipes_and_index_links(self) -> None:
        recipes = (ROOT / "docs" / "recipes.html").read_text(encoding="utf-8")
        index = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn("GPU Doctor Recipes", recipes)
        self.assertIn("llama.cpp", recipes)
        self.assertIn("rules.html", index)
        self.assertIn("recipes.html", index)
        self.assertIn("ruslanudintsev-ai/gpu-doctor@v1", index)
        self.assertTrue((ROOT / "docs" / "GOOD_FIRST_ISSUES.md").is_file())

    def test_github_action_files(self) -> None:
        action = (ROOT / "action.yml").read_text(encoding="utf-8")
        self.assertIn("using: composite", action)
        self.assertIn("args", action)
        self.assertIn("github.action_path", action)
        selftest = (
            ROOT / ".github" / "workflows" / "action-selftest.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("uses: ./", selftest)

    def test_roadmap_marks_v1(self) -> None:
        roadmap = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")
        self.assertIn("v1.0", roadmap)
        self.assertNotIn("- Additional runtimes: LM Studio", roadmap)


if __name__ == "__main__":
    unittest.main()
