from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from gpu_doctor.benchmark import BenchmarkResult
from gpu_doctor.cli import main
from gpu_doctor.fit import FitCollection, FitResult
from gpu_doctor.schema_check import validate
from gpu_doctor.tune import LlamaCppTuneResult, TuneResult

ROOT = Path(__file__).resolve().parents[1]


def load_schema(name: str) -> dict:
    return json.loads((ROOT / "schema" / name).read_text(encoding="utf-8"))


class SchemaFileTests(unittest.TestCase):
    def test_all_schema_files_are_valid_json_objects(self) -> None:
        files = sorted((ROOT / "schema").glob("*.schema.json"))
        self.assertGreaterEqual(len(files), 5)
        for path in files:
            schema = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsInstance(schema, dict)
            self.assertIn("$schema", schema)

    def test_validator_reports_missing_and_wrong_types(self) -> None:
        schema = load_schema("rules-output.schema.json")
        errors = validate({"schema_version": 1, "rules": "nope"}, schema)
        self.assertTrue(errors)
        self.assertTrue(
            validate(
                {"schema_version": 1, "rules": [{"code": "x", "severity": "warn", "category": "c", "summary": "s"}]},
                schema,
            )
            == []
        )


class OutputSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch("gpu_doctor.cli.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_rules_json_matches_schema(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["rules", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(validate(payload, load_schema("rules-output.schema.json")), [])

    def test_benchmark_output_matches_schema(self) -> None:
        result = BenchmarkResult(
            model="llama3.2:3b",
            num_ctx=4096,
            generated_tokens=16,
            eval_duration_s=1.0,
            wall_time_s=1.2,
            tokens_per_second=16.0,
            runs=1,
            median_tokens_per_second=16.0,
            min_tokens_per_second=16.0,
            max_tokens_per_second=16.0,
            samples_tok_s=[16.0],
        )
        payload = {"schema_version": 1, "results": [result.to_dict()]}
        self.assertEqual(
            validate(payload, load_schema("benchmark-output.schema.json")), []
        )

    def test_fit_output_matches_schema(self) -> None:
        collection = FitCollection(
            free_vram_gib=5.0,
            results=[
                FitResult(
                    model_path="m.gguf",
                    model_name="m.gguf",
                    weights_gib=2.0,
                    free_vram_gib=5.0,
                )
            ],
        )
        self.assertEqual(
            validate(collection.to_dict(), load_schema("fit-output.schema.json")), []
        )

    def test_tune_outputs_match_schema(self) -> None:
        schema = load_schema("tune-output.schema.json")
        ollama_tune = TuneResult(model="m", free_vram_gib=5.0, weights_gib=2.0, recommended=4096)
        llama_tune = LlamaCppTuneResult(
            host="http://127.0.0.1:8080",
            model="qwen",
            n_ctx_current=8192,
            total_slots=1,
            free_vram_gib=5.0,
            weights_gib=2.0,
        )
        self.assertEqual(validate(ollama_tune.to_dict(), schema), [])
        self.assertEqual(validate(llama_tune.to_dict(), schema), [])


if __name__ == "__main__":
    unittest.main()
