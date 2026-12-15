#!/usr/bin/env python3
"""Generate static documentation pages from the Python rule catalog.

Usage: python scripts/build_docs.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu_doctor.rules import all_rules  # noqa: E402

_CSS = """
body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; background:#0b1220; color:#e6eefc; line-height:1.55; }
main { max-width:1000px; margin:0 auto; padding:40px 24px; }
h1 { margin:0 0 6px; font-size:32px; }
p,td { color:#c6d3ec; }
table { width:100%; border-collapse:collapse; margin-top:20px; background:#111c31; border:1px solid #22314f; }
th,td { text-align:left; padding:8px 10px; border-bottom:1px solid #22314f; vertical-align:top; font-size:14px; }
th { color:#93a4c3; background:rgba(255,255,255,.03); }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color:#9ecbff; }
a { color:#7db4ff; }
"""


def build_rules_html() -> str:
    rows = []
    for rule in all_rules():
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(rule.code)}</code></td>"
            f"<td>{html.escape(rule.severity)}</td>"
            f"<td>{html.escape(rule.category)}</td>"
            f"<td>{html.escape(rule.summary)}</td>"
            "</tr>"
        )
    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            "<title>GPU Doctor — Diagnostic rules</title>",
            f"<style>{_CSS}</style>",
            "</head><body><main>",
            "<h1>Diagnostic rules</h1>",
            '<p>Every finding emitted by <code>gpu-doctor scan</code> has a stable code. '
            'Machine-readable catalog: <code>gpu-doctor rules --json</code>. '
            '<a href="https://github.com/ruslanudintsev-ai/gpu-doctor/blob/main/docs/RULES.md">'
            "Markdown version</a>.</p>",
            "<table><thead><tr><th>Code</th><th>Severity</th><th>Category</th><th>Meaning</th></tr></thead><tbody>",
            *rows,
            "</tbody></table>",
            '<p><a href="index.html">Back to GPU Doctor</a></p>',
            "</main></body></html>",
            "",
        ]
    )


def main() -> int:
    target = ROOT / "docs" / "rules.html"
    target.write_text(build_rules_html(), encoding="utf-8")
    print(f"Wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
