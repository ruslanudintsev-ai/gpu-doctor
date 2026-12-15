"""Self-contained HTML report renderer for GPU Doctor scans."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any, Dict, List

from .diagnose import ScanReport

_CSS = """
:root { color-scheme: light dark; --bg:#0b1220; --panel:#111c31; --text:#e6eefc; --muted:#93a4c3; --border:#22314f; --ok:#34d399; --info:#60a5fa; --warn:#fbbf24; --error:#f87171; }
* { box-sizing: border-box; }
body { margin:0; padding:24px; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }
main { max-width: 1100px; margin: 0 auto; }
h1 { margin: 0 0 4px; font-size: 28px; }
h2 { margin: 28px 0 10px; font-size: 19px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }
.muted { color: var(--muted); }
.cards { display:flex; flex-wrap:wrap; gap:12px; margin:18px 0; }
.card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; min-width:170px; flex:1 1 170px; }
.card .label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
.card .value { font-size:18px; font-weight:600; margin-top:4px; word-break:break-word; }
table { width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); border-radius:8px; overflow:hidden; }
th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); font-size:14px; vertical-align:top; }
th { color:var(--muted); font-weight:600; background:rgba(255,255,255,.03); }
tr:last-child td { border-bottom:0; }
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.findings { display:flex; flex-direction:column; gap:10px; }
.finding { background:var(--panel); border:1px solid var(--border); border-left:5px solid var(--info); border-radius:8px; padding:10px 14px; }
.finding.sev-ok { border-left-color:var(--ok); }
.finding.sev-info { border-left-color:var(--info); }
.finding.sev-warn { border-left-color:var(--warn); }
.finding.sev-error { border-left-color:var(--error); }
.finding .head { display:flex; flex-wrap:wrap; gap:8px; align-items:baseline; }
.badge { font-size:11px; font-weight:700; padding:2px 7px; border-radius:999px; border:1px solid currentColor; }
.sev-ok .badge { color:var(--ok); }
.sev-info .badge { color:var(--info); }
.sev-warn .badge { color:var(--warn); }
.sev-error .badge { color:var(--error); }
.finding .code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight:600; }
.finding ul { margin:6px 0 0; padding-left:20px; color:var(--muted); }
footer { margin-top:32px; color:var(--muted); font-size:12px; }
"""


def _esc(value: Any) -> str:
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _table(headers: List[str], rows: List[List[Any]]) -> str:
    if not rows:
        return '<p class="muted">None.</p>'
    head = "".join(f"<th>{_esc(item)}</th>" for item in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _gib_from_mib(value: Any) -> str:
    try:
        return f"{float(value) / 1024.0:.2f} GiB"
    except (TypeError, ValueError):
        return "-"


def _gib_from_bytes(value: Any) -> str:
    try:
        return f"{float(value) / (1024.0 ** 3):.2f} GiB"
    except (TypeError, ValueError):
        return "-"


def render_html_report(report: ScanReport, redact: bool = False) -> str:
    """Render a self-contained HTML diagnostic report."""
    data: Dict[str, Any] = report.to_dict(redact=redact)
    findings = data.get("findings", [])
    severity_counts: Dict[str, int] = {}
    for finding in findings:
        severity = str(finding.get("severity", "info"))
        severity_counts[severity] = severity_counts.get(severity, 0) + 1

    gpu = data.get("gpu", {})
    devices = gpu.get("devices") or []
    gpu_processes = gpu.get("processes") or []
    ollama = data.get("ollama", {})
    models = data.get("models", {})
    wddm = data.get("wddm")
    llama_cpp = data.get("llama_cpp")
    benchmark = data.get("benchmark")
    environment = data.get("environment", {})

    parts: List[str] = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>GPU Doctor Report</title>",
        f"<style>{_CSS}</style>",
        "</head><body><main>",
        "<h1>GPU Doctor Report</h1>",
        f'<div class="muted">Generated {_esc(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))}'
        + (" · redacted" if redact else "")
        + "</div>",
        '<div class="cards">',
        '<div class="card"><div class="label">GPU</div><div class="value">'
        + _esc(devices[0].get("name") if devices else "not detected")
        + "</div></div>",
        '<div class="card"><div class="label">CUDA</div><div class="value">'
        + _esc(data.get("cuda_version") or "unknown")
        + "</div></div>",
        '<div class="card"><div class="label">Effective free VRAM</div><div class="value">'
        + (
            f"{data.get('effective_free_vram_gib'):.2f} GiB"
            if isinstance(data.get("effective_free_vram_gib"), (int, float))
            else "unknown"
        )
        + "</div></div>",
        '<div class="card"><div class="label">Ollama</div><div class="value">'
        + _esc(ollama.get("version") or "unreachable")
        + "</div></div>",
        '<div class="card"><div class="label">Findings</div><div class="value">'
        + _esc(
            f"{severity_counts.get('warn', 0)} warn · {severity_counts.get('info', 0)} info"
        )
        + "</div></div>",
        "</div>",
    ]

    parts.append("<h2>Findings</h2>")
    if findings:
        parts.append('<div class="findings">')
        for finding in findings:
            severity = str(finding.get("severity", "info"))
            advice_items = "".join(
                f"<li>{_esc(item)}</li>" for item in finding.get("advice") or []
            )
            advice_html = f"<ul>{advice_items}</ul>" if advice_items else ""
            parts.append(
                f'<div class="finding sev-{_esc(severity)}">'
                f'<div class="head"><span class="badge">{_esc(severity.upper())}</span>'
                f'<span class="code">{_esc(finding.get("code"))}</span></div>'
                f'<div>{_esc(finding.get("message"))}</div>'
                f"{advice_html}</div>"
            )
        parts.append("</div>")
    else:
        parts.append('<p class="muted">No findings recorded.</p>')

    parts.append("<h2>GPU</h2>")
    if gpu.get("error"):
        parts.append(f'<p class="muted">{_esc(gpu.get("error"))}</p>')
    parts.append(
        _table(
            ["Device", "Total", "Used", "Free", "Driver"],
            [
                [
                    device.get("name"),
                    _gib_from_mib(device.get("memory_total_mib")),
                    _gib_from_mib(device.get("memory_used_mib")),
                    _gib_from_mib(device.get("memory_free_mib")),
                    device.get("driver_version") or "-",
                ]
                for device in devices
            ],
        )
    )
    if gpu_processes:
        parts.append("<h2>GPU compute processes</h2>")
        parts.append(
            _table(
                ["PID", "Process", "Memory"],
                [
                    [
                        process.get("pid"),
                        process.get("process_name"),
                        _gib_from_mib(process.get("used_memory_mib")),
                    ]
                    for process in gpu_processes
                ],
            )
        )

    if wddm:
        adapter = wddm.get("primary_adapter") or {}
        parts.append("<h2>Windows GPU memory (WDDM)</h2>")
        parts.append(
            _table(
                ["Adapter", "Dedicated", "Shared", "Committed"],
                [
                    [
                        adapter.get("name"),
                        f"{adapter.get('dedicated_usage_gib', 0):.2f} GiB",
                        f"{adapter.get('shared_usage_gib', 0):.2f} GiB",
                        f"{adapter.get('total_committed_gib', 0):.2f} GiB",
                    ]
                ],
            )
        )
        wddm_processes = wddm.get("processes") or []
        if wddm_processes:
            if all(process.get("process_name") == "<redacted>" for process in wddm_processes):
                total_dedicated = sum(
                    float(process.get("dedicated_usage_gib") or 0)
                    for process in wddm_processes
                )
                total_shared = sum(
                    float(process.get("shared_usage_gib") or 0)
                    for process in wddm_processes
                )
                process_rows = [
                    [
                        "-",
                        f"{len(wddm_processes)} process(es)",
                        "<redacted>",
                        f"{total_dedicated:.2f} GiB",
                        f"{total_shared:.2f} GiB",
                    ]
                ]
            else:
                process_rows = [
                    [
                        process.get("pid"),
                        process.get("process_name"),
                        (process.get("command_line") or "")[:120],
                        f"{process.get('dedicated_usage_gib', 0):.2f} GiB",
                        f"{process.get('shared_usage_gib', 0):.2f} GiB",
                    ]
                    for process in wddm_processes
                ]
            parts.append(
                _table(
                    ["PID", "Process", "Command", "Dedicated", "Shared"],
                    process_rows,
                )
            )

    gpu_events = data.get("gpu_events")
    if gpu_events and gpu_events.get("events"):
        parts.append(
            f"<h2>GPU driver events (last {_esc(gpu_events.get('days'))} days)</h2>"
        )
        parts.append(
            _table(
                ["Time", "Event", "Provider", "Level"],
                [
                    [
                        event.get("timestamp"),
                        event.get("event_id"),
                        event.get("provider"),
                        event.get("level"),
                    ]
                    for event in gpu_events.get("events", [])
                ],
            )
        )

    parts.append("<h2>Ollama</h2>")
    parts.append(
        _table(
            ["Field", "Value"],
            [
                ["Host", ollama.get("host")],
                ["Version", ollama.get("version") or "-"],
                ["Error", ollama.get("error") or "-"],
                ["Selected model", models.get("selected") or "-"],
            ],
        )
    )
    running = models.get("running") or []
    if running:
        parts.append("<h2>Running models</h2>")
        parts.append(
            _table(
                ["Model", "Size", "VRAM", "Offload", "Context"],
                [
                    [
                        model.get("name"),
                        _gib_from_bytes(model.get("size_bytes")),
                        _gib_from_bytes(model.get("size_vram_bytes")),
                        (
                            f"{model.get('offload_ratio') * 100:.0f}%"
                            if isinstance(model.get("offload_ratio"), (int, float))
                            else "-"
                        ),
                        model.get("context_length") or "-",
                    ]
                    for model in running
                ],
            )
        )
    installed = models.get("installed") or []
    if installed:
        parts.append("<h2>Installed models</h2>")
        parts.append(
            _table(
                ["Model", "Size"],
                [
                    [model.get("name"), _gib_from_bytes(model.get("size_bytes"))]
                    for model in installed
                ],
            )
        )

    if llama_cpp:
        parts.append("<h2>llama.cpp</h2>")
        parts.append(
            _table(
                ["Field", "Value"],
                [
                    ["Host", llama_cpp.get("host")],
                    ["Model", llama_cpp.get("model")],
                    ["Model path", llama_cpp.get("model_path") or "-"],
                    ["n_ctx", llama_cpp.get("n_ctx")],
                    ["Slots", llama_cpp.get("total_slots")],
                    ["Build", llama_cpp.get("build_info") or "-"],
                    ["Model size", _gib_from_bytes(llama_cpp.get("model_size_bytes"))],
                ],
            )
        )

    for key, label in (("lmstudio", "LM Studio"), ("vllm", "vLLM")):
        runtime = data.get(key)
        if not runtime:
            continue
        parts.append(f"<h2>{_esc(label)}</h2>")
        rows = [
            ["Host", runtime.get("host")],
            ["Loaded model", runtime.get("loaded_model") or "-"],
        ]
        for model in runtime.get("models") or []:
            rows.append(
                [
                    f"Model {model.get('id')}",
                    f"state={model.get('state') or '-'}, "
                    f"loaded_ctx={model.get('loaded_context_length') or '-'}, "
                    f"max_ctx={model.get('max_context_length') or '-'}",
                ]
            )
        parts.append(_table(["Field", "Value"], rows))

    kv = data.get("kv_cache_gib_f16") or {}
    if kv:
        parts.append("<h2>KV cache estimates (f16)</h2>")
        parts.append(
            _table(
                ["Context", "KV cache"],
                [
                    [context, f"{value:.2f} GiB" if isinstance(value, (int, float)) else "unknown"]
                    for context, value in sorted(kv.items(), key=lambda item: int(item[0]))
                ],
            )
        )

    if benchmark:
        parts.append("<h2>Benchmark</h2>")
        parts.append(
            _table(
                ["Field", "Value"],
                [
                    ["Model", benchmark.get("model")],
                    ["Context", benchmark.get("num_ctx") or "default"],
                    ["Generated tokens", benchmark.get("generated_tokens")],
                    ["Speed", f"{benchmark.get('tokens_per_second')} tok/s"],
                    ["Eval time", f"{benchmark.get('eval_duration_s')} s"],
                    ["Wall time", f"{benchmark.get('wall_time_s')} s"],
                ],
            )
        )

    if environment:
        parts.append("<h2>Environment overrides</h2>")
        parts.append(
            _table(
                ["Variable", "Value"],
                [[key, environment[key]] for key in sorted(environment)],
            )
        )

    parts.append(
        '<footer>Generated by <code>gpu-doctor</code>. '
        "Attach this report to an issue to get help diagnosing local LLM performance.</footer>"
    )
    parts.append("</main></body></html>")
    return "\n".join(parts)
