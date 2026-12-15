"""Shell completion script generation for gpu-doctor."""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Mapping, Optional

SHELLS = ("bash", "fish", "zsh", "powershell")

COMMANDS = {
    "scan": "Inspect GPU, Ollama and model placement and suggest fixes",
    "benchmark": "Measure generation speed with Ollama or llama.cpp",
    "tune": "Benchmark candidate context sizes and recommend settings",
    "fit": "Estimate context sizes and VRAM fit for GGUF models",
    "rules": "List diagnostic finding codes and meanings",
    "completion": "Print a shell completion script",
}

COMMAND_OPTIONS: Dict[str, List[str]] = {
    "scan": [
        "--host",
        "--model",
        "--nvidia-smi",
        "--contexts",
        "--timeout",
        "--llama-host",
        "--lmstudio-host",
        "--vllm-host",
        "--benchmark",
        "--tokens",
        "--json",
    ],
    "benchmark": [
        "--backend",
        "--host",
        "--model",
        "--tokens",
        "--num-ctx",
        "--contexts",
        "--timeout",
        "--json",
    ],
    "tune": [
        "--backend",
        "--host",
        "--model",
        "--nvidia-smi",
        "--contexts",
        "--tokens",
        "--timeout",
        "--apply",
        "--name",
        "--json",
    ],
    "rules": ["--json"],
    "completion": ["--shell"],
    "fit": ["--size", "--contexts", "--nvidia-smi", "--json"],
}


def detect_shell(
    env: Optional[Mapping[str, str]] = None,
    platform: Optional[str] = None,
) -> str:
    """Best-effort detection of the user's shell."""
    source = os.environ if env is None else env
    plat = sys.platform if platform is None else platform
    if plat == "win32":
        return "powershell"
    shell_path = source.get("SHELL", "")
    name = os.path.basename(shell_path).lower()
    if name in SHELLS:
        return name
    return "bash"


def _bash_script() -> str:
    cases = []
    for command, options in COMMAND_OPTIONS.items():
        opts = " ".join(options)
        cases.append(f'        {command}) COMPREPLY=( $(compgen -W "{opts}" -- "$cur") ) ;;')
    command_list = " ".join(COMMANDS.keys())
    return "\n".join(
        [
            "# bash completion for gpu-doctor",
            "_gpu_doctor_completion() {",
            '    local cur="${COMP_WORDS[COMP_CWORD]}"',
            f'    local commands="{command_list}"',
            '    if [ "$COMP_CWORD" -eq 1 ]; then',
            '        COMPREPLY=( $(compgen -W "$commands" -- "$cur") )',
            "        return 0",
            "    fi",
            '    case "${COMP_WORDS[1]}" in',
            *cases,
            "    esac",
            "    return 0",
            "}",
            "complete -F _gpu_doctor_completion gpu-doctor",
            "",
        ]
    )


def _zsh_script() -> str:
    command_lines = "\n".join(
        f"    '{name}:{description}'" for name, description in COMMANDS.items()
    )
    cases = []
    for command, options in COMMAND_OPTIONS.items():
        opts = " ".join(options)
        cases.append(f"        {command}) options=({opts}) ;;")
    return "\n".join(
        [
            "#compdef gpu-doctor",
            "",
            "_gpu_doctor() {",
            "  local -a commands options",
            "  commands=(",
            command_lines,
            "  )",
            "  if (( CURRENT == 2 )); then",
            "    _describe 'command' commands",
            "    return",
            "  fi",
            "  case \"${words[2]}\" in",
            *cases,
            "  esac",
            '  compadd -- "${options[@]}"',
            "}",
            '_gpu_doctor "$@"',
            "",
        ]
    )


def _fish_script() -> str:
    lines = ["# fish completion for gpu-doctor"]
    for name, description in COMMANDS.items():
        lines.append(
            f'complete -c gpu-doctor -f -n "__fish_use_subcommand" '
            f'-a "{name}" -d "{description}"'
        )
    for command, options in COMMAND_OPTIONS.items():
        for option in options:
            long_name = option.lstrip("-")
            if command == "benchmark" and long_name == "backend":
                lines.append(
                    "complete -c gpu-doctor -f "
                    '-n "__fish_seen_subcommand_from benchmark" '
                    '-l backend -a "ollama llama-cpp" -d "Runtime"'
                )
            elif command == "tune" and long_name == "backend":
                lines.append(
                    "complete -c gpu-doctor -f "
                    '-n "__fish_seen_subcommand_from tune" '
                    '-l backend -a "ollama llama-cpp" -d "Runtime"'
                )
            elif command == "completion" and long_name == "shell":
                lines.append(
                    "complete -c gpu-doctor -f "
                    '-n "__fish_seen_subcommand_from completion" '
                    '-l shell -a "bash fish zsh powershell" -d "Shell"'
                )
            else:
                lines.append(
                    "complete -c gpu-doctor -f "
                    f'-n "__fish_seen_subcommand_from {command}" -l {long_name}'
                )
    return "\n".join(lines) + "\n"


def _powershell_script() -> str:
    command_array = ", ".join(f"'{name}'" for name in COMMANDS)
    option_entries = []
    for command, options in COMMAND_OPTIONS.items():
        joined = ", ".join(f"'{option}'" for option in options)
        option_entries.append(f"    '{command}' = @({joined})")
    lines = [
        "# PowerShell completion for gpu-doctor",
        "Register-ArgumentCompleter -Native -CommandName 'gpu-doctor' -ScriptBlock {",
        "    param($wordToComplete, $commandAst, $cursorPosition)",
        "    $words = $commandAst.ToString().Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)",
        f"    $commands = @({command_array})",
        "    $options = @{",
        *option_entries,
        "    }",
        "    $candidates = if ($words.Count -le 1) { $commands } else { $options[$words[1]] }",
        "    $candidates | Where-Object { $_ -like \"$wordToComplete*\" } | ForEach-Object {",
        "        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)",
        "    }",
        "}",
        "",
    ]
    return "\n".join(lines)


def build_completion(shell: str) -> str:
    """Return a completion script for the given shell."""
    normalised = shell.lower()
    if normalised == "bash":
        return _bash_script()
    if normalised == "zsh":
        return _zsh_script()
    if normalised == "fish":
        return _fish_script()
    if normalised in ("powershell", "pwsh"):
        return _powershell_script()
    raise ValueError(f"Unsupported shell: {shell}. Supported shells: {', '.join(SHELLS)}")
