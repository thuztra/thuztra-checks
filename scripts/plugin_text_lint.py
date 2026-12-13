#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lint a plugin folder's text for what the Claude plugin directory's
"Directory policy" check refuses: commands or web addresses in the plugin's
text.

The directory check matches words, so this lint matches words too, and it is
stricter than the check where the check's list is not public. Classes:
url, email, dotted-name (bare domains, file names, code such as window.top),
dotfile, install-word (download, install), package-tool (npm, pip, uv, ...),
shell-var ($TOKEN, ${...}, $(...)), env-var (MCP_TIMEOUT, PYTHONPATH),
agent-file (CLAUDE.md, .mcp.json, settings files), hook-name (SessionStart),
cli-flag (--allowedTools, -p), slash-command (/plugin), template
({{...}}, user_config), char-code (&#39;, &amp;), link (any link form other
than plain [text](target), and raw HTML), code-block (``` fences), skill-exec
(!`...`), agent-start (claude -p, subagents), exempt-file (naming the
README, LICENSE, CHANGELOG or a link field, which ends their exemption).

What it reads in a plugin folder: every text file, except the files the
directory treats as config or code: .mcp.json, LICENSE, lock files, and
source or project files (*.py, *.toml, *.js, *.ts, *.sh). In a JSON file it
reads only free-text values: link fields (homepage, repository, url,
*Url), icon, network and $schema are skipped, as the directory allows links
there.

Usage: plugin_text_lint.py PLUGIN_DIR [--marketplace FILE]
Exit 0 when clean, 1 with one line per hit.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HOOKS = ("SessionStart", "SessionEnd", "PreToolUse", "PostToolUse", "PostToolUseFailure",
         "UserPromptSubmit", "SubagentStart", "SubagentStop", "PreCompact", "PostCompact",
         "PermissionRequest", "PermissionDenied", "InstructionsLoaded", "ConfigChange",
         "WorktreeCreate", "WorktreeRemove", "TaskCompleted", "TeammateIdle")
TOOLS = ("npm", "npx", "pnpm", "yarn", "bun", "bunx", "pip", "pip3", "pipx", "uv", "uvx",
         "brew", "homebrew", "apt", "apt-get", "winget", "choco", "conda", "curl", "wget",
         "pypi", "deno")

RULES: list[tuple[str, re.Pattern[str]]] = [(name, re.compile(rx, flags)) for name, rx, flags in [
    ("url", r"\b(?:https?|ftp|wss?|file)://\S*|\bwww\.\S+", re.I),
    ("email", r"[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", 0),
    ("agent-file", r"\b(?:CLAUDE|AGENTS|GEMINI)\.md\b|\.mcp\.json|\bsettings(?:\.local)?\.json\b"
                   r"|(?<![\w.])\.env\b|\.npmrc\b|\buv\.toml\b|\bbunfig\.toml\b", 0),
    ("dotted-name", r"(?<![\w.@-])[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)+", 0),
    ("dotfile", r"(?<![\w.])\.[A-Za-z_][\w-]*(?:\.[\w-]+)*", 0),
    ("install-word", r"\b(?:un|re|pre)?(?:download|install)\w*", re.I),
    ("package-tool", r"(?<![\w-])(?:" + "|".join(re.escape(t) for t in TOOLS) + r")(?![\w-])", re.I),
    ("shell-var", r"\$\{[^}]*\}|\$\([^)]*\)|\$[A-Za-z_][A-Za-z0-9_]*", 0),
    ("env-var", r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]*[A-Z0-9]\b|\bPYTHONPATH\b", 0),
    ("hook-name", r"\b(?:" + "|".join(HOOKS) + r")\b", 0),
    ("cli-flag", r"(?<![\w-])--?[A-Za-z][\w-]*|\ballowed-?tools\b|\bdangerously\w*", re.I),
    ("slash-command", r"(?<![\w/.)\]>])/[a-z][\w:-]*", 0),
    ("template", r"\{\{.*?\}\}|\buser_config\b", 0),
    ("char-code", r"&#\d+;|&#x[0-9A-Fa-f]+;|&[A-Za-z]+;", 0),
    ("link", r"<(?:https?|mailto|ftp):[^>]*>|<[^>\s@]+@[^>\s]+>|</?[A-Za-z][\w-]*(?:\s[^>]*)?>"
             r"|\[[^\]\n]+\]\[[^\]\n]*\]|^\s{0,3}\[[^\]\n]+\]:\s|\]\(\s*<|\]\([^)\s]+\s+[\"'(]"
             r"|\bjavascript:", re.M | re.I),
    ("code-block", r"^\s*(?:```|~~~)", re.M),
    ("skill-exec", r"!`", 0),
    # The directory lets links stay in the README, changelog, license and
    # link fields "unless other text names one of those files or fields".
    ("exempt-file", r"\b(?:README|LICENSE|CHANGELOG|COPYING)\b|\b(?:homepage|privacyPolicyUrl|"
                    r"termsOfServiceUrl|supportUrl|documentationUrl)\b", 0),
    ("agent-start", r"\bclaude\s+(?:-p|--print|code\s+-p)\b|\b(?:codex|gemini)\s+(?:exec|run|-p)\b"
                    r"|\bsub-?agents?\b|\bTask tool\b", re.I),
]]

# cli-flag needs a letter right after the dash(es) and no word character
# before, so a list item ("- text"), "block-bootstrap" and "Apache-2.0" do not
# match, while "-p" and "--frozen" do.

SKIP_NAMES = {".mcp.json", "LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING", "NOTICE"}
SKIP_SUFFIXES = {".lock", ".py", ".toml", ".js", ".mjs", ".cjs", ".ts", ".sh", ".ps1",
                 ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2", ".ttf", ".otf"}
LINK_KEYS = {"homepage", "repository", "url", "icon", "network", "$schema", "source"}


def is_link_key(key: str) -> bool:
    return key in LINK_KEYS or key.endswith("Url") or key.endswith("URL")


def lint_text(text: str) -> list[tuple[int, str, str]]:
    """Every hit in ``text`` as (line number, class, matched text)."""
    hits = []
    for cls, rx in RULES:
        for m in rx.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            hits.append((line, cls, m.group(0).strip()))
    return sorted(set(hits))


def json_texts(node, path: str = "") -> list[tuple[str, str]]:
    """The free-text string values of a JSON document as (key path, text)."""
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            if not is_link_key(k):
                out += json_texts(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += json_texts(v, f"{path}[{i}]")
    elif isinstance(node, str):
        out.append((path, node))
    return out


def lint_json(text: str) -> list[tuple[str, str, str]]:
    hits = []
    for key, value in json_texts(json.loads(text)):
        hits += [(key, cls, s) for _line, cls, s in lint_text(value)]
    return hits


def plugin_files(folder: Path) -> list[Path]:
    files = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.name in SKIP_NAMES or p.suffix.lower() in SKIP_SUFFIXES:
            continue
        files.append(p)
    return files


def lint_folder(folder: Path, marketplace: Path | None = None) -> list[str]:
    problems = []
    for p in plugin_files(folder):
        rel = p.relative_to(folder.parent)
        text = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            problems += [f"{rel} [{key}]: {cls}: {s}" for key, cls, s in lint_json(text)]
        else:
            problems += [f"{rel}:{line}: {cls}: {s}" for line, cls, s in lint_text(text)]
    if marketplace is not None:
        # Only this plugin's entry: its text shows next to the listing.
        data = json.loads(marketplace.read_text(encoding="utf-8"))
        for entry in data.get("plugins", []):
            if entry.get("name") == folder.name:
                for key, value in json_texts(entry):
                    problems += [f"{marketplace.name} [{folder.name}.{key}]: {cls}: {s}"
                                 for _l, cls, s in lint_text(value)]
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plugin_dir", type=Path)
    ap.add_argument("--marketplace", type=Path)
    args = ap.parse_args(argv)
    problems = lint_folder(args.plugin_dir, args.marketplace)
    for p in problems:
        print(f"FAIL: {p}")
    print(f"plugin text lint: {len(problems)} hit(s) in {args.plugin_dir}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
