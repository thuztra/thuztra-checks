# SPDX-License-Identifier: Apache-2.0
"""The Claude Code plugin's text passes the directory's "Directory policy"
word check: no commands or web addresses in plugin text (README, plugin.json
text fields, the skill). .mcp.json holds the server command: it is config,
not text, and the lint skips it."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import plugin_text_lint as lint  # noqa: E402

PLUGIN = ROOT / "plugins" / "thuztra-checks"
MARKET = ROOT / ".claude-plugin" / "marketplace.json"
# The plugin's SKILL.md at 0.4.0, before this lint.
OLD_SKILL = ROOT / "tests" / "fixtures" / "plugin-SKILL-0.4.0.md"

FLAGGED = [
    ("see https://thuztra.com/privacy", "url"),
    ("go to www.example.org", "url"),
    ("mail team@thuztra.com", "email"),
    ("open thuztra.com", "dotted-name"),
    ("read server.py and uv.lock", "dotted-name"),
    ("code like window.top", "dotted-name"),
    ("a .csv file", "dotfile"),
    ("edit .mcp.json", "agent-file"),
    ("add it to CLAUDE.md", "agent-file"),
    ("the first start downloads 60 MB", "install-word"),
    ("Install it", "install-word"),
    ("run npm or npx", "package-tool"),
    ("pip or uv or uvx or brew", "package-tool"),
    ("from PyPI", "package-tool"),
    ("curl it, or wget it", "package-tool"),
    ("set $TOKEN", "shell-var"),
    ("use ${CLAUDE_PLUGIN_ROOT}", "shell-var"),
    ("set MCP_TIMEOUT", "env-var"),
    ("no PYTHONPATH shadow", "env-var"),
    ("a SessionStart hook", "hook-name"),
    ("pass --frozen", "cli-flag"),
    ("pass --allowedTools", "cli-flag"),
    ("type /mcp", "slash-command"),
    ("it&#39;s", "char-code"),
    ("[docs][1]", "link"),
    ("<https://thuztra.com>", "link"),
    ('<a href="x">x</a>', "link"),
    ("```\nuv run server.py\n```", "code-block"),
    ("!`date`", "skill-exec"),
    ("start a subagent", "agent-start"),
    ("See `LICENSE`", "exempt-file"),
    ("the README has the steps", "exempt-file"),
    ("the homepage field", "exempt-file"),
]

CLEAN = [
    "- A list item, block-bootstrap, Apache-2.0, version 0.4.1 and 60 MB.",
    "Pass / fail / not run, train/test ranges, r = price / previous price - 1.",
    "`check_returns` and `returns_csv_path`, time x trials. <!-- SPDX-License-Identifier: Apache-2.0 -->",
]


@pytest.mark.parametrize("text,cls", FLAGGED)
def test_each_class_is_flagged(text, cls):
    assert cls in {c for _l, c, _s in lint.lint_text(text)}


@pytest.mark.parametrize("text", CLEAN)
def test_plain_text_passes(text):
    assert lint.lint_text(text) == []


def test_link_fields_are_skipped_and_text_fields_read():
    doc = ('{"homepage": "https://x.com", "privacyPolicyUrl": "https://x.com/p",'
           ' "network": {"hosts": ["files.pythonhosted.org"]},'
           ' "author": {"url": "https://x.com"}, "description": "run by uv"}')
    assert lint.lint_json(doc) == [("description", "package-tool", "uv")]


def test_old_plugin_skill_fails():
    found = {(line, cls) for line, cls, _s in lint.lint_text(OLD_SKILL.read_text(encoding="utf-8"))}
    for expected in [(19, "package-tool"), (22, "install-word"), (24, "url"),
                     (26, "install-word"), (50, "url")]:
        assert expected in found


def test_plugin_text_is_clean():
    problems = lint.lint_folder(PLUGIN, MARKET)
    assert problems == [], "\n".join(problems)


def test_lint_reads_the_plugin_text_and_skips_config_and_code():
    names = {p.relative_to(PLUGIN).as_posix() for p in lint.plugin_files(PLUGIN)}
    assert names == {".claude-plugin/plugin.json", "README.md", "skills/thuztra-checks/SKILL.md"}
