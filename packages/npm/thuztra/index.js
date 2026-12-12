#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
//
// npm launcher for the open thuztra checks (Python, on PyPI). It runs one
// exact PyPI version through uv:
//
//   uvx --no-config --default-index https://pypi.org/simple
//       --exclude-newer <release date> --exclude-newer-package <pinned>=2099
//       --from <pypi package>==<this package's version> -- <command> <args>
//
// The same file is index.js in all three npm packages (thuztra, thuztra-mcp,
// thuztra-checks); a test checks that they are byte-identical. Which PyPI
// package and command to run come from this package's package.json.
//
// Rules (install-routes DESIGN-ATTACK.md):
// - No shell: the child gets an argv array, so user args are never parsed by
//   a shell (A13).
// - `--` before the command name: uv stops reading its own options there, so
//   no user arg can become a uv option (A13).
// - --no-config + a fixed PyPI index, and every UV_* variable outside a short
//   allowlist is dropped: a uv.toml or UV_INDEX_URL in the user's folder or
//   shell cannot swap the index (A15).
// - Exact `==` pin and a dependency cutoff date: the dependency tree is the one
//   that existed at release time (A7).
// - Output goes straight through (stdio inherit): the MCP server speaks over
//   stdout, and the launcher itself writes only to stderr.

'use strict';

const { spawn, spawnSync } = require('child_process');
const path = require('path');

const pkg = require(path.join(__dirname, 'package.json'));
const cfg = pkg.thuztra;

const PYPI_INDEX = 'https://pypi.org/simple';
const MIN_UV = [0, 8, 4]; // --exclude-newer-package first shipped in uv 0.8.4
const NO_CUTOFF = '2099-12-31T00:00:00Z';

// UV_* variables that only move caches or change output, never what gets
// installed or from where. Every other UV_* variable is dropped.
const UV_ENV_ALLOW = new Set([
  'UV_CACHE_DIR',
  'UV_TOOL_DIR',
  'UV_TOOL_BIN_DIR',
  'UV_PYTHON_INSTALL_DIR',
  'UV_PYTHON_CACHE_DIR',
  'UV_NO_PROGRESS',
  'UV_NO_COLOR',
  'UV_NATIVE_TLS',
  'UV_HTTP_TIMEOUT',
  'UV_CONCURRENT_DOWNLOADS',
]);

function childEnv(env) {
  const out = {};
  for (const [k, v] of Object.entries(env)) {
    if (k.toUpperCase().startsWith('UV_') && !UV_ENV_ALLOW.has(k.toUpperCase())) continue;
    out[k] = v;
  }
  return out;
}

function uvArgs(userArgs) {
  const args = [
    '--no-config',
    '--default-index', PYPI_INDEX,
    '--exclude-newer', cfg.excludeNewer,
  ];
  for (const name of cfg.exempt) {
    args.push('--exclude-newer-package', `${name}=${NO_CUTOFF}`);
  }
  args.push('--from', `${cfg.pypi}==${pkg.version}`, '--', cfg.command, ...userArgs);
  return args;
}

function say(line) {
  process.stderr.write(`${cfg.command}: ${line}\n`);
}

const UV_HELP =
  'it needs uv (https://docs.astral.sh/uv/). Install it, then run this again:\n' +
  '  Mac and Linux:  curl -LsSf https://astral.sh/uv/install.sh | sh\n' +
  '  Windows:        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"';

// Returns true when uv is new enough, false when it is older than MIN_UV, and
// null when uvx is missing. An unreadable version string is let through: uv
// then reports any problem itself.
function uvIsNewEnough(env) {
  const r = spawnSync('uvx', ['--version'], { env, encoding: 'utf8', shell: false });
  if (r.error && r.error.code === 'ENOENT') return null;
  const m = /(\d+)\.(\d+)\.(\d+)/.exec(String(r.stdout || ''));
  if (!m) return true;
  const have = m.slice(1, 4).map(Number);
  for (let i = 0; i < 3; i++) {
    if (have[i] !== MIN_UV[i]) return have[i] > MIN_UV[i];
  }
  return true;
}

function main() {
  const env = childEnv(process.env);
  const ok = uvIsNewEnough(env);
  if (ok === null) {
    say(UV_HELP);
    process.exit(127);
  }
  if (ok === false) {
    say(`it needs uv ${MIN_UV.join('.')} or newer. Update it with: uv self update`);
    process.exit(1);
  }

  const child = spawn('uvx', uvArgs(process.argv.slice(2)), {
    env,
    stdio: 'inherit',
    shell: false,
  });

  const forward = (sig) => {
    if (!child.killed) child.kill(sig);
  };
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(sig, () => forward(sig));

  child.on('error', (err) => {
    if (err.code === 'ENOENT') say(UV_HELP);
    else say(`could not start uvx: ${err.message}`);
    process.exit(127);
  });
  child.on('exit', (code, signal) => {
    if (signal) {
      process.removeAllListeners(signal);
      process.kill(process.pid, signal);
      return;
    }
    process.exit(code === null ? 1 : code);
  });
}

if (require.main === module) main();

module.exports = { childEnv, uvArgs, UV_ENV_ALLOW };
