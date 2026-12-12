#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# One-time: claim the npm names thuztra, thuztra-checks and thuztra-mcp with a
# 0.0.1 that only prints the real install line. npm sets up trusted publishing
# from a package's own settings page, so each package must exist first. After
# this, every real version is published by .github/workflows/publish.yml.
#
#   npm login                                  # as team-thuztra (passkey)
#   bash scripts/npm-first-publish.sh --dry-run
#   bash scripts/npm-first-publish.sh
#
# Then, on npmjs.com for each package: Settings -> Trusted Publisher -> GitHub
# Actions (thuztra / thuztra-checks / publish.yml / environment npm), and
# Publishing access -> "Require two-factor authentication and disallow tokens".
set -euo pipefail

dry=()
case "${1:-}" in
  --dry-run) dry=(--dry-run) ;;
  "") ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

if [ "${#dry[@]}" -eq 0 ]; then
  who="$(npm whoami)"
  if [ "$who" != "team-thuztra" ]; then
    echo "signed in to npm as '$who', expected team-thuztra (run: npm login)" >&2
    exit 1
  fi
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

publish() { # name bin
  local name="$1" bin="$2" dir="$work/$1"
  mkdir -p "$dir"
  cat > "$dir/package.json" <<EOF
{
  "name": "$name",
  "version": "0.0.1",
  "description": "Name held by Thuztra for the open thuztra overfitting checks. Use a later version.",
  "license": "Apache-2.0",
  "author": "Thuztra <team@thuztra.com>",
  "homepage": "https://github.com/thuztra/thuztra-checks",
  "repository": { "type": "git", "url": "git+https://github.com/thuztra/thuztra-checks.git" },
  "files": ["index.js"],
  "bin": { "$bin": "index.js" }
}
EOF
  cat > "$dir/index.js" <<'EOF'
#!/usr/bin/env node
process.stderr.write(
  'This 0.0.1 only holds the name. Run instead:\n' +
  '  uvx --from thuztra thuztra-checks check returns.csv --tries 30\n' +
  '  uvx thuztra-mcp            (the MCP server)\n' +
  'https://github.com/thuztra/thuztra-checks\n');
process.exit(1);
EOF
  chmod 755 "$dir/index.js"
  cat > "$dir/README.md" <<EOF
# $name

This version only holds the name. The package runs the open
[thuztra](https://github.com/thuztra/thuztra-checks) overfitting checks for
trading-strategy backtests; use a later version, or:

\`\`\`bash
uvx --from thuztra thuztra-checks check returns.csv --tries 30
uvx thuztra-mcp
\`\`\`
EOF
  (cd "$dir" && npm publish --access public --ignore-scripts "${dry[@]}")
}

publish thuztra thuztra-checks
publish thuztra-checks thuztra-checks
publish thuztra-mcp thuztra-mcp
echo "done: thuztra, thuztra-checks, thuztra-mcp ${dry[*]:-published}"
