# SPDX-License-Identifier: Apache-2.0
"""The ``thuztra-mcp`` command: runs ``thuztra.mcp_server`` on stdio."""


def main() -> int:
    from thuztra.mcp_server import main as run
    return run()
