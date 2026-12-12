# SPDX-License-Identifier: Apache-2.0
# Runs the MCP server over stdio from this commit's source. Glama builds this
# file to list the server's tools and score them; anyone else can use it too:
#   docker build -t thuztra-mcp . && docker run -i --rm thuztra-mcp
FROM python:3.13-slim

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[mcp]"

# Non-root user. The server refuses /, the home folder and folders above it as
# the project folder, so it starts in its own empty folder.
RUN useradd --create-home app && mkdir /work && chown app /work
USER app
WORKDIR /work

ENTRYPOINT ["python", "-m", "thuztra", "mcp"]
