#!/bin/bash

# Resolve sibling scripts and config regardless of where this is invoked from.
cd "$(dirname "$0")"

# Configuration
# Default to localhost if not set
export GRAFANA_URL="${GRAFANA_URL:-http://localhost:3000}"

# You MUST set this token.
# Create a Service Account in Grafana -> Administration -> Service Accounts,
# give it 'Editor' role, add a token, and paste it here.
if [ -z "$GRAFANA_SERVICE_ACCOUNT_TOKEN" ]; then
    echo "Please set GRAFANA_SERVICE_ACCOUNT_TOKEN in this script or environment."
    echo "export GRAFANA_SERVICE_ACCOUNT_TOKEN='your_token_here'"
    exit 1
fi

# mcp-grafana is a third-party Grafana project. Upstream PR #452 vendored its
# whole source tree here; it is now taken from conda-forge instead:
#
#     pixi add mcp-grafana        # or: conda install -c conda-forge mcp-grafana
#
# Set MCP_GRAFANA_BIN to override the location.
MCP_GRAFANA_BIN="${MCP_GRAFANA_BIN:-$(command -v mcp-grafana)}"

if [ -z "$MCP_GRAFANA_BIN" ] || [ ! -x "$MCP_GRAFANA_BIN" ]; then
    echo "mcp-grafana not found on PATH."
    echo "Install it with:  pixi add mcp-grafana"
    echo "             or:  conda install -c conda-forge mcp-grafana"
    echo "Or point MCP_GRAFANA_BIN at an existing binary."
    exit 1
fi

# Run the server
# Use -t stdio for MCP clients
"$MCP_GRAFANA_BIN" -t stdio "$@"
