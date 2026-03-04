#!/bin/bash
# Compatibility wrapper. Use teacher.sh directly for all commands.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/teacher.sh" start-bg "$@"
