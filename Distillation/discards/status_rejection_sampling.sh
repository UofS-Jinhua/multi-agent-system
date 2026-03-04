#!/bin/bash
# Compatibility wrapper. Use rejection.sh directly for all commands.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/rejection.sh" status "$@"
