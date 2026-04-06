# start_agents.sh Quick Guide

## Purpose

This script manages the multi-agent launcher process in one place.

It supports:

- Foreground start
- Background start
- Status checks
- Graceful stop

## Managed files

- Log file: start_agents.log
- PID file: start_agents.pid

## Commands

- ./start_agents.sh start [args...]
  - Starts the launcher in foreground.
  - Runs: python start_multi_agents.py [args...]

- ./start_agents.sh start-bg [args...]
  - Starts the launcher in background.
  - Saves PID and writes output to start_agents.log.

- ./start_agents.sh status [--port PORT]
  - Shows launcher status, PID, uptime, and recent logs.
  - Checks gateway health at http://localhost:PORT/health.

- ./start_agents.sh stop
  - Stops managed launcher process.
  - Cleans up unmanaged launcher processes if found.

- ./start_agents.sh help
  - Shows usage help.

## Quick start

```bash
chmod +x start_agents.sh
./start_agents.sh start-bg
./start_agents.sh status
tail -f start_agents.log
./start_agents.sh stop
```

## Useful notes

- Any args after start/start-bg are forwarded to start_multi_agents.py.
- Running with no command defaults to start.
- Unknown first argument is forwarded to start for backward compatibility.
- The script auto-activates a virtual environment if found at:
  - ./venv/bin/activate
  - ../venv/bin/activate
- Runtime library paths are set to avoid common GLIBCXX conflicts.

## Troubleshooting

- If status shows NOT RUNNING but launcher processes still exist:
  - Run ./start_agents.sh stop
  - Then check with: pgrep -f "[p]ython .\*start_multi_agents.py"

- If gateway health is not responding yet:
  - Wait a bit and re-run status
  - Check startup logs with: tail -f start_agents.log
