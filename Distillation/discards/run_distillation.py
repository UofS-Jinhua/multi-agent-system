#!/usr/bin/env python3
"""
Automated Distillation Pipeline
================================
Python version of the distillation automation script.

1. Starts teacher model in background (if not already running)
2. Waits for model to load and respond
3. Runs rejection sampling
4. Optionally stops the teacher server when done

Usage:
    # Run with defaults:
    python run_distillation.py

    # Custom sampling parameters:
    python run_distillation.py --n-samples 8 --temperature 0.8

    # Stop server when done:
    python run_distillation.py --stop-after

    # Custom input/output:
    python run_distillation.py --input custom_data.jsonl --output custom_output.jsonl
"""

import os
import sys
import time
import subprocess
import argparse
import requests
from pathlib import Path


class Colors:
    """ANSI color codes for terminal output."""
    RED = '\033[0;31m'
    GREEN = '\033[0;32m'
    YELLOW = '\033[1;33m'
    BLUE = '\033[0;34m'
    NC = '\033[0m'  # No Color


def print_colored(text: str, color: str = Colors.NC):
    """Print colored text to terminal."""
    print(f"{color}{text}{Colors.NC}")


def check_server_running(pid_file: Path, teacher_url: str) -> tuple[bool, bool]:
    """
    Check if teacher server is running.
    
    Returns:
        (process_exists, responding)
    """
    if not pid_file.exists():
        return False, False
    
    try:
        with open(pid_file, 'r') as f:
            pid = int(f.read().strip())
        
        # Check if process exists
        try:
            os.kill(pid, 0)  # Doesn't actually kill, just checks existence
        except OSError:
            return False, False
        
        # Check if responding
        try:
            response = requests.get(f"{teacher_url}/health", timeout=2)
            return True, response.status_code == 200
        except requests.RequestException:
            return True, False
            
    except (ValueError, IOError):
        return False, False


def wait_for_server(teacher_url: str, pid_file: Path, max_wait_time: int = 600) -> bool:
    """
    Wait for teacher server to be ready.
    
    Args:
        teacher_url: URL of the teacher server
        pid_file: Path to PID file
        max_wait_time: Maximum seconds to wait
        
    Returns:
        True if server is ready, False if timeout or error
    """
    print_colored("[2/3] Waiting for model to load...", Colors.YELLOW)
    print(f"This may take several minutes (checking health endpoint every 10s)")
    print()
    
    elapsed = 0
    while elapsed < max_wait_time:
        try:
            response = requests.get(f"{teacher_url}/health", timeout=5)
            if response.status_code == 200:
                print_colored("\n✓ Model is loaded and ready!", Colors.GREEN)
                print()
                return True
        except requests.RequestException:
            pass
        
        # Show progress
        print(f"\r⏳ Waiting... {elapsed}s / {max_wait_time}s", end='', flush=True)
        
        time.sleep(10)
        elapsed += 10
        
        # Check if process died
        if pid_file.exists():
            try:
                with open(pid_file, 'r') as f:
                    pid = int(f.read().strip())
                try:
                    os.kill(pid, 0)
                except OSError:
                    print_colored("\n✗ Teacher server process died unexpectedly", Colors.RED)
                    return False
            except (ValueError, IOError):
                pass
    
    print_colored(f"\n✗ Timeout waiting for model to load ({max_wait_time}s)", Colors.RED)
    return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Automated Distillation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with defaults:
  python run_distillation.py

  # Custom sampling parameters:
  python run_distillation.py --n-samples 8 --temperature 0.8

  # Stop server when done:
  python run_distillation.py --stop-after

  # Custom input/output:
  python run_distillation.py --input custom_data.jsonl --output custom_output.jsonl
        """
    )
    
    parser.add_argument("--stop-after", action="store_true",
                        help="Stop teacher server after sampling completes")
    parser.add_argument("--teacher-url", type=str, default="http://localhost:8000",
                        help="URL of the teacher model server")
    parser.add_argument("--max-wait", type=int, default=600,
                        help="Maximum seconds to wait for model to load")
    
    # Parse known args, pass the rest to rejection_sampling.py
    args, sampling_args = parser.parse_known_args()
    
    # Setup paths
    script_dir = Path(__file__).parent.absolute()
    pid_file = script_dir / "teacher_server.pid"
    log_file = script_dir / "teacher_server.log"
    
    print_colored("========================================", Colors.BLUE)
    print(" Automated Distillation Pipeline")
    print_colored("========================================", Colors.BLUE)
    print()
    
    # Step 1: Check if teacher is already running
    print_colored("[1/3] Checking teacher server status...", Colors.YELLOW)
    
    process_exists, responding = check_server_running(pid_file, args.teacher_url)
    
    already_running = False
    if process_exists:
        if responding:
            print_colored("✓ Teacher server is already running and responding", Colors.GREEN)
            already_running = True
        else:
            print_colored("⚠ Teacher server process exists but not responding yet...", Colors.YELLOW)
            already_running = True
    
    # Step 2: Start teacher if not running
    if not already_running:
        print_colored("Starting teacher server in background...", Colors.YELLOW)
        
        start_script = script_dir / "start_teacher_background.sh"
        if not start_script.exists():
            print_colored(f"✗ Error: {start_script} not found", Colors.RED)
            sys.exit(1)
        
        try:
            subprocess.run([str(start_script)], check=True)
            print_colored("✓ Teacher server launched", Colors.GREEN)
            print()
        except subprocess.CalledProcessError as e:
            print_colored(f"✗ Failed to start teacher server: {e}", Colors.RED)
            sys.exit(1)
    
    print()
    
    # Step 3: Wait for model to load
    if not wait_for_server(args.teacher_url, pid_file, args.max_wait):
        print_colored(f"Check log file: {log_file}", Colors.RED)
        sys.exit(1)
    
    # Step 4: Run rejection sampling
    print_colored("[3/3] Running rejection sampling...", Colors.YELLOW)
    print()
    
    if not sampling_args:
        print("Using default parameters (math_data.jsonl -> math_distilled.jsonl)")
    else:
        print(f"Custom parameters: {' '.join(sampling_args)}")
    print()
    
    rejection_script = script_dir / "rejection_sampling.py"
    if not rejection_script.exists():
        print_colored(f"✗ Error: {rejection_script} not found", Colors.RED)
        sys.exit(1)
    
    try:
        result = subprocess.run(
            [sys.executable, str(rejection_script)] + sampling_args,
            cwd=script_dir
        )
        sampling_exit_code = result.returncode
    except Exception as e:
        print_colored(f"✗ Error running rejection sampling: {e}", Colors.RED)
        sys.exit(1)
    
    print()
    
    if sampling_exit_code == 0:
        print_colored("✓ Rejection sampling completed successfully!", Colors.GREEN)
    else:
        print_colored(f"✗ Rejection sampling failed with exit code {sampling_exit_code}", Colors.RED)
    
    # Step 5: Optionally stop the server
    if args.stop_after:
        print()
        print_colored("Stopping teacher server...", Colors.YELLOW)
        
        stop_script = script_dir / "stop_teacher.sh"
        if stop_script.exists():
            try:
                subprocess.run([str(stop_script)], check=True)
                print_colored("✓ Teacher server stopped", Colors.GREEN)
            except subprocess.CalledProcessError as e:
                print_colored(f"⚠ Warning: Failed to stop server: {e}", Colors.YELLOW)
        else:
            print_colored(f"⚠ Warning: {stop_script} not found", Colors.YELLOW)
    
    print()
    print_colored("========================================", Colors.BLUE)
    print(" Pipeline Complete")
    print_colored("========================================", Colors.BLUE)
    print()
    
    sys.exit(sampling_exit_code)


if __name__ == "__main__":
    main()
