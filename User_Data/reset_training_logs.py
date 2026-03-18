#!/usr/bin/env python3
"""Archive or purge active JSONL logs in User_Data after a fine-tuning cycle."""

import argparse
import os
import shutil
from datetime import datetime


def collect_jsonl_files(data_dir: str):
    if not os.path.exists(data_dir):
        return []
    return [
        os.path.join(data_dir, name)
        for name in os.listdir(data_dir)
        if name.endswith(".jsonl") and os.path.isfile(os.path.join(data_dir, name))
    ]


def archive_files(files, data_dir: str):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_dir = os.path.join(data_dir, "archive", stamp)
    os.makedirs(archive_dir, exist_ok=True)

    for path in files:
        target = os.path.join(archive_dir, os.path.basename(path))
        shutil.move(path, target)
        print(f"[archive] moved {os.path.basename(path)} -> {target}")


def purge_files(files):
    for path in files:
        os.remove(path)
        print(f"[purge] removed {path}")


def main():
    parser = argparse.ArgumentParser(description="Reset training logs in User_Data")
    parser.add_argument("--mode", choices=["archive", "purge"], default="archive")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation")
    parser.add_argument("--data-dir", default="User_Data", help="Path to User_Data directory")
    args = parser.parse_args()

    files = collect_jsonl_files(args.data_dir)
    if not files:
        print("No JSONL log files found.")
        return

    print("Files to reset:")
    for path in files:
        print(f"- {path}")

    if not args.yes:
        confirmation = input(f"Proceed with mode={args.mode}? type 'yes' to continue: ").strip().lower()
        if confirmation != "yes":
            print("Aborted.")
            return

    if args.mode == "archive":
        archive_files(files, args.data_dir)
    else:
        purge_files(files)


if __name__ == "__main__":
    main()
