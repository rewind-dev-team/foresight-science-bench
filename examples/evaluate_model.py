"""Explicit one-task model call using the process environment."""
import argparse
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--task", default="fs-09")
args = p.parse_args()
subprocess.run([sys.executable, "-m", "foresight_science", "evaluate",
                "--model", args.model, "--task", args.task], check=True)
