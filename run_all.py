"""Regenerate everything from data/raw: clean data, forecast pairs, every model, tables and figures.

Usage:  uv run python run_all.py

Runs the numbered scripts in scripts/ in order, so a new script (for example
scripts/10_gru_d.py) is picked up automatically. Then runs the scripts in
presentation/scripts/, which turn the results into the numbers and figures of the talk.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
pipeline = sorted((ROOT / "scripts").glob("[0-9]*.py"))
presentation = sorted((ROOT / "presentation" / "scripts").glob("*.py"))

for script in pipeline + presentation:
    print(f"\n=== {script.relative_to(ROOT)} ===", flush=True)
    subprocess.run([sys.executable, str(script)], check=True)
