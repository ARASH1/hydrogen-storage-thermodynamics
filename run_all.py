#!/usr/bin/env python3
"""Run the manuscript calculations, numerical checks and figure scripts."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = (
    "analyze_and_plot.py",
    "build_journal_energy_tables.py",
    "validate_statistics.py",
    "verify_ensemble_formulations.py",
    "verify_reported_results.py",
    "make_publication_figures.py",
    "make_figure9.py",
)

if __name__ == "__main__":
    for name in SCRIPTS:
        print(f"\n{name}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / name)],
                       cwd=ROOT, check=True)
    print("\nResults and figures are in results/ and figures/.")
