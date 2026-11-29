"""Shared code for the EQRN geomagnetic storm project: data loading, GPD formulas, plot style."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "omni"
RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"
