"""Activate Day 11 legacy module imports without affecting other day suites."""

from pathlib import Path

from repo_test_support import activate_day_imports

DAY_DIRECTORY = Path(__file__).resolve().parents[1]
activate_day_imports(DAY_DIRECTORY)
