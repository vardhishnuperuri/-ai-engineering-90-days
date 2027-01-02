"""Day 11 test package for standard unittest discovery compatibility."""

from pathlib import Path

from repo_test_support import activate_day_imports

activate_day_imports(Path(__file__).resolve().parents[1])
