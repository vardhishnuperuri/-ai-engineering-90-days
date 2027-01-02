"""Day 11 package and isolated unittest discovery setup."""

from repo_test_support import activate_day_imports, discover_day_tests

activate_day_imports(__file__)


def load_tests(loader, tests, pattern):
    return discover_day_tests(loader, __file__, pattern)
