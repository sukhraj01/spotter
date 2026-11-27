"""A test that compares against a cached harness result (reports/cache, git-ignored; produced by scripts/run_all.sh) is SKIPPED, with the reason, when the cache does not exist yet
(a fresh clone before run_all.sh). Any other failure is reported as usual."""
import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except FileNotFoundError as e:
        if "reports/cache" in str(e) or "reports\\cache" in str(e):
            pytest.skip(f"needs reports/cache (run scripts/run_all.sh first): {e}")
        raise
