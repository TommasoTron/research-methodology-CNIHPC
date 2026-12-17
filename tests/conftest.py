import subprocess
import sys
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session", autouse=True)
def build_engine():
    b = ROOT / "engine" / "build"
    b.mkdir(exist_ok=True)
    subprocess.run(["cmake", "..", "-DCMAKE_BUILD_TYPE="], cwd=b, check=True, capture_output=True)
    subprocess.run(["make", "-j4"], cwd=b, check=True, capture_output=True)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """Skip (instead of fail) tests whose input under out/ is not part of this checkout.

    The preprocessed trace is regenerated with `python -m faasburst.data`; archived outputs are not shipped.
    """
    outcome = yield
    exc = outcome.excinfo[1] if outcome.excinfo else None
    if isinstance(exc, FileNotFoundError) and exc.filename and str(ROOT / "out") in str(exc.filename):
        pytest.skip(f"missing input: {exc.filename}")
