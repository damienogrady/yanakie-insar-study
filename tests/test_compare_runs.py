import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "compare_runs", Path(__file__).resolve().parent.parent / "scripts" / "compare_runs.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)

NOW, AGE = 1_000_000.0, 3600


def c(rel, vm, local, vs="a", ls="a"):
    return cr.classify(rel, vm, local, vs, ls, NOW, AGE)[0]


def test_safe_when_identical():
    assert c("w/p.tif", (10, 1.0), (10, 5.0)) == cr.SAFE


def test_protected_non_pair_files():
    for rel in ("job-results.json", "w.log", ".driver.lock", "w/job-results.json", "w/x.tif.part"):
        assert c(rel, (10, 1.0), (10, 1.0)) == cr.PROTECTED


def test_recent_file_protected():
    assert c("w/p.tif", (10, NOW - 10), (10, 1.0)) == cr.PROTECTED


def test_missing_and_differs():
    assert c("w/p.tif", (10, 1.0), None) == cr.MISSING
    assert c("w/p.tif", (10, 1.0), (11, 1.0)) == cr.DIFFERS
    assert c("w/p.tif", (10, 1.0), (10, 1.0), "a", "b") == cr.DIFFERS
    assert c("w/p.tif", (10, 1.0), (10, 1.0), None, "a") == cr.DIFFERS
