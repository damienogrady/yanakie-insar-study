import hashlib
import importlib.util
from pathlib import Path

import numpy as np

SRC = (
    Path(__file__).parents[1]
    / "src/yanakie/vendor/etherington2020/discreteNaturalNeighbourInterpolation.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("etherington_nni", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vendored_file_unmodified():
    assert (
        hashlib.sha256(SRC.read_bytes()).hexdigest()
        == "223588589bb4f7cfd566cf7568b447cbfc1e8acc221325e5973dce996edd5cef"
    )


def test_nni_synthetic_smooth_field():
    nn = _load()
    rng = np.random.default_rng(0)
    n_side = 16
    C = [0.0, 0.0, n_side, n_side, 1.0]
    pts = rng.uniform(0.5, n_side - 0.5, size=(60, 2))
    z = 0.3 * pts[:, 0] + 0.2 * pts[:, 1]
    zi, ei = nn.nni(np.column_stack([pts, z]), C)
    xs = np.arange(n_side) + 0.5
    ys = (np.arange(n_side) + 0.5)[::-1]
    truth = 0.3 * xs[None, :] + 0.2 * ys[:, None]
    err = np.abs(zi - truth)
    assert np.nanmedian(err) < 0.5 and np.all(np.isfinite(ei))
    # error estimate should be higher where the true error is higher (rank correlation > 0)
    a, b = err.ravel().argsort().argsort(), ei.ravel().argsort().argsort()
    assert np.corrcoef(a, b)[0, 1] > 0
