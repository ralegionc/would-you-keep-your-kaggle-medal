"""Round 4 helpers on data where the answer is known."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import design, persistence, rescore, winners


def test_ols_recovers_slopes():
    rng = np.random.default_rng(0); X = rng.normal(0, 1, (5000, 2))
    b, se = persistence.ols(X, 1 + 2 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(0, 1, 5000))
    assert np.allclose(b, [1, 2, -0.5], atol=0.06) and np.allclose(se, 1 / np.sqrt(5000), rtol=0.1)


def test_ridge_predicts_new_rows():
    rng = np.random.default_rng(1); X = rng.normal(3, 2, (400, 3)); y = 5 + X @ [1.0, 0.0, -2.0]
    _, pred = design.ridge(X[:300], y[:300])
    assert np.abs(pred(X[300:]) - y[300:]).max() < 0.2


def test_clear_winner_stays_and_tied_winner_does_not():
    rng = np.random.default_rng(2); y = -np.arange(50.0)
    assert winners.first_rate(y, 0.01, rng, rescore.fit_quality(y, 0.01)) == 1
    z = rng.normal(0, 1, 50)
    assert winners.first_rate(z, 1.0, rng, rescore.fit_quality(z, 1.0)) < 0.2
