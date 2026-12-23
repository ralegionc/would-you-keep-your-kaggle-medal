"""Round 3: the re-scoring model on boards where the right answer is known."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rescore as S


def test_clear_gaps_never_change():
    rng = np.random.default_rng(0)
    y = -np.arange(100.0)
    lost, stays = S.rescore(y, 10, 0.01, rng, S.fit_quality(y, 0.01))
    assert lost == 0 and stays == 1


def test_identical_teams_reshuffle_completely():
    """Pure noise: a new draw keeps only m/n of the zone, by chance."""
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 400)
    lost, _ = S.rescore(y, 40, 1.0, rng, S.fit_quality(y, 1.0))
    assert lost > 0.75


def test_known_answer_bias():
    bias, _ = S.known_answer(np.random.default_rng(2), reps=12)
    assert abs(bias) < 0.05


def test_zone_breaks_ties_to_exact_size():
    assert S.zone(np.ones(50), 7, np.random.default_rng(3)).sum() == 7
