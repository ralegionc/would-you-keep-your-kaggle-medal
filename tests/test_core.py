"""Tests that can fail: the noise formula, the robust spread, and a toy leaderboard."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import round2 as R
import sim_k1b as S


def test_sqrt_p_identity():
    """SE(private gap) = sd(g_pub - g_priv) * sqrt(p) for independent row noise."""
    rng = np.random.default_rng(0)
    n, p, s = 20_000, 0.3, 1.0
    n_pub = int(n * p)
    diffs = rng.normal(0.0, s, (4000, n))           # per-row paired score difference, 4000 replicates
    g_pub, g_priv = diffs[:, :n_pub].mean(1), diffs[:, n_pub:].mean(1)
    est = (g_pub - g_priv).std() * np.sqrt(p)
    assert est == pytest.approx(s / np.sqrt(n - n_pub), rel=0.05)


def test_mad_matches_sd_on_normal_and_ignores_junk():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2.0, 50_000)
    assert R.spread(x, True) == pytest.approx(2.0, rel=0.03)
    junk = np.concatenate([x, rng.normal(0, 50, 5000)])
    assert R.spread(junk, True) < 2.4 < R.spread(junk, False)


def test_spread_needs_minimum_band():
    assert np.isnan(R.spread(np.arange(3.0), False))


def toy(gap_cut, d_sd, p=0.5, n_teams=40, n_medal=4, is_max=True):
    priv = 1.0 - 0.001 * np.arange(n_teams)
    priv[n_medal:] -= gap_cut                     # gap between last medal and cut team
    rng = np.random.default_rng(2)
    g = pd.DataFrame({"PrivateLeaderboardRank": np.arange(1, n_teams + 1), "priv": priv,
                      "Medal": [3.0] * n_medal + [np.nan] * (n_teams - n_medal),
                      "d": rng.normal(0, d_sd, n_teams)})
    c = pd.Series(dict(LeaderboardPercentage=p * 100, EvaluationAlgorithmIsMax=str(is_max), Id=1, Slug="t",
                       Title="t", DeadlineDate="2020-01-01", EvaluationAlgorithmAbbreviation="AUC",
                       HostSegmentTitle="Featured", TotalTeams=n_teams, RewardType="USD", RewardQuantity=1000))
    return c, g


def test_big_gap_means_no_ties():
    c, g = toy(gap_cut=1.0, d_sd=1e-4)
    assert R.per_comp(c, g, robust=False)["share"] == 0.0


def test_tiny_gap_means_all_tied():
    c, g = toy(gap_cut=0.0, d_sd=1.0)
    assert R.per_comp(c, g, robust=False)["share"] == 1.0


def test_simulation_truth_k1_binary_no_selection():
    """With one submission per team and no junk, the estimator should match truth."""
    S.JUNK = 0.0
    rng = np.random.default_rng(3)
    ratios = []
    for _ in range(6):
        est, true = S.run_binary(rng, 2000, 0.3, 300, 1, 30)
        ratios.append(est["E"] / true)
    S.JUNK = 0.5
    assert 0.85 < np.median(ratios) < 1.15
