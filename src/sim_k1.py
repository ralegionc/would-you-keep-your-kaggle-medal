"""K1: does the public-vs-private noise estimator recover the true noise on a private gap?

Synthetic leaderboards with known truth. Each team has K submission variants and picks
the one with the best public score (as real teams do). Two row models:

* binary: each row is right/wrong (accuracy-like), simulated row by row (small n).
* factor: per-row loss = team mean + team loading * shared row factor + team noise
  + variant noise; means over a subset are drawn exactly, so large n is cheap.

Estimator (PREREG): SE_hat = sd over band pairs of (g_pub - g_priv) * sqrt(p),
which for team-level d_i = pub_i - priv_i equals sqrt(2) * sd(d over band) * sqrt(p).
Truth: SE of the private gap between each medal team and the cut team, computed from
the known per-row variance of their paired difference. K1 passes if the median of
SE_hat / SE_true over runs lies in [0.8, 1.2] in every cell.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np

ORIGINAL = "--original" in sys.argv      # pre-Deviation-1 estimator: the selected submission
OUT = Path(__file__).resolve().parents[1] / "results"


def estimator(pub0, priv0, order, M, p):
    """Deviation 1: d from each team's earliest (unselected) submission, band by final rank."""
    band = order[: 3 * M]
    d = pub0[band] - priv0[band]
    return np.sqrt(2) * d.std(ddof=1) * np.sqrt(p)


def run_binary(rng, n, p, T, K, M, early_gap=0.0):
    n_pub = int(round(p * n))
    skill = np.sort(rng.normal(0.80, 0.02, T))
    row_diff = rng.normal(0, 1.0, n)                      # shared row difficulty
    best_rows = np.empty((T, n), dtype=np.int8)
    pub = np.empty(T); priv = np.empty(T); pub0 = np.empty(T); priv0 = np.empty(T)
    for i in range(T):
        off = rng.normal(0, 0.05, K); off[0] -= early_gap
        logit = np.log(skill[i] / (1 - skill[i])) + off[:, None] - row_diff
        rows = (rng.random((K, n)) < 1 / (1 + np.exp(-logit))).astype(np.int8)
        ps = rows[:, :n_pub].mean(1)
        k = ps.argmax()
        best_rows[i] = rows[k]; pub[i] = ps[k]; priv[i] = rows[k, n_pub:].mean()
        pub0[i] = ps[0]; priv0[i] = rows[0, n_pub:].mean()
    order = np.argsort(-priv)
    cut = order[M]
    true = [np.std(best_rows[m, n_pub:].astype(float) - best_rows[cut, n_pub:], ddof=1)
            / np.sqrt(n - n_pub) for m in order[:M]]
    if ORIGINAL:
        pub0, priv0 = pub, priv
    return estimator(pub0, priv0, order, M, p), float(np.median(true))


def run_factor(rng, n, p, T, K, M, early_gap=0.0):
    n_pub = int(round(p * n)); n_prv = n - n_pub
    mu = rng.normal(0, 0.01, T)[:, None] + rng.normal(0, 0.002, (T, K))
    mu[:, 0] += early_gap * 0.01
    a = rng.normal(1, 0.3, T)
    f = rng.normal(0, 1, n)
    se, su = 0.6, 0.2                                     # team and variant row noise sd
    e_pub = rng.normal(0, se / np.sqrt(n_pub), T)[:, None]
    e_prv = rng.normal(0, se / np.sqrt(n_prv), T)[:, None]
    pub_all = mu + a[:, None] * f[:n_pub].mean() + e_pub + rng.normal(0, su / np.sqrt(n_pub), (T, K))
    prv_all = mu + a[:, None] * f[n_pub:].mean() + e_prv + rng.normal(0, su / np.sqrt(n_prv), (T, K))
    k = pub_all.argmin(1)                                 # lower loss is better
    pub = -pub_all[np.arange(T), k]; priv = -prv_all[np.arange(T), k]
    pub0 = -pub_all[:, 0]; priv0 = -prv_all[:, 0]
    order = np.argsort(-priv)
    cut = order[M]; vf = f[n_pub:].var(ddof=1)
    true = [np.sqrt(((a[m] - a[cut]) ** 2 * vf + 2 * se ** 2 + 2 * su ** 2) / n_prv)
            for m in order[:M]]
    if ORIGINAL:
        pub0, priv0 = pub, priv
    return estimator(pub0, priv0, order, M, p), float(np.median(true))


def main(reps=40):
    rng = np.random.default_rng(20261217)
    cells = []
    grid = [("binary", n, p, 500, K) for n, p, K in itertools.product([1000, 5000], [0.1, 0.3, 0.5], [1, 5, 20])]
    grid += [("factor", n, p, 1000, K) for n, p, K in itertools.product([10_000, 100_000, 1_000_000], [0.1, 0.3, 0.5], [1, 5, 20])]
    grid = [g + (0.0,) for g in grid]
    if not ORIGINAL:
        grid += [("binary", n, 0.3, 500, K, 0.3) for n, K in itertools.product([1000, 5000], [5, 20])]
        grid += [("factor", 100_000, 0.3, 1000, K, 1.0) for K in [5, 20]]
    for model, n, p, T, K, eg in grid:
        M = T // 10
        fn = run_binary if model == "binary" else run_factor
        ratios = [np.divide(*fn(rng, n, p, T, K, M, eg)) for _ in range(reps)]
        med = float(np.median(ratios))
        cells.append(dict(model=model, n=n, p=p, T=T, K=K, early_gap=eg, median_ratio=round(med, 3),
                          iqr=[round(float(x), 3) for x in np.percentile(ratios, [25, 75])],
                          pass_=bool(0.8 <= med <= 1.2)))
        print(cells[-1], flush=True)
    OUT.mkdir(exist_ok=True)
    verdict = all(c["pass_"] for c in cells)
    json.dump(dict(cells=cells, K1_pass=verdict), open(OUT / ("k1_simulation.json" if ORIGINAL else "k1_rerun_deviation1.json"), "w"), indent=1)
    print("K1", "PASS" if verdict else "FAIL")


if __name__ == "__main__":
    main(int(next((a for a in sys.argv[1:] if a.isdigit()), 40)))
