"""K1b: pick the estimator that survives junk early submissions (Round 2 plan in PREREG.md).

Variants are in time order. With probability JUNK a team's first variant is junk
(near chance for binary rows; much worse and noisier for the factor model). The final
submission is the variant with the best public score. Candidates:
  E      earliest variant, SD          E-MAD  earliest variant, 1.4826 x MAD
  L      latest non-final variant, SD  L-MAD  latest non-final variant, MAD
SE_hat = sqrt(2) * spread(d over band) * sqrt(p). Truth: median paired private SE between
medal teams and the cut team, from known per-row variances.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
JUNK = 0.5
EST = ["E", "E-MAD", "L", "L-MAD"]


def spread(x, robust):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if robust else x.std(ddof=1)


def estimates(d_e, d_l, band, p):
    s = np.sqrt(2 * p)
    return {"E": s * spread(d_e[band], False), "E-MAD": s * spread(d_e[band], True),
            "L": s * spread(d_l[band], False), "L-MAD": s * spread(d_l[band], True)}


def pick(pub, K):
    k = pub.argmax(1)
    last = np.where(k == K - 1, K - 2, K - 1) if K > 1 else np.zeros_like(k)
    return k, np.maximum(last, 0)


def run_binary(rng, n, p, T, K, M):
    n_pub = int(round(p * n))
    skill = np.sort(rng.normal(0.80, 0.02, T))
    row_diff = rng.normal(0, 1.0, n)
    finals = np.empty((T, n - n_pub), np.int8)
    pub = np.empty((T, K)); prv = np.empty((T, K))
    for i in range(T):
        lg = np.log(skill[i] / (1 - skill[i])) + rng.normal(0, 0.05, K)
        if rng.random() < JUNK:
            lg[0] = rng.normal(0.2, 0.3)
        rows = (rng.random((K, n)) < 1 / (1 + np.exp(-(lg[:, None] - row_diff)))).astype(np.int8)
        pub[i] = rows[:, :n_pub].mean(1); prv[i] = rows[:, n_pub:].mean(1)
        finals[i] = rows[pub[i].argmax(), n_pub:]
    k, last = pick(pub, K)
    priv = prv[np.arange(T), k]
    order = np.argsort(-priv); cut = order[M]
    true = np.median([np.std(finals[m].astype(float) - finals[cut], ddof=1) / np.sqrt(n - n_pub)
                      for m in order[:M]])
    d_e = pub[:, 0] - prv[:, 0]; d_l = pub[np.arange(T), last] - prv[np.arange(T), last]
    return estimates(d_e, d_l, order[:3 * M], p), true


def run_factor(rng, n, p, T, K, M):
    n_pub = int(round(p * n)); n_prv = n - n_pub
    mu = rng.normal(0, 0.01, T)[:, None] + rng.normal(0, 0.002, (T, K))
    junk = rng.random(T) < JUNK
    mu[junk, 0] += 0.3
    a = rng.normal(1, 0.3, T); f = rng.normal(0, 1, n)
    se, su, sj = 0.6, 0.2, 2.0
    var_extra = np.zeros((T, K)); var_extra[junk, 0] = sj ** 2
    e_pub = rng.normal(0, se / np.sqrt(n_pub), T)[:, None]; e_prv = rng.normal(0, se / np.sqrt(n_prv), T)[:, None]
    pub_l = mu + a[:, None] * f[:n_pub].mean() + e_pub + rng.normal(0, 1, (T, K)) * np.sqrt((su ** 2 + var_extra) / n_pub)
    prv_l = mu + a[:, None] * f[n_pub:].mean() + e_prv + rng.normal(0, 1, (T, K)) * np.sqrt((su ** 2 + var_extra) / n_prv)
    pub, prv = -pub_l, -prv_l
    k, last = pick(pub, K)
    priv = prv[np.arange(T), k]
    order = np.argsort(-priv); cut = order[M]; vf = f[n_pub:].var(ddof=1)
    ve = var_extra[np.arange(T), k]
    true = np.median([np.sqrt(((a[m] - a[cut]) ** 2 * vf + 2 * se ** 2 + 2 * su ** 2 + ve[m] + ve[cut]) / n_prv)
                      for m in order[:M]])
    d_e = pub[:, 0] - prv[:, 0]; d_l = pub[np.arange(T), last] - prv[np.arange(T), last]
    return estimates(d_e, d_l, order[:3 * M], p), true


def main(reps=40):
    rng = np.random.default_rng(20261218)
    grid = [("binary", n, p, 500, K) for n, p, K in itertools.product([1000, 5000], [0.1, 0.3, 0.5], [2, 5, 20])]
    grid += [("factor", n, p, 1000, K) for n, p, K in itertools.product([10_000, 100_000, 1_000_000], [0.1, 0.3, 0.5], [2, 5, 20])]
    cells = []
    for model, n, p, T, K in grid:
        fn = run_binary if model == "binary" else run_factor
        r = {e: [] for e in EST}
        for _ in range(reps):
            est, true = fn(rng, n, p, T, K, T // 10)
            for e in EST:
                r[e].append(est[e] / true)
        cells.append(dict(model=model, n=n, p=p, K=K, **{e: round(float(np.median(v)), 3) for e, v in r.items()}))
        print(cells[-1], flush=True)
    worst = {e: max(abs(np.log(c[e])) for c in cells) for e in EST}
    best = min(worst, key=worst.get)
    lo, hi = min(c[best] for c in cells), max(c[best] for c in cells)
    res = dict(cells=cells, worst_abs_log=worst, chosen=best, chosen_range=[lo, hi],
               validated=bool(lo >= 0.8 and hi <= 1.2))
    OUT.mkdir(exist_ok=True)
    json.dump(res, open(OUT / "k1b_simulation.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
