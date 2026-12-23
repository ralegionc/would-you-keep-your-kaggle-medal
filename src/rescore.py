"""Round 3: how many medals change hands if the private board is scored again?

Fits true team quality from private scores (nonparametric maximum likelihood), re-scores with
fresh noise, and tests the same model on the public board, where turnover is observed.
Usage: python src/rescore.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, sys
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import round2 as R

ROOT = Path(__file__).resolve().parents[1]
EST, CHOICE = ["F", "F-MAD", "L", "L-MAD", "E", "E-MAD"], ["L", "L-MAD", "E", "E-MAD"]


def fit_quality(y, sd, n_grid=200, iters=150):
    """Grid of possible true scores and each team's posterior over it."""
    grid = np.unique(np.quantile(y, np.linspace(0, 1, n_grid)))
    logl = -0.5 * ((y[:, None] - grid[None, :]) / sd) ** 2
    like = np.exp(logl - logl.max(axis=1, keepdims=True))
    w = np.full(len(grid), 1 / len(grid))
    for _ in range(iters):
        post = like * w
        post /= post.sum(axis=1, keepdims=True)
        w = post.mean(axis=0)
    return grid, post


def zone(score, m, rng):
    """Mask of the top m; ties broken at random."""
    top = np.lexsort((rng.random(len(score)), -score))[:m]
    mask = np.zeros(len(score), bool); mask[top] = True
    return mask


def rescore(y, m, sd_new, rng, fit, sims=60):
    """Expected turnover of the top m, and chance the winner is still first."""
    grid, post = fit
    row = np.arange(len(y))
    cum = (post.cumsum(axis=1) + row[:, None]).ravel()          # one sorted array, one block per team
    base, first = zone(y, m, rng), np.argmax(y)
    lost = keep = 0.0
    for _ in range(sims):
        q = grid[np.clip(np.searchsorted(cum, row + rng.random(len(y))) - row * len(grid), 0, len(grid) - 1)]
        new = q + rng.normal(0, sd_new, len(y))
        lost += 1 - (base & zone(new, m, rng)).sum() / m
        keep += np.argmax(new) == first
    return lost / sims, keep / sims


def one(job):
    c, g = job
    rng = np.random.default_rng([20261223, int(c.Id)])           # same result in any order
    g = g.dropna(subset=["priv", "pubF", "PrivateLeaderboardRank"])
    m, p = int(g.Medal.notna().sum()), c.LeaderboardPercentage / 100
    if m < 3 or len(g) < 2 * m:
        return []
    sign = 1 if str(c.EvaluationAlgorithmIsMax) == "True" else -1
    g = g.assign(y=sign * g.priv, x=sign * g.pubF).sort_values("y", ascending=False)
    base = zone(g.y.values, m, rng)
    obs = 1 - (base & zone(g.x.values, m, rng)).sum() / m
    win = g.x.values[0] >= g.x.max()
    near, top = g.PrivateLeaderboardRank <= max(3 * m, 10), g.head(max(10 * m, 300))
    out = []
    for e in EST:
        s = R.spread(R.differences(g, e)[near], e.endswith("MAD"))
        if not np.isfinite(s) or s <= 0:
            continue
        sp, su = s * np.sqrt(p), s * np.sqrt(1 - p)
        fit = fit_quality(top.y.values, sp)
        pub, _ = rescore(top.y.values, m, su, rng, fit)
        new, stay = rescore(top.y.values, m, sp, rng, fit)
        out.append(dict(Id=c.Id, slug=c.Slug, est=e, m=m, p=p, observed=obs, winner_first_on_public=bool(win),
                        pred_public=pub, fresh=new, winner_stays=stay))
    return out


def judge(d):
    slope = np.polyfit(d.pred_public, d.observed, 1)[0]
    return dict(n=len(d), observed=round(d.observed.mean(), 3), predicted=round(d.pred_public.mean(), 3),
                mae=round((d.pred_public - d.observed).abs().mean(), 3), slope=round(slope, 3),
                corr=round(d.pred_public.corr(d.observed), 3))


def known_answer(rng, reps=60):
    """K4: predicted fresh turnover minus truth on synthetic boards, averaged."""
    err = []
    for i in range(reps):
        n, m = [(400, 40), (1500, 90)][i % 2]
        sd = [0.1, 0.3, 1.0][i % 3]
        q = -rng.exponential(1.0, n) if i % 4 < 2 else rng.normal(0, 1, n)
        y = q + rng.normal(0, sd, n)
        base = zone(y, m, rng)
        true = np.mean([1 - (base & zone(q + rng.normal(0, sd, n), m, rng)).sum() / m for _ in range(100)])
        err.append(rescore(y, m, sd, rng, fit_quality(y, sd))[0] - true)
    return float(np.mean(err)), float(np.mean(np.abs(err)))


def main():
    rng = np.random.default_rng(20261223)
    k_bias, k_abs = known_answer(rng)
    k4 = abs(k_bias) <= 0.03
    print("K4 bias", round(k_bias, 4), "mean abs", round(k_abs, 4), "PASS" if k4 else "FAIL", flush=True)
    if not k4:
        return
    comps, t = R.load()
    keep = pd.read_csv(ROOT / "results" / "luck_by_competition.csv").Id
    by = dict(tuple(t.groupby("CompetitionId")))
    slim = ["LeaderboardPercentage", "EvaluationAlgorithmIsMax", "Id", "Slug"]
    cols = ["priv", "pubF", "pub0", "priv0", "pubL", "privL", "PrivateLeaderboardRank", "Medal"]
    jobs = [(c[slim], by[c.Id][cols]) for _, c in comps[comps.Id.isin(keep)].iterrows()]
    del t, by
    with ProcessPoolExecutor(5) as pool:
        d = pd.DataFrame([r for rows in pool.map(one, jobs, chunksize=4) for r in rows])
    d.to_csv(ROOT / "results" / "round3.csv", index=False)
    fit = {e: judge(x) for e, x in d[d.Id % 2 == 0].groupby("est")}
    test = {e: judge(x) for e, x in d[d.Id % 2 == 1].groupby("est")}
    best = min(CHOICE, key=lambda e: fit[e]["mae"])
    h = test[best]
    r1 = abs(h["predicted"] - h["observed"]) <= 0.05 and 0.8 <= h["slope"] <= 1.2
    x = d[d.est == best]
    boot = [x.sample(len(x), replace=True, random_state=i)[["observed", "fresh", "winner_stays"]].mean() for i in range(1000)]
    ci = pd.DataFrame(boot).quantile([0.025, 0.975]).round(3)
    s = dict(K4_bias=round(k_bias, 4), chosen=best, R1_pass=bool(r1), held_out=h, choose=fit, test=test, n=len(x),
             observed_public_turnover=[round(x.observed.mean(), 3), *ci.observed],
             private_winner_first_on_public=round(x.winner_first_on_public.mean(), 3),
             fresh_turnover=[round(x.fresh.mean(), 3), *ci.fresh], fresh_median=round(x.fresh.median(), 3),
             winner_stays=[round(x.winner_stays.mean(), 3), *ci.winner_stays],
             fresh_by_estimator=d.groupby("est").fresh.mean().round(3).to_dict(),
             winner_by_estimator=d.groupby("est").winner_stays.mean().round(3).to_dict())
    json.dump(s, open(ROOT / "results" / "round3_summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
