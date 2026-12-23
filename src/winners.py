"""Round 4C: chance that the private winner would be first again, with noise measured among top teams.
Usage: python src/winners.py"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, sys
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import round2 as R
import rescore as S

ROOT = Path(__file__).resolve().parents[1]
BANDS = ["10", "20", "50", "zone"]


def first_rate(y, sd_new, rng, fit, sims=400):
    grid, post = fit; row = np.arange(len(y)); k = np.argmax(y); hit = 0
    cum = (post.cumsum(axis=1) + row[:, None]).ravel()
    for _ in range(sims):
        q = grid[np.clip(np.searchsorted(cum, row + rng.random(len(y))) - row * len(grid), 0, len(grid) - 1)]
        hit += np.argmax(q + rng.normal(0, sd_new, len(y))) == k
    return hit / sims


def one(job):
    c, g = job
    rng = np.random.default_rng([4, int(c.Id)])
    g = g.dropna(subset=["priv", "pubF", "PrivateLeaderboardRank"])
    m, p = int(g.Medal.notna().sum()), c.LeaderboardPercentage / 100
    if m < 3 or len(g) < 2 * m:
        return []
    sign = 1 if str(c.EvaluationAlgorithmIsMax) == "True" else -1
    g = g.assign(y=sign * g.priv, x=sign * g.pubF).sort_values("y", ascending=False)
    x, y = g.x.values, g.y.values
    if y[0] == y[1]:                                    # no unique private winner
        return []
    seen = (x[0] == x.max()) / (x == x.max()).sum()     # ties for first count as fractions
    top = y[:max(10 * m, 300)]; d = R.differences(g, "L-MAD"); out = []
    for b in BANDS:
        s = R.spread(d[g.PrivateLeaderboardRank <= (max(3 * m, 10) if b == "zone" else int(b))], True)
        if not np.isfinite(s) or s <= 0:
            continue
        fit = S.fit_quality(top, s * np.sqrt(p))
        out.append(dict(Id=c.Id, slug=c.Slug, band=b, observed=seen,
                        public=first_rate(top, s * np.sqrt(1 - p), rng, fit), fresh=first_rate(top, s * np.sqrt(p), rng, fit)))
    return out


def judge(d, const=None):
    r = dict(n=len(d), observed=round(d.observed.mean(), 3), predicted=round(d.public.mean(), 3),
             brier=round(((d.public - d.observed) ** 2).mean(), 4))
    if const is not None:
        r["brier_constant"] = round(((const - d.observed) ** 2).mean(), 4)
    return r


def main():
    comps, t = R.load()
    keep = pd.read_csv(ROOT / "results" / "luck_by_competition.csv").Id
    by = dict(tuple(t.groupby("CompetitionId")))
    cols = ["priv", "pubF", "pub0", "priv0", "pubL", "privL", "PrivateLeaderboardRank", "Medal"]
    jobs = [(c[["LeaderboardPercentage", "EvaluationAlgorithmIsMax", "Id", "Slug"]], by[c.Id][cols])
            for _, c in comps[comps.Id.isin(keep)].iterrows()]
    del t, by
    with ProcessPoolExecutor(5) as pool:
        d = pd.DataFrame([r for x in pool.map(one, jobs, chunksize=4) for r in x])
    d.to_csv(ROOT / "results" / "round4_winners.csv", index=False)
    d = d[d.groupby("Id").band.transform("size") == len(BANDS)]      # same competitions for every candidate
    even, odd = d[d.Id % 2 == 0], d[d.Id % 2 == 1]
    choose = {b: judge(x) for b, x in even.groupby("band")}
    best = min(choose, key=lambda b: choose[b]["brier"])
    const = even[even.band == best].observed.mean()
    test = {b: judge(x, const) for b, x in odd.groupby("band")}; h = test[best]
    out = dict(chosen=best, choose=choose, held_out=test,
               C1_pass=bool(abs(h["predicted"] - h["observed"]) <= 0.05 and h["brier"] < h["brier_constant"]),
               n=int(d.Id.nunique()), fresh_by_band=d.groupby("band").fresh.mean().round(3).to_dict())
    json.dump(out, open(ROOT / "results" / "round4_winners.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
