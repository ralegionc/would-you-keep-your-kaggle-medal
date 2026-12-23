"""Round 4A: does a finish in a fragile competition say less about the next result?
Usage: python src/persistence.py. Only competition-level summaries are written."""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def ols(X, y):
    """Coefficients and HC1 robust standard errors."""
    X = np.column_stack([np.ones(len(y)), X]); XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y; e = y - X @ b
    V = XtX @ (X.T * e ** 2) @ X @ XtX * len(y) / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(V))


def load():
    comps = pd.read_parquet(ROOT / "data" / "competitions.parquet")
    t = pd.read_parquet(ROOT / "data" / "teams.parquet")
    t = t[(t.IsBenchmark.astype(str) != "True") & t.PrivateLeaderboardRank.notna()]
    medal = t[t.Medal.notna()].groupby("CompetitionId").size().rename("M")
    t = t[t.CompetitionId.isin(medal.index)].merge(medal, left_on="CompetitionId", right_index=True)
    size = t.groupby("CompetitionId").PrivateLeaderboardRank.transform("max")
    t["beat"] = 1 - (t.PrivateLeaderboardRank - 1) / (size - 1).clip(lower=1)
    t["deadline"] = t.CompetitionId.map(pd.to_datetime(comps.set_index("Id").DeadlineDate))
    ids = set(t.Id); parts = []
    for ch in pd.read_csv(ROOT / "data" / "raw" / "TeamMemberships.csv", usecols=["TeamId", "UserId"], chunksize=3_000_000):
        parts.append(ch[ch.TeamId.isin(ids)])
    x = pd.concat(parts).drop_duplicates().merge(
        t[["Id", "CompetitionId", "PrivateLeaderboardRank", "Medal", "M", "beat", "deadline"]], left_on="TeamId", right_on="Id")
    x["medal"] = x.Medal.notna().astype(float)
    x = x.sort_values(["UserId", "deadline", "CompetitionId"]).drop_duplicates(["UserId", "CompetitionId"])
    # next result: nearest strictly later deadline
    ev = x[["UserId", "deadline", "beat", "medal"]].drop_duplicates(["UserId", "deadline"])
    g = ev.groupby("UserId")
    ev = ev.assign(next_beat=g.beat.shift(-1), next_medal=g.medal.shift(-1))
    return x.merge(ev[["UserId", "deadline", "next_beat", "next_medal"]], on=["UserId", "deadline"]), comps


def main():
    x, comps = load()
    s = json.load(open(ROOT / "results" / "round3_summary.json"))
    r3 = pd.read_csv(ROOT / "results" / "round3.csv"); r3 = r3[r3.est == s["chosen"]].set_index("Id")
    x = x[x.CompetitionId.isin(r3.index) & x.next_beat.notna()]
    teams = comps.set_index("Id").TotalTeams
    rows = []
    for cid, g in x.groupby("CompetitionId"):
        top = g[g.PrivateLeaderboardRank <= 5 * g.M]
        med, near = g[g.medal == 1], g[(g.medal == 0) & (g.PrivateLeaderboardRank > g.M) & (g.PrivateLeaderboardRank <= 2 * g.M)]
        rows.append(dict(Id=cid, fragility=r3.fresh[cid], teams=teams[cid], year=g.deadline.iloc[0].year, n=len(top),
                         persistence=stats.spearmanr(top.beat, top.next_beat)[0] if len(top) >= 50 else np.nan,
                         n_med=len(med), med_again=med.next_medal.sum(), med_beat=med.next_beat.sum(),
                         n_near=len(near), near_medal=near.next_medal.sum(), near_beat=near.next_beat.sum()))
    d = pd.DataFrame(rows); d.to_csv(ROOT / "results" / "round4_persistence.csv", index=False)
    a = d.dropna(subset=["persistence"])
    b, se = ols(np.column_stack([a.fragility, np.log(a.teams), a.year - 2018]), a.persistence.values)
    p1 = float(stats.norm.cdf(b[1] / se[1]))
    rho = stats.spearmanr(a.fragility, a.persistence)
    q = d.fragility.quantile([1 / 3, 2 / 3]).values
    third = np.digitize(d.fragility, q)

    def adv(z, a_="med_again", b_="near_medal"):
        return z[a_].sum() / z.n_med.sum() - z[b_].sum() / z.n_near.sum()
    rng = np.random.default_rng(4)
    groups = [d[third == k] for k in range(3)]
    boot = np.array([[adv(z.sample(len(z), replace=True, random_state=int(rng.integers(1e9)))) for z in groups] for _ in range(2000)])
    diff = boot[:, 0] - boot[:, 2]; ci = np.quantile(diff, [0.025, 0.975])
    out = dict(n_comps=len(a), n_people_results=int(a.n.sum()), median_persistence=round(a.persistence.median(), 3),
               A1=dict(slope=round(b[1], 3), se=round(se[1], 3), p_one_sided=p1, rho=round(rho[0], 3), passed=bool(b[1] < 0 and p1 < 0.05)),
               A2=dict(thirds=[dict(fragility=round(z.fragility.mean(), 3), comps=len(z), medal_next=round(z.med_again.sum() / z.n_med.sum(), 3),
                                    near_miss_next=round(z.near_medal.sum() / z.n_near.sum(), 3), advantage=round(adv(z), 3),
                                    ci=np.quantile(boot[:, k], [0.025, 0.975]).round(3).tolist()) for k, z in enumerate(groups)],
                       difference=round(adv(groups[0]) - adv(groups[2]), 3), ci=ci.round(3).tolist(), passed=bool(ci[0] > 0)))
    json.dump(out, open(ROOT / "results" / "round4_persistence.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
