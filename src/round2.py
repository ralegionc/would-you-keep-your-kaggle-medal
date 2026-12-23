"""Round 2 (exploratory, PREREG Round 2 plan): one estimator chosen by K1b, applied to real data.

Per competition: share of medals inside public-to-private disagreement (by tier), whether the
winner is inside the disagreement with second place, and prize money in those competitions.
Usage: python src/round2.py [F F-MAD L L-MAD E E-MAD]  (default: all six)
"""
from pathlib import Path
import json, sys
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A

ROOT = Path(__file__).resolve().parents[1]
TIER = {1: "gold", 2: "silver", 3: "bronze"}


def spread(x, robust):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < A.MIN_BAND:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x))) if robust else x.std(ddof=1)


def load():
    comps, t = A.load()
    lat = pd.read_parquet(ROOT / "data" / "latest_unselected.parquet")
    t = t.merge(lat.drop(columns="fallback").rename(columns={"TeamId": "Id"}), on="Id", how="left")
    fin = pd.read_parquet(ROOT / "data" / "submissions_final.parquet")[["Id", "PublicScoreFullPrecision"]]
    t = t.merge(fin.rename(columns={"Id": "PrivateLeaderboardSubmissionId", "PublicScoreFullPrecision": "pubF"}),
                on="PrivateLeaderboardSubmissionId", how="left")
    return comps, t


def differences(t, est):
    """Public minus private score of the submission each estimator uses."""
    if est.startswith("F"):
        return t.pubF - t.priv                                   # final submission
    if est.startswith("E"):
        return t.pub0 - t.priv0                                  # earliest submission
    return (t.pubL - t.privL).fillna(t.pubF - t.priv)            # latest unselected, else final


def per_comp(c, g, robust, z=1.96):
    g = g.dropna(subset=["PrivateLeaderboardRank", "priv"]).sort_values("PrivateLeaderboardRank")
    med, non = g[g.Medal.notna()], g[g.Medal.isna()]
    if med.empty or non.empty or len(g) < 2:
        return None
    p = c.LeaderboardPercentage / 100
    sign = 1 if str(c.EvaluationAlgorithmIsMax) == "True" else -1
    cut = non.iloc[0]
    tied, tiers = [], {}
    for code, grp in med.groupby(med.Medal.astype(int)):
        r = grp.PrivateLeaderboardRank.max()
        se = np.sqrt(2 * p) * spread(g.d[g.PrivateLeaderboardRank <= max(3 * r, 10)], robust)
        if not np.isfinite(se) or se <= 0:                       # zero noise: not measurable
            return None
        gap = sign * (grp.priv - cut.priv)
        tied.append((gap.abs() < z * se).values)
        tiers[TIER.get(code, str(code))] = ((gap.abs() < z * se).mean(), se)
    tied = np.concatenate(tied)
    se_gold = tiers.get("gold", (None, np.nan))[1]
    w1, w2 = g.iloc[0], g.iloc[1]
    winner_gap = abs(w1.priv - w2.priv)
    usd = c.RewardQuantity if str(c.RewardType) == "USD" else 0.0
    return dict(Id=c.Id, slug=c.Slug, title=c.Title, year=pd.to_datetime(c.DeadlineDate).year,
                metric=c.EvaluationAlgorithmAbbreviation, segment=c.HostSegmentTitle, p=p,
                teams=c.TotalTeams, n_medals=len(med), share=float(tied.mean()),
                gold_share=tiers.get("gold", (np.nan,))[0], se_gold=se_gold,
                winner_gap_over_se=winner_gap / se_gold if se_gold else np.nan,
                winner_tied=bool(winner_gap < z * se_gold) if np.isfinite(se_gold) else None,
                usd=float(usd or 0))


def main(names):
    comps, t = load()
    keep = pd.read_csv(ROOT / "results" / "luck_by_competition.csv").Id      # same K3 exclusions
    comps = comps[comps.Id.isin(keep)]
    for est in names:
        t["d"] = differences(t, est)
        by = dict(tuple(t.groupby("CompetitionId")))
        rows = [r for _, c in comps.iterrows()
                if (r := per_comp(c, by.get(c.Id, t.iloc[:0]), est.endswith("MAD")))]
        df = pd.DataFrame(rows)
        df.to_csv(ROOT / "results" / f"round2_{est}.csv", index=False)
        wt = df[df.winner_tied == True]
        s = dict(estimator=est, n=len(df), n_unmeasurable=len(comps) - len(df),
                 median_share=round(df.share.median(), 3), mean_share=round(df.share.mean(), 3),
                 median_gold_share=round(df.gold_share.median(), 3),
                 share_comps_half_or_more=round((df.share >= 0.5).mean(), 3),
                 winner_tied_share=round(df.winner_tied.mean(), 3), n_winner_tied=len(wt),
                 usd_total=round(df.usd.sum()), usd_in_winner_tied=round(wt.usd.sum()),
                 featured_median=round(df[df.segment == "Featured"].share.median(), 3))
        json.dump(s, open(ROOT / "results" / f"round2_{est}_summary.json", "w"), indent=1)
        print(json.dumps(s))


if __name__ == "__main__":
    main(sys.argv[1:] or ["F", "F-MAD", "L", "L-MAD", "E", "E-MAD"])
