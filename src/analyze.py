"""Luck share per medal competition, K2/K3 checks, and tests of H1-H4 (PREREG + Deviation 1).

Noise on a private gap: SE = sqrt(2) * sd(pub0 - priv0) * sqrt(p), with pub0/priv0 from each
team's earliest scored submission, over the band of final private ranks 1..3*r, where r is
the last rank of the medal tier (gold, silver or bronze). A medal team is "tied" if its
final private gap to the cut team (best-ranked non-medal team) is below z * SE of its tier.
"""
from pathlib import Path
import json, re
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
D, OUT = ROOT / "data", ROOT / "results"
MIN_BAND = 10

# K3: phrases marking a private board scored on later or live data (not a random split).
TIME_RX = re.compile(
    r"(private leaderboard|final leaderboard|final score|final ranking)[^.]{0,200}"
    r"(future|after the (competition|submission) deadline|forecasting phase|live data|new data|"
    r"collected after|real[- ]world (results|outcomes)|actual (results|outcomes))"
    r"|forecasting phase|time[- ]based split|split (by|on) time|scored on future", re.I)
THRESH_RX = re.compile(r"Accuracy|FScore|MAP|Kappa", re.I)
CONT_RX = re.compile(r"RMSE|RMSLE|MAE|LogLoss|MulticlassLoss|AUC|^MSE", re.I)
TIER = {"1": "gold", "2": "silver", "3": "bronze"}


def load():
    comps = pd.read_parquet(D / "competitions.parquet")
    text = pd.read_csv(D / "raw" / "Competitions.csv", usecols=["Id", "Overview", "DatasetDescription"])
    comps = comps.merge(text, on="Id", how="left")
    teams = pd.read_parquet(D / "teams.parquet")
    subs = pd.read_parquet(D / "submissions_final.parquet")[["Id", "PrivateScoreFullPrecision"]]
    early = pd.read_parquet(D / "earliest.parquet")
    medal_ids = set(teams.loc[teams.Medal.notna(), "CompetitionId"])
    t = teams[teams.CompetitionId.isin(medal_ids) & (teams.IsBenchmark.astype(str) != "True")]
    t = t.merge(subs.rename(columns={"Id": "PrivateLeaderboardSubmissionId", "PrivateScoreFullPrecision": "priv"}),
                on="PrivateLeaderboardSubmissionId", how="left")
    t = t.merge(early, left_on="Id", right_on="TeamId", how="left")
    return comps[comps.Id.isin(medal_ids)].copy(), t


def per_comp(c, t, z):
    t = t.dropna(subset=["PrivateLeaderboardRank", "priv"]).sort_values("PrivateLeaderboardRank")
    p = c.LeaderboardPercentage / 100
    sign = 1 if str(c.EvaluationAlgorithmIsMax) == "True" else -1
    med = t[t.Medal.notna()]
    non = t[t.Medal.isna()]
    if med.empty or non.empty:
        return None
    cut = non.iloc[0]
    d_all = (t.pub0 - t.priv0)
    out_rows, tiers_se = [], {}
    for code, grp in med.groupby(med.Medal.astype(int).astype(str)):
        r = grp.PrivateLeaderboardRank.max()
        band = d_all[t.PrivateLeaderboardRank <= 3 * r].dropna()
        if len(band) < MIN_BAND:
            return None
        se = np.sqrt(2) * band.std(ddof=1) * np.sqrt(p)
        tiers_se[TIER.get(code, code)] = se
        gap = sign * (grp.priv - cut.priv)
        out_rows.append(pd.DataFrame({"tier": TIER.get(code, code), "gap": gap.values,
                                      "se": se, "tied": (gap.abs() < z * se).values}))
    rows = pd.concat(out_rows)
    m = len(med)
    top = d_all[t.PrivateLeaderboardRank <= 3 * m].dropna()
    mid = d_all[(t.PrivateLeaderboardRank >= 200) & (t.PrivateLeaderboardRank <= 400)].dropna()
    return dict(Id=c.Id, slug=c.Slug, year=pd.to_datetime(c.DeadlineDate).year, p=p,
                metric=c.EvaluationAlgorithmAbbreviation, segment=c.HostSegmentTitle,
                n_medals=m, n_tied=int(rows.tied.sum()), luck_share=rows.tied.mean(),
                se_gold=tiers_se.get("gold"), se_bronze=tiers_se.get("bronze"),
                k2_ratio=(top.std() / mid.std()) if len(mid) >= 20 else np.nan)


def run(comps, t, z):
    res = []
    by = dict(tuple(t.groupby("CompetitionId")))
    for _, c in comps.iterrows():
        r = per_comp(c, by.get(c.Id, t.iloc[:0]), z)
        if r:
            res.append(r)
    return pd.DataFrame(res)


def main():
    comps, t = load()
    n0 = len(comps)
    txt = (comps.Overview.fillna("") + " " + comps.DatasetDescription.fillna(""))
    comps["time_split"] = txt.str.contains(TIME_RX)
    comps["bad_p"] = ~comps.LeaderboardPercentage.between(1, 99)
    excl = comps[comps.time_split | comps.bad_p]
    keep = comps[~(comps.time_split | comps.bad_p)]
    df = run(keep, t, 1.96)
    df["mclass"] = np.where(df.metric.str.contains(THRESH_RX), "threshold",
                            np.where(df.metric.str.contains(CONT_RX), "continuous", "other"))
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "luck_by_competition.csv", index=False)
    excluded_share = 1 - len(df) / n0

    k2 = float(df.k2_ratio.median())
    h1 = float(df.luck_share.median())
    th, co = df[df.mclass == "threshold"].luck_share, df[df.mclass == "continuous"].luck_share
    h2 = stats.mannwhitneyu(th, co, alternative="greater")
    h3 = stats.spearmanr(df.year, df.luck_share)
    h4 = stats.spearmanr(df.p, df.luck_share)
    rob164 = run(keep, t, 1.64).luck_share.median()
    feat = df[df.segment == "Featured"].luck_share.median()
    summary = dict(
        n_medal_comps=n0, n_excluded_time=int(comps.time_split.sum()), n_excluded_p=int(comps.bad_p.sum()),
        n_analysed=len(df), excluded_share=round(excluded_share, 3), K3_restricted=excluded_share > 0.4,
        K2_median_ratio=round(k2, 3), K2_fired=k2 > 2,
        H1_median_luck_share=round(h1, 3), H1_pass=h1 >= 0.25,
        pooled_tied=int(df.n_tied.sum()), pooled_medals=int(df.n_medals.sum()),
        H2=dict(n_threshold=len(th), n_continuous=len(co), median_threshold=round(float(th.median()), 3),
                median_continuous=round(float(co.median()), 3), p=float(h2.pvalue), pass_=bool(h2.pvalue < 0.05)),
        H3=dict(rho=round(float(h3.statistic), 3), p=float(h3.pvalue), pass_=bool(h3.statistic > 0 and h3.pvalue < 0.05)),
        H4=dict(rho=round(float(h4.statistic), 3), p=float(h4.pvalue), pass_=bool(h4.statistic > 0 and h4.pvalue < 0.05)),
        robust_z164_median=round(float(rob164), 3), robust_featured_median=round(float(feat), 3),
        share_comps_with_any_tied=round(float((df.n_tied > 0).mean()), 3),
        share_comps_gold_tied_with_cut=None,
    )
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))
    print(excl[["Slug", "time_split", "bad_p"]].head(40).to_string())


if __name__ == "__main__":
    main()
