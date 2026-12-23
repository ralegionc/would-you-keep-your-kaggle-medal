"""Exploratory: formula-based noise for competitions whose test-set size is stated in the description.

Test sizes were read by hand from the regex hits (see LOG.md). Private rows = n * (1 - p).
Accuracy: SE of a paired gap lies between sqrt(|gap|/n_priv) (fewest possible disagreements)
and sqrt((errA + errB)/n_priv) (most). AUC: Hanley-McNeil SE with balanced classes, paired
with model correlation r in {0.9, 0.5}. Compared with the two data-driven SEs.
"""
import sys; sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
import numpy as np, pandas as pd, analyze as A

N = {"R": 33125, "socialNetwork": 8960,
     "challenges-in-representation-learning-facial-expression-recognition-challenge": 7178,
     "challenges-in-representation-learning-the-black-box-learning-challenge": 10000,
     "accelerometer-biometric-competition": 90000, "stumbleupon": 3171,
     "decoding-the-human-brain": 4058}


def hanley(a, n):
    n1 = n0 = n / 2; q1 = a / (2 - a); q2 = 2 * a * a / (1 + a)
    return np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))


comps, t = A.load()
s = pd.read_parquet("data/submissions_final.parquet")[["Id", "PublicScoreFullPrecision"]].rename(
    columns={"Id": "PrivateLeaderboardSubmissionId", "PublicScoreFullPrecision": "pubF"})
t = t.merge(s, on="PrivateLeaderboardSubmissionId", how="left")
rows = []
for slug, n in N.items():
    c = comps[comps.Slug == slug].iloc[0]
    g = t[t.CompetitionId == c.Id].dropna(subset=["PrivateLeaderboardRank", "priv"]).sort_values("PrivateLeaderboardRank")
    p = c.LeaderboardPercentage / 100; npriv = n * (1 - p)
    med, cut = g[g.Medal.notna()], g[g.Medal.isna()].iloc[0]
    gap = (med.priv - cut.priv).abs()
    m = len(med); band = g[g.PrivateLeaderboardRank <= 3 * m]
    se_early = np.sqrt(2) * (band.pub0 - band.priv0).std() * np.sqrt(p)
    se_final = np.sqrt(2) * (band.pubF - band.priv).std() * np.sqrt(p)
    metric = c.EvaluationAlgorithmAbbreviation
    if "AUC" in metric:
        base = hanley(med.priv.median(), npriv)
        lo, hi = np.sqrt(2 * 0.1) * base, np.sqrt(2 * 0.5) * base
        se_lo = se_hi = None
        luck_lo, luck_hi = (gap < 1.96 * lo).mean(), (gap < 1.96 * hi).mean()
    elif "Accuracy" in metric or "Categorization" in metric:
        err = 1 - med.priv.values; e_cut = 1 - cut.priv
        lo_each = np.sqrt(gap.values / npriv); hi_each = np.sqrt((err + e_cut) / npriv)
        lo, hi = np.median(lo_each), np.median(hi_each)
        luck_lo, luck_hi = (gap.values < 1.96 * lo_each).mean(), (gap.values < 1.96 * hi_each).mean()
    else:
        continue
    rows.append(dict(slug=slug[:40], metric=metric, n_test=n, p=p, medals=m,
                     se_analytic_lo=lo, se_analytic_hi=hi, se_final_sub=se_final, se_earliest=se_early,
                     luck_analytic_lo=round(luck_lo, 2), luck_analytic_hi=round(luck_hi, 2)))
r = pd.DataFrame(rows)
r["final_in_range"] = r.se_final_sub.between(r.se_analytic_lo * 0.8, r.se_analytic_hi * 1.2)
r["earliest_in_range"] = r.se_earliest.between(r.se_analytic_lo * 0.8, r.se_analytic_hi * 1.2)
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.4g}".format)
print(r.to_string(index=False))
r.to_csv("results/analytic_check.csv", index=False)
