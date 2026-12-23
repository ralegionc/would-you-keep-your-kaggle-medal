"""Real-data validation (no simulation): does the estimator's 'winner tied' call predict
whether the private top two were ordered the other way on the public board?

For each competition: private ranks 1 and 2, their final submissions' public scores.
flipped = public order disagrees with private order. Compare flip rates for tied vs separated.
"""
from pathlib import Path
import sys, json
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A

ROOT = Path(__file__).resolve().parents[1]


def main():
    comps, t = A.load()
    fin = pd.read_parquet(ROOT / "data" / "submissions_final.parquet")[["Id", "PublicScoreFullPrecision"]]
    t = t.merge(fin.rename(columns={"Id": "PrivateLeaderboardSubmissionId", "PublicScoreFullPrecision": "pubF"}),
                on="PrivateLeaderboardSubmissionId", how="left")
    sign = comps.set_index("Id").EvaluationAlgorithmIsMax.astype(str).eq("True").map({True: 1, False: -1})
    flips = {}
    for cid, g in t.dropna(subset=["PrivateLeaderboardRank", "priv", "pubF"]).groupby("CompetitionId"):
        g = g.sort_values("PrivateLeaderboardRank")
        if len(g) < 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        flips[cid] = bool(sign[cid] * (a.pubF - b.pubF) < 0)
    out = {}
    for est in ["F", "F-MAD", "L", "L-MAD", "E", "E-MAD"]:
        r = pd.read_csv(ROOT / "results" / f"round2_{est}.csv")
        r["flipped"] = r.Id.map(flips)
        r = r.dropna(subset=["flipped", "winner_tied"])
        tied, sep = r[r.winner_tied == True].flipped, r[r.winner_tied == False].flipped
        out[est] = dict(n_tied=len(tied), flip_rate_tied=round(tied.mean(), 3),
                        n_separated=len(sep), flip_rate_separated=round(sep.mean(), 3))
        # dose-response: flip rate by winner gap / SE bins
        r["bin"] = pd.cut(r.winner_gap_over_se, [0, 0.5, 1, 2, 4, np.inf], include_lowest=True)
        out[est]["by_gap_over_se"] = {str(k): [round(v.flipped.mean(), 3), len(v)] for k, v in r.groupby("bin", observed=True)}
    json.dump(out, open(ROOT / "results" / "flip_validation.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
