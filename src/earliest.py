"""Earliest scored submission per team (Deviation 1 estimator input).

Reads data/raw/Submissions.csv in chunks, keeps submissions made before the deadline
with both public and private scores, and for each team keeps the one with the
smallest Id (Ids increase with time; SubmissionDate has no time of day).
Only teams in medal competitions are kept. Writes data/earliest.parquet.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    teams = pd.read_parquet(ROOT / "data" / "teams.parquet")
    medal_comps = set(teams.loc[teams.Medal.notna(), "CompetitionId"])
    keep_teams = set(teams.loc[teams.CompetitionId.isin(medal_comps), "Id"])
    cols = ["Id", "TeamId", "IsAfterDeadline", "PublicScoreFullPrecision", "PrivateScoreFullPrecision"]
    best = None
    for chunk in pd.read_csv(ROOT / "data" / "raw" / "Submissions.csv", usecols=cols,
                             chunksize=2_000_000, low_memory=False):
        c = chunk[chunk.TeamId.isin(keep_teams)
                  & (chunk.IsAfterDeadline.astype(str) != "True")
                  & chunk.PublicScoreFullPrecision.notna()
                  & chunk.PrivateScoreFullPrecision.notna()]
        c = c.sort_values("Id").drop_duplicates("TeamId")
        best = c if best is None else pd.concat([best, c]).sort_values("Id").drop_duplicates("TeamId")
    best = best.rename(columns={"Id": "EarliestId", "PublicScoreFullPrecision": "pub0",
                                "PrivateScoreFullPrecision": "priv0"})
    best[["TeamId", "EarliestId", "pub0", "priv0"]].to_parquet(ROOT / "data" / "earliest.parquet")
    print(len(best), "teams with an earliest scored submission")


if __name__ == "__main__":
    main()
