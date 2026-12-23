"""Latest scored submission per team that is neither its final private-leaderboard submission
nor any other submission the team selected (selection uses the public score).

Teams with no other scored submission fall back to the final one (as in sim_k1b).
Writes data/latest_unselected.parquet with columns TeamId, pubL, privL, fallback.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    teams = pd.read_parquet(ROOT / "data" / "teams.parquet")
    medal_comps = set(teams.loc[teams.Medal.notna(), "CompetitionId"])
    t = teams[teams.CompetitionId.isin(medal_comps)]
    final_id = dict(zip(t.Id, t.PrivateLeaderboardSubmissionId))
    keep = set(t.Id)
    cols = ["Id", "TeamId", "IsAfterDeadline", "IsSelected", "PublicScoreFullPrecision", "PrivateScoreFullPrecision"]
    best = None
    for chunk in pd.read_csv(ROOT / "data" / "raw" / "Submissions.csv", usecols=cols,
                             chunksize=2_000_000, low_memory=False):
        c = chunk[chunk.TeamId.isin(keep) & (chunk.IsAfterDeadline.astype(str) != "True")
                  & chunk.PublicScoreFullPrecision.notna() & chunk.PrivateScoreFullPrecision.notna()]
        c = c[(c.Id != c.TeamId.map(final_id)) & (c.IsSelected.astype(str) != "True")]
        c = c.sort_values("Id").drop_duplicates("TeamId", keep="last")
        best = c if best is None else pd.concat([best, c]).sort_values("Id").drop_duplicates("TeamId", keep="last")
    best = best.rename(columns={"PublicScoreFullPrecision": "pubL", "PrivateScoreFullPrecision": "privL"})
    best["fallback"] = False
    best[["TeamId", "pubL", "privL", "fallback"]].to_parquet(ROOT / "data" / "latest_unselected.parquet")
    print(len(best), "teams with a non-final scored submission")


if __name__ == "__main__":
    main()
