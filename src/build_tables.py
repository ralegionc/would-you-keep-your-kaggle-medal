"""Shrink the raw Meta Kaggle CSVs to parquet tables with only the columns the study needs.

Reads data/raw/*.csv, writes data/*.parquet. Submissions are kept only for each
team's final scored entries (IsSelected or leaderboard submissions) to save space.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data"

COMP_COLS = ["Id", "Slug", "Title", "HostSegmentTitle", "EnabledDate", "DeadlineDate",
             "HasLeaderboard", "LeaderboardPercentage", "ScoreTruncationNumDecimals",
             "EvaluationAlgorithmAbbreviation", "EvaluationAlgorithmName",
             "EvaluationAlgorithmIsMax", "MaxDailySubmissions", "NumScoredSubmissions",
             "RewardType", "RewardQuantity", "CanQualifyTiers", "TotalTeams",
             "TotalCompetitors", "TotalSubmissions"]
TEAM_COLS = ["Id", "CompetitionId", "IsBenchmark", "Medal", "PublicLeaderboardSubmissionId",
             "PrivateLeaderboardSubmissionId", "PublicLeaderboardRank", "PrivateLeaderboardRank"]
SUB_COLS = ["Id", "TeamId", "SubmissionDate", "IsAfterDeadline", "IsSelected",
            "PublicScoreFullPrecision", "PrivateScoreFullPrecision"]


def main():
    comps = pd.read_csv(RAW / "Competitions.csv", usecols=lambda c: c in COMP_COLS)
    comps.to_parquet(OUT / "competitions.parquet")
    teams = pd.read_csv(RAW / "Teams.csv", usecols=TEAM_COLS)
    teams.to_parquet(OUT / "teams.parquet")
    keep = set(teams["PrivateLeaderboardSubmissionId"].dropna().astype("int64")) | \
        set(teams["PublicLeaderboardSubmissionId"].dropna().astype("int64"))
    parts = []
    for chunk in pd.read_csv(RAW / "Submissions.csv", usecols=SUB_COLS, chunksize=2_000_000):
        sel = chunk[(chunk["IsSelected"].astype(str) == "True") | chunk["Id"].isin(keep)]
        sel = sel[sel["IsAfterDeadline"].astype(str) != "True"]
        parts.append(sel)
    subs = pd.concat(parts, ignore_index=True)
    subs.to_parquet(OUT / "submissions_final.parquet")
    print(len(comps), "competitions;", len(teams), "teams;", len(subs), "final submissions")


if __name__ == "__main__":
    main()
