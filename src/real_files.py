"""Round 4D: noise from real prediction files against noise inferred from the leaderboard alone.
Home Depot (RMSE), whose answers and public/private split were released. Usage: python src/real_files.py"""
from itertools import combinations
from pathlib import Path
import json, sys, warnings
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import round2 as R

ROOT = Path(__file__).resolve().parents[1]
SLUG = "home-depot-product-search-relevance"


def load():
    sol = pd.read_csv(ROOT / "data" / "real" / "answers" / "solution.csv").set_index("id")
    sol = sol[sol.Usage != "Ignored"]; preds = {}
    for f in (ROOT / "data" / "real" / SLUG).rglob("*.csv*"):
        try:
            d = pd.read_csv(f); d.columns = [str(c).strip().lower() for c in d.columns]
            if not {"id", "relevance"} <= set(d.columns) or d.id.duplicated().any():
                continue
            v = pd.to_numeric(d.set_index("id").relevance, errors="coerce").reindex(sol.index)
        except Exception:
            continue
        if v.notna().all() and np.isfinite(v).all() and v.std() > 0:
            preds[f"{f.parent.name}/{f.name}"] = v.values
    return sol, preds


def board_noise():
    """Round 3 noise on a private gap: L-MAD spread over private ranks 1 to 3M, times sqrt(2p)."""
    comps, t = R.load(); c = comps[comps.Slug == SLUG].iloc[0]; g = t[t.CompetitionId == c.Id]
    near = g.PrivateLeaderboardRank <= 3 * g.Medal.notna().sum()
    return R.spread(R.differences(g, "L-MAD")[near], True) * np.sqrt(2 * c.LeaderboardPercentage / 100)


def main():
    warnings.simplefilter("ignore")
    sol, preds = load(); P = pd.DataFrame(preds, index=sol.index).T.drop_duplicates().T
    pub, prv = (sol.Usage == "Public").values, (sol.Usage == "Private").values
    err = (P.values - sol.relevance.values[:, None]) ** 2
    pr, pu = np.sqrt(err[prv].mean(0)), np.sqrt(err[pub].mean(0))
    good = np.flatnonzero(pr <= np.median(pr)); n, ses, infl = prv.sum(), [], []
    for i, j in combinations(good, 2):
        g = err[prv, i] / (2 * pr[i]) - err[prv, j] / (2 * pr[j])       # per-row influence on the RMSE gap
        ses.append(g.std(ddof=1) / np.sqrt(n))
    board = board_noise()
    out = dict(files=P.shape[1], used=len(good), testable=len(good) >= 8, rows_public=int(pub.sum()), rows_private=int(n),
               best_private_rmse=round(float(pr.min()), 5), median_true_se=float(np.median(ses)) if ses else None,
               true_se_quartiles=np.quantile(ses, [.25, .75]).tolist() if ses else None, board_se=float(board))
    if ses:
        out["ratio_board_over_true"] = round(board / out["median_true_se"], 3)
        out["passed"] = bool(out["testable"] and 1 / 1.5 <= out["ratio_board_over_true"] <= 1.5)
    json.dump(out, open(ROOT / "results" / "round4_real_files.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
