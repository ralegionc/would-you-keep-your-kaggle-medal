"""Round 4D, exploratory: the noise formula tested on files where every row's answer is known.
Usage: python src/real_files_check.py. Also keeps only the usable prediction files' scores."""
from itertools import combinations
import json, warnings
import numpy as np, pandas as pd
import real_files as F
import round2 as R

warnings.simplefilter("ignore")
full = pd.read_csv(F.ROOT / "data" / "real" / "answers" / "solution.csv")
sol, preds = F.load(); P = pd.DataFrame(preds, index=sol.index).T.drop_duplicates().T
usage = full.Usage.value_counts()
p_all, p_scored = usage["Public"] / len(full), usage["Public"] / (usage["Public"] + usage["Private"])
err = (P.values - sol.relevance.values[:, None]) ** 2
pub, prv = (sol.Usage == "Public").values, (sol.Usage == "Private").values
good = np.argsort(np.sqrt(err[prv].mean(0)))[:P.shape[1] // 2 + P.shape[1] % 2]


def true_se(cols, mask):
    r = np.sqrt(err[mask].mean(0)); z = err[mask] / (2 * r)
    return float(np.median([(z[:, i] - z[:, j]).std(ddof=1) for i, j in combinations(cols, 2)]) / np.sqrt(mask.sum()))


def formula(cols, a, b):
    d = np.sqrt(err[a][:, cols].mean(0)) - np.sqrt(err[b][:, cols].mean(0)); p = a.sum() / (a.sum() + b.sum())
    return R.spread(d, True) * np.sqrt(2 * p), R.spread(d, False) * np.sqrt(2 * p)


rng = np.random.default_rng(5); ratios = []
for _ in range(200):                                             # many random splits of the same size
    a = np.zeros(len(sol), bool); a[rng.choice(len(sol), pub.sum(), replace=False)] = True
    ratios.append(formula(good, a, ~a))
t = true_se(good, prv); q = np.array(ratios) / t
board = F.board_noise()
out = dict(rows={k: int(v) for k, v in usage.items()}, public_share_of_all_rows=round(p_all, 3), public_share_of_scored_rows=round(p_scored, 3),
           true_se=t, formula_on_real_split_over_true=[round(x / t, 3) for x in formula(good, pub, prv)],
           formula_on_random_splits_over_true=dict(mad_median=round(np.median(q[:, 0]), 3), sd_median=round(np.median(q[:, 1]), 3),
                                                   mad_range=np.quantile(q[:, 0], [.025, .975]).round(3).tolist()),
           board_over_true=round(board / t, 3), board_over_true_with_scored_share=round(board * np.sqrt(p_scored / 0.2) / t, 3),
           best_file_rmse=round(float(np.sqrt(err[prv].mean(0)).min()), 4))
json.dump(out, open(F.ROOT / "results" / "round4_real_files_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
pd.DataFrame(dict(public_rmse=np.sqrt(err[pub].mean(0)), private_rmse=np.sqrt(err[prv].mean(0)), kept=np.isin(np.arange(P.shape[1]), good))).round(6).to_csv(
    F.ROOT / "results" / "round4_real_file_scores.csv", index=False)
json.dump(list(P.columns), open(F.ROOT / "data" / "real" / "usable.json", "w"))
