"""Round 4A, exploratory: does the result survive comparing only people who met in the same next
competition, with their earlier record held fixed? Usage: python src/persistence_check.py"""
import json
import numpy as np, pandas as pd
import persistence as P

x, comps = P.load()
s = json.load(open(P.ROOT / "results" / "round3_summary.json"))
r3 = pd.read_csv(P.ROOT / "results" / "round3.csv"); r3 = r3[r3.est == s["chosen"]].set_index("Id").fresh
x["next_comp"] = x.groupby("UserId").CompetitionId.shift(-1)
x["prior_n"] = x.groupby("UserId").cumcount()
x["prior_beat"] = ((x.groupby("UserId").beat.cumsum() - x.beat) / x.prior_n.clip(lower=1)).where(x.prior_n > 0, 0.5)
x = x[x.CompetitionId.isin(r3.index) & x.next_medal.notna() & (x.PrivateLeaderboardRank <= 2 * x.M)].copy()
f = x.CompetitionId.map(r3); x["F"] = f - f.mean()
X = pd.DataFrame(dict(medal=x.medal, F=x.F, medal_x_F=x.medal * x.F, prior=x.prior_beat, log_n=np.log1p(x.prior_n), new=(x.prior_n == 0).astype(float)))
key = x.next_comp.values
Xd = (X - X.groupby(key).transform("mean")).values; y = (x.next_medal - x.next_medal.groupby(key).transform("mean")).values
inv = np.linalg.pinv(Xd.T @ Xd); b = inv @ Xd.T @ y; e = y - Xd @ b
sc = pd.DataFrame(Xd * e[:, None]).groupby(x.CompetitionId.values).sum().values      # cluster by competition
se = np.sqrt(np.diag(inv @ sc.T @ sc @ inv))
out = dict(n=len(x), focal_comps=int(x.CompetitionId.nunique()), terms={k: [round(float(v), 4), round(float(w), 4)] for k, v, w in zip(X, b, se)})
json.dump(out, open(P.ROOT / "results" / "round4_persistence_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
