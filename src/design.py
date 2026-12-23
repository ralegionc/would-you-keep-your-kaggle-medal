"""Round 4B: what makes a competition fragile, using facts fixed before launch.
Usage: python src/design.py (needs results/file_sizes.csv)."""
from pathlib import Path
import json
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THRESH, CONT = r"Accuracy|FScore|MAP|Kappa", r"RMSE|RMSLE|MAE|LogLoss|MulticlassLoss|AUC|^MSE"


def features():
    s = json.load(open(ROOT / "results" / "round3_summary.json"))
    r = pd.read_csv(ROOT / "results" / "round3.csv"); r = r[r.est == s["chosen"]][["Id", "fresh"]]
    raw = pd.read_csv(ROOT / "data" / "raw" / "Competitions.csv",
                      usecols=["Id", "Slug", "HostSegmentTitle", "DeadlineDate", "LeaderboardPercentage", "OnlyAllowKernelSubmissions",
                               "MaxDailySubmissions", "MaxTeamSize", "RewardType", "RewardQuantity", "EvaluationAlgorithmAbbreviation"])
    c = r.merge(raw, on="Id")
    f = pd.read_csv(ROOT / "results" / "file_sizes.csv")
    f = f[f.name.fillna("").str.contains(r"sample.*sub|sub.*sample", case=False) & (f.bytes > 0)]
    f = f.sort_values("bytes").drop_duplicates("slug", keep="last").set_index("slug")
    size = c.Slug.map(f.bytes); zipped = c.Slug.map(f.name.str.contains(r"\.(?:zip|gz|7z|rar)$", case=False))
    m = c.EvaluationAlgorithmAbbreviation.fillna("")
    logsize = np.log10(size)
    X = pd.DataFrame(dict(
        public_share=c.LeaderboardPercentage / 100,
        threshold_metric=m.str.contains(THRESH), continuous_metric=m.str.contains(CONT) & ~m.str.contains(THRESH),
        log_prize=np.log10(1 + c.RewardQuantity.where(c.RewardType == "USD", 0).fillna(0)),
        notebook_only=c.OnlyAllowKernelSubmissions.astype(str) == "True",
        log_daily_limit=np.log10(1 + c.MaxDailySubmissions.fillna(5)), log_team_limit=np.log10(1 + c.MaxTeamSize.fillna(5)),
        featured=c.HostSegmentTitle == "Featured", year=pd.to_datetime(c.DeadlineDate).dt.year,
        log_file_size=logsize.fillna(logsize.median()), file_missing=size.isna(), file_zipped=zipped.fillna(False).astype(bool))).astype(float)
    return c.Id.values, X, c.fresh.values, size.notna().values


def ridge(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 0, sd, 1); Z = (X - mu) / sd
    b = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return b, lambda N: y.mean() + ((N - mu) / sd) @ b


def main():
    ids, X, y, has = features(); V = X.values; even = ids % 2 == 0
    _, pred = ridge(V[even], y[even]); e = y[~even]
    r2 = 1 - ((e - pred(V[~even])) ** 2).sum() / ((e - y[even].mean()) ** 2).sum()
    rng = np.random.default_rng(44)

    def boot(rows):
        idx = np.flatnonzero(rows)
        return np.array([ridge(V[i], y[i])[0] for i in (rng.choice(idx, len(idx)) for _ in range(2000))])
    full, ci = ridge(V, y)[0], np.quantile(boot(np.ones(len(y), bool)), [0.025, 0.975], axis=0)
    b2, ci2 = ridge(V[has], y[has])[0], np.quantile(boot(has), [0.025, 0.975], axis=0)
    k = list(X).index("log_file_size")
    out = dict(n=len(y), n_with_file=int(has.sum()), B1=dict(held_out_r2=round(float(r2), 3), passed=bool(r2 > 0.10)),
               B2=dict(coef_per_sd=round(b2[k], 4), ci=ci2[:, k].round(4).tolist(), passed=bool(ci2[1, k] < 0)),
               effects_per_sd={n: [round(full[i], 3), *ci[:, i].round(3).tolist()] for i, n in enumerate(X)})
    json.dump(out, open(ROOT / "results" / "round4_design.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
