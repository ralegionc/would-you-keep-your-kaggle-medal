"""Figures for Round 2: Wall of Medals (range over six estimators, L-MAD dot) and the
real-data flip validation. Writes figures/*.png and docs/data.json for the interactive page."""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
EST = ["F", "F-MAD", "L", "L-MAD", "E", "E-MAD"]
BG, INK, MUTE, HUE, GRID = "#0f1115", "#e8e6e1", "#8a8f98", "#f2b544", "#262a33"


def style(ax):
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0, colors=MUTE)


def wall(df):
    fig, ax = plt.subplots(figsize=(16, 6.5), facecolor=BG); style(ax)
    x = np.arange(len(df))
    ax.vlines(x, df.lo * 100, df.hi * 100, color=HUE, alpha=0.45, lw=2)
    ax.scatter(x, df["L-MAD"] * 100, s=10, color=HUE, zorder=3)
    m = df["L-MAD"].median() * 100
    ax.hlines(m, -3, len(df), color=MUTE, lw=1, ls=(0, (4, 4)))
    ax.text(len(df) + 2, m, f"median {m:.0f}%", color=INK, va="center", fontsize=10)
    yrs = df.year
    ticks = [yrs[yrs == y].index[0] for y in sorted(yrs.unique()) if y % 2 == 0]
    ax.set_xticks(ticks, [str(yrs[i]) for i in ticks])
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylim(-2, 102); ax.set_xlim(-3, len(df) + 45)
    fig.text(0.04, 0.95, "The Wall of Medals", color=INK, fontsize=20, weight="bold")
    fig.text(0.04, 0.905, f"{len(df)} Kaggle competitions. Share of medal places whose lead over the first "
             "non-medal team sits inside public-to-private disagreement.", color=MUTE, fontsize=11)
    fig.text(0.04, 0.875, "Dot: chosen estimator (latest unselected submission, robust spread). "
             "Line: range over six estimators.", color=MUTE, fontsize=11)
    fig.text(0.04, 0.02, "Data: Meta Kaggle. Disagreement includes sampling noise, grouped rows and split shift.",
             color=MUTE, fontsize=9)
    plt.subplots_adjust(left=0.04, right=0.99, top=0.84, bottom=0.08)
    fig.savefig(ROOT / "figures" / "wall_of_medals.png", dpi=160, facecolor=BG); plt.close(fig)


def flips():
    v = json.load(open(R / "flip_validation.json"))["L-MAD"]["by_gap_over_se"]
    labels = ["< 0.5", "0.5 to 1", "1 to 2", "2 to 4", "> 4"]
    rate = [x[0] * 100 for x in v.values()]; n = [x[1] for x in v.values()]
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=BG); style(ax)
    ax.bar(range(5), rate, width=0.6, color=HUE)
    for i, (r, k) in enumerate(zip(rate, n)):
        ax.text(i, r + 1.5, f"{r:.0f}%", color=INK, ha="center", fontsize=12, weight="bold")
        ax.text(i, -6, f"n = {k}", color=MUTE, ha="center", fontsize=9)
    ax.axhline(50, color=MUTE, lw=1, ls=(0, (4, 4)))
    ax.text(4.45, 51.5, "coin toss", color=MUTE, ha="right", fontsize=9)
    ax.set_xticks(range(5), labels); ax.set_ylim(-9, 62)
    ax.set_yticks([0, 25, 50], ["0%", "25%", "50%"])
    ax.set_xlabel("Winner's private lead over second place, in units of estimated noise", color=MUTE)
    fig.text(0.07, 0.93, "When the method says 'tied', the top two really do swap", color=INK, fontsize=15, weight="bold")
    fig.text(0.07, 0.885, "Share of competitions where first and second were in the other order on the public board",
             color=MUTE, fontsize=10)
    plt.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.14)
    fig.savefig(ROOT / "figures" / "flip_validation.png", dpi=160, facecolor=BG); plt.close(fig)


def main():
    (ROOT / "figures").mkdir(exist_ok=True); (ROOT / "docs").mkdir(exist_ok=True)
    base = pd.read_csv(R / "round2_L-MAD.csv")
    for e in EST:
        base = base.merge(pd.read_csv(R / f"round2_{e}.csv")[["Id", "share"]].rename(columns={"share": e}), on="Id", how="left")
    base["lo"], base["hi"] = base[EST].min(axis=1), base[EST].max(axis=1)
    dl = pd.read_parquet(ROOT / "data" / "competitions.parquet").set_index("Id").DeadlineDate
    base["deadline"] = pd.to_datetime(base.Id.map(dl))
    base = base.sort_values("deadline").reset_index(drop=True)
    wall(base); flips()
    rec = base[["slug", "title", "year", "metric", "segment", "n_medals", "usd", "winner_tied",
                "winner_gap_over_se", "L-MAD", "lo", "hi"]].rename(columns={"L-MAD": "share"})
    rec = rec.replace({np.nan: None}).round(3)
    json.dump(rec.to_dict("records"), open(ROOT / "docs" / "data.json", "w"))
    print(len(rec), "competitions written")


def page():
    data = open(ROOT / "docs" / "data.json").read()
    html = open(ROOT / "src" / "page_template.html", encoding="utf-8").read().replace("__DATA__", data)
    open(ROOT / "docs" / "index.html", "w", encoding="utf-8").write(html)


if __name__ == "__main__":
    main()
    page()
