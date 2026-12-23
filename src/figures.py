"""Figures: Wall of Medals and held-out test (Round 3), top-two flip check (Round 2). Writes figures/*.png and docs/data.json for the interactive page."""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
BG, INK, MUTE, HUE, GRID = "#0f1115", "#e8e6e1", "#8a8f98", "#f2b544", "#262a33"


def style(ax):
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0, colors=MUTE)


def wall(df):
    df = df.sort_values("fresh", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(16, 6.5), facecolor=BG); style(ax)
    x = np.arange(len(df))
    ax.bar(x, df.fresh * 100, width=0.72, color=HUE, alpha=0.75)
    ax.scatter(x, df.observed * 100, s=12, color=INK, zorder=3, linewidths=0)
    mean = df.fresh.mean() * 100
    ax.axhline(mean, color=MUTE, lw=1, ls=(0, (4, 4)))
    ax.text(len(df) - 1, mean + 1.5, f"average {mean:.0f}%", color=INK, ha="right", fontsize=11)
    ax.set_xticks([]); ax.set_xlim(-2, len(df) + 1); ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    fig.text(0.04, 0.94, "The Wall of Medals", color=INK, fontsize=20, weight="bold")
    fig.text(0.04, 0.895, f"{len(df)} Kaggle competitions, most fragile first. Gold bar: share of medal places predicted to change "
             "hands if the private board were scored on fresh data.", color=MUTE, fontsize=11)
    fig.text(0.04, 0.862, "White dot: share that really was different on the public board.", color=MUTE, fontsize=11)
    fig.text(0.04, 0.02, "Data: Meta Kaggle. Changes include sampling noise, grouped rows and split shift.", color=MUTE, fontsize=9)
    plt.subplots_adjust(left=0.04, right=0.99, top=0.83, bottom=0.07)
    fig.savefig(ROOT / "figures" / "wall_of_medals.png", dpi=160, facecolor=BG); plt.close(fig)


def heldout(d, summ):
    d = d[(d.est == summ["chosen"]) & (d.Id % 2 == 1)]
    h = summ["held_out"]
    fig, ax = plt.subplots(figsize=(7.5, 7.5), facecolor=BG); style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.plot([0, 100], [0, 100], color=MUTE, lw=1, ls=(0, (4, 4)))
    ax.scatter(d.pred_public * 100, d.observed * 100, s=34, color=HUE, alpha=0.7, edgecolors=BG, linewidths=0.8)
    ax.text(99, 88, "perfect\nprediction", color=MUTE, ha="right", va="top", fontsize=9)
    t = [0, 25, 50, 75, 100]
    ax.set_xticks(t, [f"{v}%" for v in t]); ax.set_yticks(t, [f"{v}%" for v in t])
    ax.set_xlim(-2, 102); ax.set_ylim(-2, 102)
    ax.set_xlabel("Predicted share of medal places that change", color=MUTE)
    ax.set_ylabel("Observed on the public board", color=MUTE)
    fig.text(0.11, 0.945, "The prediction holds on unseen competitions", color=INK, fontsize=15, weight="bold")
    fig.text(0.11, 0.91, f"{h['n']} held-out competitions. Average predicted {h['predicted']:.0%}, observed {h['observed']:.0%}.",
             color=MUTE, fontsize=10)
    plt.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.09)
    fig.savefig(ROOT / "figures" / "heldout_turnover.png", dpi=160, facecolor=BG); plt.close(fig)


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


def persistence():
    z = json.load(open(R / "round4_persistence.json"))["A2"]["thirds"]
    names = ["Most stable third", "Middle third", "Most fragile third"]
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=BG); style(ax)
    for i, t in enumerate(z):
        for dx, v, col in [(-0.19, t["medal_next"], HUE), (0.19, t["near_miss_next"], "#5d6470")]:
            ax.bar(i + dx, v * 100, width=0.34, color=col)
            ax.text(i + dx, v * 100 + 1, f"{v:.0%}", color=INK, ha="center", fontsize=11)
        ax.text(i, -7.5, f"advantage {t['advantage'] * 100:.1f} points", color=INK, ha="center", fontsize=10)
    ax.set_xticks(range(3), names); ax.tick_params(axis="x", pad=22, labelsize=11)
    ax.set_yticks([0, 20, 40], ["0%", "20%", "40%"]); ax.set_ylim(0, 50); ax.set_xlim(-0.5, 2.5)
    for x, col, lab in [(1.42, HUE, "Medal winners"), (1.97, "#5d6470", "Near misses")]:
        ax.scatter([x], [47.5], s=60, marker="s", color=col); ax.text(x + 0.05, 47.5, lab, color=INK, va="center", fontsize=10)
    fig.text(0.07, 0.93, "A medal from a stable competition says more about you", color=INK, fontsize=15, weight="bold")
    fig.text(0.07, 0.885, "Share who win a medal in their next medal competition", color=MUTE, fontsize=10)
    plt.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.16)
    fig.savefig(ROOT / "figures" / "skill.png", dpi=160, facecolor=BG); plt.close(fig)


def main():
    (ROOT / "figures").mkdir(exist_ok=True); (ROOT / "docs").mkdir(exist_ok=True)
    summ = json.load(open(R / "round3_summary.json"))
    d = pd.read_csv(R / "round3.csv")
    base = pd.read_csv(R / "round2_L-MAD.csv").merge(
        d.loc[d.est == summ["chosen"], ["Id", "observed", "fresh"]], on="Id")
    dl = pd.read_parquet(ROOT / "data" / "competitions.parquet").set_index("Id").DeadlineDate
    base["deadline"] = pd.to_datetime(base.Id.map(dl))
    base = base.sort_values("deadline").reset_index(drop=True)
    wall(base); heldout(d, summ); flips(); persistence()
    rec = base[["slug", "title", "year", "metric", "segment", "n_medals", "usd", "winner_tied",
                "winner_gap_over_se", "fresh", "observed"]].round(3)
    rec = rec.astype(object).where(rec.notna(), None)
    json.dump(rec.to_dict("records"), open(ROOT / "docs" / "data.json", "w"))
    print(len(rec), "competitions; tied", round(base.winner_tied.mean(), 3))


def page():
    data = open(ROOT / "docs" / "data.json").read().replace("</", "<\\/")
    html = open(ROOT / "src" / "page_template.html", encoding="utf-8").read().replace("__DATA__", data)
    open(ROOT / "docs" / "index.html", "w", encoding="utf-8").write(html)


if __name__ == "__main__":
    main()
    page()
