"""Lists file names and sizes for each competition (no files are downloaded), one polite request
at a time. Resumes from results/file_sizes.csv. Used as a stand-in for test-set size in Round 4."""
from pathlib import Path
import time
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "file_sizes.csv"


def polite(call, pause=1.5, tries=6):
    """Run one API call; wait and retry only when rate limited."""
    for i in range(tries):
        time.sleep(pause)
        try:
            return call()
        except Exception as e:
            if "429" not in str(e) or i == tries - 1:
                raise
            time.sleep(60 * (i + 1))


def main():
    api = KaggleApi(); api.authenticate()
    slugs = pd.read_csv(ROOT / "results" / "luck_by_competition.csv").slug
    rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
    done = {r["slug"] for r in rows}
    for i, slug in enumerate(s for s in slugs if s not in done):
        try:
            files = polite(lambda: api.competition_list_files(slug, page_size=200)).files or []
            rows += [dict(slug=slug, name=f.name, bytes=f.total_bytes, error="") for f in files] or \
                    [dict(slug=slug, name="", bytes=0, error="no files")]
        except Exception as e:
            if "429" in str(e):
                print("still rate limited at", slug); break
            rows.append(dict(slug=slug, name="", bytes=0, error=str(e)[:60]))
        if i % 25 == 0:
            pd.DataFrame(rows).to_csv(OUT, index=False); print(i, slug, flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT, index=False)
    print(d.slug.nunique(), "competitions;", (d.error.fillna("") != "").sum(), "errors")


if __name__ == "__main__":
    main()
