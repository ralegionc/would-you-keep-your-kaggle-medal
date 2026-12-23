"""Fetches prediction files (csv outputs) of public notebooks for one competition, one polite
request at a time. Usage: python src/fetch_predictions.py <competition-slug> [max notebooks]."""
from pathlib import Path
import sys
from kaggle.api.kaggle_api_extended import KaggleApi
from file_sizes import polite

ROOT = Path(__file__).resolve().parents[1]


def main(slug, limit=300):
    api = KaggleApi(); api.authenticate(); refs = []
    for page in range(1, 1 + -(-limit // 100)):
        got = polite(lambda: api.kernels_list(competition=slug, page=page, page_size=100, sort_by="voteCount")) or []
        refs += [k.ref for k in got]
        if len(got) < 100:
            break
    out = ROOT / "data" / "real" / slug; out.mkdir(parents=True, exist_ok=True); n = 0; errs = {}
    for i, ref in enumerate(dict.fromkeys(refs)):
        dest = out / ref.replace("/", "__"); mark = out / (ref.replace("/", "__") + ".done")
        if mark.exists():
            continue
        try:
            dest.mkdir(exist_ok=True)
            polite(lambda: api.kernels_output(ref, str(dest), file_pattern=r"(?i).*\.csv(\.gz|\.zip)?$", quiet=True), 2.5)
            n += any(".csv" in f.name for f in dest.rglob("*")); mark.touch()
        except Exception as e:
            if "429" in str(e):
                print("still rate limited at", ref); break
            errs[str(e)[:70]] = errs.get(str(e)[:70], 0) + 1; mark.touch()
        if i % 20 == 0:
            print(i, ref, n, flush=True)
    print(len(refs), "notebooks;", n, "new with csv;", errs)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300)
