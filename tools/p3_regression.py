"""P3's recording tool. It no longer runs: use ``tools/p4_regression.py``.

P3 (PHI-173) measured the forecaster on a cached yfinance price file,
``data/raw/data_cache/IBM_2020-01-01_2023-12-31.csv``, and wrote

    docs/analysis/p3-regression-as-found.json   (at commit 309a8cb)
    docs/analysis/p3-regression-honest.json     (at commit 8ea8091)

Those two records stay exactly as measured. Since P4 (PHI-174) the forecaster
reads the committed FNSPID price file instead, so running this tool today
would overwrite P3's honest record with numbers from different prices. It
therefore refuses to run.

To reproduce a P3 record, check out its commit (it needs the cached file,
which is not in the repo) and run this tool there. To measure the forecaster
as it is now:

    ./.venv/Scripts/python tools/p4_regression.py --label honest

``tools/p3_report.py`` still rebuilds P3's report from the two records; it
trains nothing. ``tools/p3_regression.yaml`` is kept because that report
reads its output paths.
"""
import sys


def main():
    raise SystemExit(
        "STOP: tools/p3_regression.py no longer runs. P3's records were measured "
        "on a cached yfinance file and stay as they are (commits 309a8cb and "
        "8ea8091). Use tools/p4_regression.py. Nothing written.")


if __name__ == "__main__":
    sys.exit(main())
