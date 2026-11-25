"""The project's one price reader, and the one repair applied to a price file.

Both pipelines read FNSPID price files through ``load_fnspid_prices``. The
files are committed byte for byte (see ``data/raw/FNSPID_PRICES.md``) and are
never edited. Nothing here downloads anything.

THE REPAIR (P4, PHI-174; Phil's decision of 25 Nov 2026)
--------------------------------------------------------
FNSPID's IBM file joins two downloads on 2020-04-02. After IBM spun off
Kyndryl in November 2021, price providers restated IBM's earlier history:
prices divided by 1.046 and volume multiplied by 1.046. The rows from
2020-04-02 on were downloaded after that and are restated. The rows before
it were downloaded earlier and are not, so they sit 4.6% too high in price
and 4.4% too low in volume. The join hides a real +4.6% move on 2020-04-02.

``repair_price_seam`` puts the earlier rows on the later rows' scale. Its
date, factor and columns come from ``configs/config.yaml``. It applies only
to the exact file whose SHA-256 the config names, and refuses any other, so
a file that has already been corrected can never be "repaired" twice.
"""
import hashlib

import pandas as pd

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def sha256_file(path):
    """SHA-256 of a file's bytes, as a hex string."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fnspid_prices(price_file) -> pd.DataFrame:
    """Read one FNSPID price file: ``Date, Open, High, Low, Close, Volume``.

    FNSPID's files list the newest row first, use lower-case names, and vary
    in column order, so columns are read by name and rows are sorted oldest
    first. ``adj close`` is not used: it has a seam in 2020 (see
    ``data/README.md``).
    """
    raw = pd.read_csv(price_file)
    raw.columns = [str(name).strip().lower() for name in raw.columns]
    missing = [c for c in ["date", "open", "high", "low", "close", "volume"]
               if c not in raw.columns]
    if missing:
        raise ValueError(f"{price_file}: missing price column(s) {missing}")

    prices = pd.DataFrame({
        "Date": pd.to_datetime(raw["date"]),
        "Open": raw["open"].astype("float64"),
        "High": raw["high"].astype("float64"),
        "Low": raw["low"].astype("float64"),
        "Close": raw["close"].astype("float64"),
        "Volume": raw["volume"].astype("float64"),
    })
    prices = prices.sort_values("Date").reset_index(drop=True)
    if prices["Date"].duplicated().any():
        raise ValueError(f"{price_file}: a date appears more than once")
    return prices


def repair_price_seam(prices, price_file, repair):
    """Return ``prices`` with the rows before a seam put on the later scale.

    ``prices`` is what ``load_fnspid_prices`` returned for ``price_file``.
    ``repair`` is the config's ``price_repair`` block, or ``None`` for no
    repair:

        file_sha256   the only file this repair may be applied to
        before_date   rows dated before this are rescaled
        factor        the size of the step (IBM: 1.046)
        divide        columns divided by the factor (the prices)
        multiply      columns multiplied by it (the volume)

    Neither the input table nor the file is changed. A file whose SHA-256
    differs from ``file_sha256`` is refused with a ``ValueError``.
    """
    if not repair:
        return prices

    factor = repair["factor"]
    divide, multiply = list(repair["divide"]), list(repair["multiply"])
    if not isinstance(factor, (int, float)) or factor <= 0:
        raise ValueError(f"price_repair: factor must be above 0, got {factor!r}")
    unknown = [c for c in divide + multiply if c not in PRICE_COLUMNS]
    if unknown:
        raise ValueError(f"price_repair: unknown column(s) {unknown}")
    both = sorted(set(divide) & set(multiply))
    if both:
        raise ValueError(
            f"price_repair: column(s) {both} are listed to divide AND to multiply")

    actual = sha256_file(price_file)
    if actual != repair["file_sha256"]:
        raise ValueError(
            f"price_repair refused for {price_file}: its SHA-256 is "
            f"{actual[:16]}..., but the repair in configs/config.yaml is for the "
            f"file with SHA-256 {str(repair['file_sha256'])[:16]}.... The repair "
            "is only ever applied to that exact file. If the price file was "
            "replaced on purpose, check it for the seam and update or remove "
            "price_repair.")

    repaired = prices.copy()
    early = repaired["Date"] < pd.Timestamp(repair["before_date"])
    repaired.loc[early, divide] = repaired.loc[early, divide] / factor
    repaired.loc[early, multiply] = repaired.loc[early, multiply] * factor
    return repaired
