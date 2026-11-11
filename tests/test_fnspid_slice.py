"""Tests for tools/fnspid_slice.py (PHI-171).

They run against a small made-up CSV and a small made-up zip, so they need
neither the 23 GB FNSPID news file nor the network. The fixture contains every
parsing trap we know about:

* an article spanning several lines, with commas and doubled quotes inside
* Cyrillic text in the numeric ``Unnamed: 0`` column (mixed types)
* rows with a title but no article and no summaries
* a row with no stock symbol
* rows with too few and too many fields
* a symbol cell that holds prose instead of a ticker
* a symbol in lower case and one padded with spaces
* a date that cannot be parsed
* a byte sequence that is not valid UTF-8
* a listed ticker that never appears (KO)
* a ticker that is a prefix of another (GOOG / GOOGL)
"""
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(_ROOT / "tools"))

import fnspid_slice as fs  # noqa: E402

HEADER = (
    "Unnamed: 0,Date,Article_title,Stock_symbol,Url,Publisher,Author,Article,"
    "Lsa_summary,Luhn_summary,Textrank_summary,Lexrank_summary"
)
COLUMNS = HEADER.split(",")
TICKERS = ["AAPL", "IBM", "GOOG", "GOOGL", "KO"]

# Each entry is one CSV record exactly as it would sit in the file.
RECORDS = [
    # 1. ordinary, complete row
    '0.0,2023-12-16 23:00:00 UTC,Apple ships,AAPL,https://x/1,Pub,Ann,"Body one.",lsa,luhn,tr,lr',
    # 2. title only: no article, no summaries
    "1.0,2023-12-15 00:00:00 UTC,Apple title only,AAPL,https://x/2,,,,,,,",
    # 3. article over several lines, with a comma and doubled quotes
    '2.0,2019-03-04 13:30:00 UTC,IBM multi,IBM,https://x/3,Pub,,"Line one, with comma.\n'
    'Line ""two"" quoted.\nLine three.",lsa,,,',
    # 4. Cyrillic text in the numeric first column
    "Привет,2010-06-01 00:00:00 UTC,IBM cyrillic index,IBM,https://x/4,,,,,,,",
    # 5. no symbol
    "4.0,2015-01-02 00:00:00 UTC,No symbol here,,https://x/5,,,,,,,",
    # 6. too few fields
    "5.0,2015-01-03 00:00:00 UTC,Too few,AAPL",
    # 7. too many fields
    "6.0,2015-01-04 00:00:00 UTC,Too many,AAPL,https://x/7,,,,,,,,extra,extra2",
    # 8. prose where the symbol should be
    "7.0,2015-01-05 00:00:00 UTC,Bad symbol,this is not a ticker,https://x/8,,,,,,,",
    # 9. lower-case symbol
    "8.0,2016-07-08 00:00:00 UTC,Lower case,aapl,https://x/9,,,,,,,",
    # 10. symbol padded with spaces
    "9.0,2016-07-09 00:00:00 UTC,Padded, IBM ,https://x/10,,,,,,,",
    # 11. unparseable date
    "10.0,not a date,Odd date,IBM,https://x/11,,,,,,,",
    # 12. GOOG must not be swallowed by GOOGL, or the reverse
    "11.0,2013-05-05 00:00:00 UTC,Goog old,GOOG,https://x/12,,,,,,,",
    "12.0,2020-05-05 00:00:00 UTC,Googl new,GOOGL,https://x/13,,,,,,,",
    # 13. a ticker we do not keep, in two years
    "13.0,2011-01-01 00:00:00 UTC,Other,MSFT,https://x/14,,,,,,,",
    "14.0,2012-01-01 00:00:00 UTC,Other,MSFT,https://x/15,,,,,,,",
    "15.0,2012-02-01 00:00:00 UTC,Other,MSFT,https://x/16,,,,,,,",
    # 14. whitespace-only symbol counts as no symbol
    "16.0,2012-02-02 00:00:00 UTC,Blank symbol,   ,https://x/17,,,,,,,",
]
# 15. a row holding bytes that are not valid UTF-8 (0xff 0xfe)
BAD_UTF8_RECORD = (
    b"17.0,2021-09-09 00:00:00 UTC,Bad bytes \xff\xfe here,AAPL,https://x/18,,,,,,,"
)
N_RECORDS = len(RECORDS) + 1


@pytest.fixture()
def source_csv(tmp_path):
    path = tmp_path / "news.csv"
    body = "\n".join([HEADER] + RECORDS).encode("utf-8") + b"\n" + BAD_UTF8_RECORD + b"\n"
    path.write_bytes(body)
    return path


@pytest.fixture()
def run(tmp_path, source_csv):
    out_dir = tmp_path / "out"
    counts = tmp_path / "counts.csv"
    rejects = tmp_path / "rejects.csv"
    stats = fs.slice_news(
        source=source_csv,
        news_dir=out_dir,
        counts_path=counts,
        rejects_path=rejects,
        tickers=TICKERS,
        expected_columns=COLUMNS,
    )
    return {"stats": stats, "out": out_dir, "counts": counts, "rejects": rejects}


def _read_csv(path):
    with open(path, newline="", encoding="utf-8", errors="surrogateescape") as fh:
        return list(csv.reader(fh))


def _counts(path):
    rows = _read_csv(path)
    assert rows[0] == ["symbol", "year", "articles"]
    return {(s, y): int(n) for s, y, n in rows[1:]}


# --- reconciliation ---------------------------------------------------------

def test_rows_read_counts_every_record(run):
    assert run["stats"]["rows_read"] == N_RECORDS


def test_reconciliation_identity_holds(run):
    s = run["stats"]
    assert s["rows_read"] == s["rows_counted"] + s["rows_no_symbol"] + s["rows_rejected"]
    assert s["rows_counted"] == sum(_counts(run["counts"]).values())
    assert s["reconciles"] is True


def test_no_symbol_and_rejected_are_counted_by_reason(run):
    s = run["stats"]
    assert s["rows_no_symbol"] == 2            # empty and whitespace-only
    assert s["rejected_by_reason"] == {"field_count": 2, "bad_symbol": 1}
    assert s["rows_rejected"] == 3


def test_each_slice_matches_its_count_table_entry(run):
    counts = _counts(run["counts"])
    for ticker in TICKERS:
        table_total = sum(n for (sym, _), n in counts.items() if sym == ticker)
        slice_rows = len(_read_csv(run["out"] / f"{ticker}.csv")) - 1
        assert slice_rows == table_total == run["stats"]["slice_rows"][ticker]


def test_expected_slice_sizes(run):
    assert run["stats"]["slice_rows"] == {
        "AAPL": 4, "IBM": 4, "GOOG": 1, "GOOGL": 1, "KO": 0,
    }


# --- the parsing traps ------------------------------------------------------

def test_multiline_article_survives_intact(run):
    rows = _read_csv(run["out"] / "IBM.csv")
    article = next(r for r in rows if r[2] == "IBM multi")[7]
    assert article == 'Line one, with comma.\nLine "two" quoted.\nLine three.'


def test_cyrillic_in_numeric_column_is_kept_as_text(run):
    rows = _read_csv(run["out"] / "IBM.csv")
    assert any(r[0] == "Привет" for r in rows)


def test_title_only_row_is_kept(run):
    rows = _read_csv(run["out"] / "AAPL.csv")
    row = next(r for r in rows if r[2] == "Apple title only")
    assert row[7:] == ["", "", "", "", ""]


def test_slice_keeps_all_columns_and_header(run):
    for ticker in TICKERS:
        rows = _read_csv(run["out"] / f"{ticker}.csv")
        assert rows[0] == COLUMNS
        assert all(len(r) == len(COLUMNS) for r in rows)


def test_symbol_is_normalised_for_matching_but_raw_value_is_kept(run):
    aapl = _read_csv(run["out"] / "AAPL.csv")
    ibm = _read_csv(run["out"] / "IBM.csv")
    assert any(r[3] == "aapl" for r in aapl)
    assert any(r[3] == " IBM " for r in ibm)
    assert run["stats"]["rows_symbol_normalised"] == 2


def test_prefix_tickers_are_not_confused(run):
    assert _read_csv(run["out"] / "GOOG.csv")[1][2] == "Goog old"
    assert _read_csv(run["out"] / "GOOGL.csv")[1][2] == "Googl new"


def test_unparseable_date_is_kept_and_counted_under_unknown_year(run):
    counts = _counts(run["counts"])
    assert counts[("IBM", "unknown")] == 1
    assert run["stats"]["rows_year_unknown"] == 1
    assert any(r[1] == "not a date" for r in _read_csv(run["out"] / "IBM.csv"))


def test_invalid_utf8_bytes_round_trip_unchanged(run):
    assert b"Bad bytes \xff\xfe here" in (run["out"] / "AAPL.csv").read_bytes()


def test_listed_ticker_with_no_rows_is_a_finding_not_an_error(run):
    assert _read_csv(run["out"] / "KO.csv") == [COLUMNS]
    assert run["stats"]["slice_rows"]["KO"] == 0
    assert run["stats"]["tickers_with_no_rows"] == ["KO"]


# --- what gets committed ----------------------------------------------------

def test_count_table_covers_every_symbol_by_year(run):
    counts = _counts(run["counts"])
    assert counts[("MSFT", "2011")] == 1
    assert counts[("MSFT", "2012")] == 2
    assert counts[("AAPL", "2016")] == 1


def test_count_table_holds_no_article_text(run):
    rows = _read_csv(run["counts"])
    for symbol, year, articles in rows[1:]:
        assert fs.SYMBOL_RE.match(symbol)
        assert year == "unknown" or (year.isdigit() and len(year) == 4)
        assert articles.isdigit()
    text = run["counts"].read_text(encoding="utf-8")
    assert "this is not a ticker" not in text
    assert "Line one" not in text


def test_rejected_rows_are_written_out_with_their_reason(run):
    rows = _read_csv(run["rejects"])
    assert rows[0][:4] == ["source_record", "source_line", "reason", "n_fields"]
    assert sorted(r[2] for r in rows[1:]) == ["bad_symbol", "field_count", "field_count"]
    # source_record is 1-based over data records; "Too few" is record 6
    assert any(r[0] == "6" and r[2] == "field_count" and r[3] == "4" for r in rows[1:])


def test_rejects_file_can_be_capped_without_losing_the_count(tmp_path, source_csv):
    stats = fs.slice_news(
        source=source_csv, news_dir=tmp_path / "o", counts_path=tmp_path / "c.csv",
        rejects_path=tmp_path / "r.csv", tickers=TICKERS, expected_columns=COLUMNS,
        max_rejects_saved=1,
    )
    assert stats["rows_rejected"] == 3
    assert len(_read_csv(tmp_path / "r.csv")) == 2  # header + 1


def test_unexpected_header_stops_the_run(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        fs.slice_news(
            source=path, news_dir=tmp_path / "o", counts_path=tmp_path / "c.csv",
            rejects_path=tmp_path / "r.csv", tickers=TICKERS, expected_columns=COLUMNS,
        )


def test_stats_are_json_serialisable(run):
    json.dumps(run["stats"])


# --- hashing ----------------------------------------------------------------

def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    data = bytes(range(256)) * 5000
    path.write_bytes(data)
    assert fs.sha256_file(path, chunk_size=4096) == hashlib.sha256(data).hexdigest()


# --- prices -----------------------------------------------------------------

PRICE_CSV = b"date,open,high,low,close,adj close,volume\n2020-01-02,1,2,0.5,1.5,1.4,100\n"


@pytest.fixture()
def price_zip(tmp_path):
    path = tmp_path / "full_history.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("full_history/AAPL.csv", PRICE_CSV)
        zf.writestr("full_history/ibm.csv", PRICE_CSV)      # lower-case name
        zf.writestr("full_history/GOOGL.csv", PRICE_CSV)
        zf.writestr("full_history/AAPLX.csv", PRICE_CSV)    # must not match AAPL
        zf.writestr("full_history/notes.txt", b"hello")
        # macOS zip debris, as found in the real archive: not a CSV at all,
        # and it sorts before the real members.
        zf.writestr("__MACOSX/full_history/._AAPL.csv", b"\x00\x05\x16\x07Mac OS X")
    return path


def test_prices_are_extracted_byte_for_byte(tmp_path, price_zip):
    result = fs.extract_prices(price_zip, tmp_path / "prices", ["AAPL", "IBM", "GOOGL"])
    for ticker in ("AAPL", "IBM", "GOOGL"):
        assert (tmp_path / "prices" / f"{ticker}.csv").read_bytes() == PRICE_CSV
    assert result["members"]["IBM"] == "full_history/ibm.csv"
    assert result["members"]["AAPL"] == "full_history/AAPL.csv"


def test_missing_price_ticker_is_reported(tmp_path, price_zip):
    result = fs.extract_prices(price_zip, tmp_path / "prices", ["AAPL", "KO"])
    assert result["missing"] == ["KO"]
    assert not (tmp_path / "prices" / "KO.csv").exists()


def test_archive_layout_is_described(price_zip):
    layout = fs.describe_archive(price_zip)
    assert layout["n_members"] == 6
    assert layout["by_extension"] == {".csv": 5, ".txt": 1}
    assert layout["top_level"] == {"__MACOSX": 1, "full_history": 5}
    assert layout["n_data_csv"] == 4
    assert layout["n_lowercase_names"] == 1
    assert layout["sample_header"] == "date,open,high,low,close,adj close,volume"


def test_macos_debris_is_never_extracted_as_prices(tmp_path, price_zip):
    fs.extract_prices(price_zip, tmp_path / "prices", ["AAPL"])
    assert (tmp_path / "prices" / "AAPL.csv").read_bytes() == PRICE_CSV
