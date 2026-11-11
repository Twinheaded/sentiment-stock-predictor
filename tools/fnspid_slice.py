"""Take a ticker slice out of the FNSPID dataset (PHI-171).

FNSPID ships its news as one ~23 GB CSV with no per-ticker files. This tool
reads that file once and produces:

* every row for the listed tickers, all years and all columns, one CSV per
  ticker (gitignored: it holds article text);
* an article count per symbol per year for EVERY symbol in the file
  (committed: it holds counts only).

Usage, from the repo root:

    ./.venv/Scripts/python tools/fnspid_slice.py fetch          # download the two official files
    ./.venv/Scripts/python tools/fnspid_slice.py verify         # SHA-256, compared with Hugging Face
    ./.venv/Scripts/python tools/fnspid_slice.py slice          # the single pass over the news file
    ./.venv/Scripts/python tools/fnspid_slice.py prices         # daily prices for the listed tickers
    ./.venv/Scripts/python tools/fnspid_slice.py clean-source   # delete the 23 GB file once recorded

Settings live in tools/fnspid_slice.yaml.

How rows are accounted for
--------------------------
Every data record lands in exactly one of three buckets, so that

    rows read = rows counted (sum of the per-symbol counts)
              + rows with no symbol
              + rows rejected

* rejected, reason ``field_count``: the record does not have the header's
  number of fields.
* rejected, reason ``bad_symbol``: the symbol cell does not look like a ticker
  (see SYMBOL_RE). This keeps stray prose out of the committed count table.
* no symbol: the symbol cell is empty or whitespace.
* counted: everything else, under its symbol (trimmed and upper-cased) and its
  year (the first four characters of Date, or ``unknown``).

Rejected rows are never dropped silently: they are counted by reason and
written to a gitignored file for inspection.

Text handling: the file is read as UTF-8 with ``surrogateescape``, so bytes
that are not valid UTF-8 pass through to the slice unchanged. Every field is
kept as text; nothing is converted to a number.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_suffix(".yaml")

# A ticker: 1-10 characters, letters, digits, dot or hyphen (BRK.B, BF-B).
SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")

_ENCODING = {"encoding": "utf-8", "errors": "surrogateescape", "newline": ""}

# Article bodies exceed the csv module's default 128 KB field limit.
# (sys.maxsize overflows a C long on Windows, so use 2**31 - 1.)
csv.field_size_limit(2**31 - 1)


# --- hashing ----------------------------------------------------------------

def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return the SHA-256 of a file as lower-case hex, reading it in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


# --- the single pass over the news file -------------------------------------

def _year_of(date_text: str) -> str:
    """'2023-12-16 23:00:00 UTC' -> '2023'. Anything else -> 'unknown'."""
    text = date_text.strip()
    if len(text) >= 10 and text[4] == "-" and text[7] == "-" and text[:4].isdigit():
        if 1900 <= int(text[:4]) <= 2100:
            return text[:4]
    return "unknown"


def slice_news(
    source: Path,
    news_dir: Path,
    counts_path: Path,
    rejects_path: Path,
    tickers: list[str],
    expected_columns: list[str],
    symbol_column: str = "Stock_symbol",
    date_column: str = "Date",
    max_rejects_saved: int = 100_000,
    progress_every: int | None = None,
) -> dict:
    """Read ``source`` once. Write per-ticker slices, the count table and rejects.

    Returns a dict of statistics (all JSON-serialisable).
    """
    source = Path(source)
    news_dir = Path(news_dir)
    tickers = [t.strip().upper() for t in tickers]
    n_cols = len(expected_columns)
    sym_i = expected_columns.index(symbol_column)
    date_i = expected_columns.index(date_column)
    source_bytes = source.stat().st_size

    news_dir.mkdir(parents=True, exist_ok=True)
    Path(counts_path).parent.mkdir(parents=True, exist_ok=True)
    Path(rejects_path).parent.mkdir(parents=True, exist_ok=True)

    counts: dict[str, Counter] = defaultdict(Counter)
    rejected = Counter()
    slice_rows = {t: 0 for t in tickers}
    # raw symbol cell -> normalised symbol, "" for no symbol, None for bad symbol
    symbol_cache: dict[str, str | None] = {}
    rows_read = rows_no_symbol = rows_normalised = rows_year_unknown = 0
    rejects_saved = 0
    reject_lines_total = reject_lines_max = 0
    started = time.perf_counter()

    raw = open(source, "rb")
    text = io.TextIOWrapper(raw, **_ENCODING)
    out_files = {t: open(news_dir / f"{t}.csv", "w", **_ENCODING) for t in tickers}
    rejects_fh = open(rejects_path, "w", **_ENCODING)
    try:
        reader = csv.reader(text)
        header = next(reader, None)
        if header:
            header[0] = header[0].lstrip("﻿")
        if header != list(expected_columns):
            raise ValueError(
                f"Unexpected header in {source.name}: {header!r}; "
                f"expected {list(expected_columns)!r}"
            )
        writers = {t: csv.writer(fh, lineterminator="\n") for t, fh in out_files.items()}
        for writer in writers.values():
            writer.writerow(header)
        rejects_writer = csv.writer(rejects_fh, lineterminator="\n")
        rejects_writer.writerow(["source_record", "source_line", "reason", "n_fields", "fields..."])

        def reject(reason: str, row: list[str], first_line: int, last_line: int) -> None:
            nonlocal rejects_saved, reject_lines_total, reject_lines_max
            rejected[reason] += 1
            span = last_line - first_line + 1
            reject_lines_total += span
            reject_lines_max = max(reject_lines_max, span)
            if rejects_saved < max_rejects_saved:
                rejects_writer.writerow([rows_read, first_line, reason, len(row), *row])
                rejects_saved += 1

        prev_line = reader.line_num
        for row in reader:
            rows_read += 1
            first_line, prev_line = prev_line + 1, reader.line_num

            if len(row) != n_cols:
                reject("field_count", row, first_line, prev_line)
            else:
                raw_symbol = row[sym_i]
                symbol = symbol_cache.get(raw_symbol, 0)
                if symbol == 0:
                    cleaned = raw_symbol.strip().upper()
                    if not cleaned:
                        symbol = ""
                    elif SYMBOL_RE.match(cleaned):
                        symbol = cleaned
                    else:
                        symbol = None
                    symbol_cache[raw_symbol] = symbol

                if symbol is None:
                    reject("bad_symbol", row, first_line, prev_line)
                elif symbol == "":
                    rows_no_symbol += 1
                else:
                    if symbol != raw_symbol:
                        rows_normalised += 1
                    year = _year_of(row[date_i])
                    if year == "unknown":
                        rows_year_unknown += 1
                    counts[symbol][year] += 1
                    if symbol in writers:
                        writers[symbol].writerow(row)
                        slice_rows[symbol] += 1

            if progress_every and rows_read % progress_every == 0:
                done = raw.tell() / source_bytes
                elapsed = time.perf_counter() - started
                print(
                    f"  {rows_read:>12,} rows  {done:6.1%} of file  {elapsed:7.0f} s",
                    flush=True,
                )
    finally:
        for fh in out_files.values():
            fh.close()
        rejects_fh.close()
        text.close()

    with open(counts_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["symbol", "year", "articles"])
        for symbol in sorted(counts):
            for year in sorted(counts[symbol]):
                writer.writerow([symbol, year, counts[symbol][year]])

    rows_counted = sum(sum(c.values()) for c in counts.values())
    rows_rejected = sum(rejected.values())
    count_table_totals = {t: sum(counts[t].values()) if t in counts else 0 for t in tickers}
    return {
        "source_file": source.name,
        "source_bytes": source_bytes,
        "rows_read": rows_read,
        "rows_counted": rows_counted,
        "rows_no_symbol": rows_no_symbol,
        "rows_rejected": rows_rejected,
        "rejected_by_reason": dict(rejected),
        "reconciles": rows_read == rows_counted + rows_no_symbol + rows_rejected,
        "symbols_in_file": len(counts),
        "rows_symbol_normalised": rows_normalised,
        "rows_year_unknown": rows_year_unknown,
        "rejects_saved": rejects_saved,
        "rejected_physical_lines_total": reject_lines_total,
        "rejected_physical_lines_max": reject_lines_max,
        "slice_rows": slice_rows,
        "count_table_rows": count_table_totals,
        "slices_match_count_table": slice_rows == count_table_totals,
        "tickers_with_no_rows": [t for t in tickers if slice_rows[t] == 0],
        "pass_seconds": round(time.perf_counter() - started, 1),
    }


# --- prices -----------------------------------------------------------------

def _is_data_csv(member: str) -> bool:
    """True for a real CSV member. False for macOS zip debris.

    Archives made on a Mac carry a ``__MACOSX/`` folder of ``._name`` files
    (Finder metadata, not data). They end in .csv but are not CSVs.
    """
    name = PurePosixPath(member)
    return (
        name.suffix.lower() == ".csv"
        and "__MACOSX" not in name.parts
        and not name.name.startswith("._")
    )


def describe_archive(zip_path: Path) -> dict:
    """Summarise a zip's layout: member count, folders, extensions, a sample header."""
    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        by_ext = Counter(PurePosixPath(i.filename).suffix.lower() for i in infos)
        top = Counter(
            PurePosixPath(i.filename).parts[0] if len(PurePosixPath(i.filename).parts) > 1 else "."
            for i in infos
        )
        csvs = sorted(i.filename for i in infos if _is_data_csv(i.filename))
        sample_header = None
        if csvs:
            with zf.open(csvs[0]) as fh:
                sample_header = fh.readline().decode("utf-8", "replace").strip()
        return {
            "n_members": len(infos),
            "by_extension": dict(sorted(by_ext.items())),
            "top_level": dict(sorted(top.items())),
            "n_data_csv": len(csvs),
            "n_lowercase_names": sum(1 for n in csvs if PurePosixPath(n).stem.islower()),
            "sample_names": csvs[:5],
            "sample_header": sample_header,
            "uncompressed_bytes": sum(i.file_size for i in infos),
        }


def extract_prices(zip_path: Path, prices_dir: Path, tickers: list[str]) -> dict:
    """Copy each ticker's price CSV out of the archive, byte for byte.

    A member matches a ticker when its file name without the extension equals
    the ticker, ignoring case. Tickers with no member are reported, not invented.
    """
    prices_dir = Path(prices_dir)
    prices_dir.mkdir(parents=True, exist_ok=True)
    members: dict[str, str] = {}
    missing: list[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        by_stem: dict[str, list[str]] = defaultdict(list)
        for info in zf.infolist():
            name = PurePosixPath(info.filename)
            if not info.is_dir() and _is_data_csv(info.filename):
                by_stem[name.stem.upper()].append(info.filename)
        for ticker in tickers:
            found = by_stem.get(ticker.upper(), [])
            if len(found) > 1:
                raise ValueError(f"{ticker}: more than one archive member matches: {found}")
            if not found:
                missing.append(ticker)
                continue
            (prices_dir / f"{ticker}.csv").write_bytes(zf.read(found[0]))
            members[ticker] = found[0]
    return {"members": members, "missing": missing}


# --- transfer and Hugging Face metadata -------------------------------------

def hf_file_info(repo: str, revision: str, path: str, timeout: int = 60) -> dict:
    """Ask Hugging Face for a file's size and SHA-256 (its LFS object id)."""
    import requests

    folder = str(PurePosixPath(path).parent)
    url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/{folder}"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    for entry in response.json():
        if entry.get("path") == path:
            return {"sha256": entry["lfs"]["oid"], "size": entry["lfs"]["size"], "api_url": url}
    raise LookupError(f"{path} is not listed at {url}")


def fetch_file(url: str, dest: Path, expected_size: int, chunk_bytes: int,
               max_attempts: int, timeout: int) -> dict:
    """Download ``url`` to ``dest``, resuming after a dropped connection."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    attempts = 0
    while True:
        have = dest.stat().st_size if dest.exists() else 0
        if have == expected_size:
            break
        if have > expected_size:
            raise RuntimeError(f"{dest} is larger than expected ({have} > {expected_size})")
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"gave up on {url} after {max_attempts} attempts at {have} bytes")
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as response:
                if response.status_code in (401, 403):
                    raise PermissionError(f"access refused ({response.status_code}): {url}")
                response.raise_for_status()
                if have and response.status_code != 206:
                    raise RuntimeError("server ignored the Range header; cannot resume")
                next_report = have + 2 * 1024**3
                with open(dest, "ab") as fh:
                    for chunk in response.iter_content(chunk_bytes):
                        fh.write(chunk)
                        have += len(chunk)
                        if have >= next_report:
                            elapsed = time.perf_counter() - started
                            print(f"  {have / 1024**3:6.1f} GB of {expected_size / 1024**3:.1f}"
                                  f"  {elapsed:6.0f} s", flush=True)
                            next_report += 2 * 1024**3
        except PermissionError:
            raise
        except Exception as exc:  # network errors: wait, then resume
            print(f"  attempt {attempts} interrupted: {exc!r}; resuming", flush=True)
            time.sleep(min(60, 5 * attempts))
    return {"bytes": expected_size, "seconds": round(time.perf_counter() - started, 1),
            "attempts": attempts}


# --- command line -----------------------------------------------------------

def load_config(path: Path = CONFIG_PATH) -> dict:
    import yaml

    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load_stats(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_stats(path: Path, stats: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _source_paths(cfg: dict) -> dict[str, Path]:
    source_dir = ROOT / cfg["paths"]["source_dir"]
    return {
        "news": source_dir / PurePosixPath(cfg["source"]["news_file"]).name,
        "prices": source_dir / PurePosixPath(cfg["source"]["price_file"]).name,
    }


def _remote_paths(cfg: dict) -> dict[str, str]:
    return {"news": cfg["source"]["news_file"], "prices": cfg["source"]["price_file"]}


def cmd_fetch(cfg: dict, stats: dict, only: str | None) -> int:
    repo, revision = cfg["source"]["repo"], cfg["source"]["revision"]
    for key, remote in _remote_paths(cfg).items():
        if only and key != only:
            continue
        info = hf_file_info(repo, revision, remote, cfg["fetch"]["timeout_seconds"])
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{remote}"
        print(f"fetch {remote} ({info['size']:,} bytes)", flush=True)
        result = fetch_file(url, _source_paths(cfg)[key], info["size"],
                            cfg["fetch"]["chunk_bytes"], cfg["fetch"]["max_attempts"],
                            cfg["fetch"]["timeout_seconds"])
        stats.setdefault("transfer", {})[key] = {"url": url, "retrieved_utc": _now(), **result}
        print(f"  done in {result['seconds']} s, {result['attempts']} attempt(s)", flush=True)
    return 0


def cmd_verify(cfg: dict, stats: dict, only: str | None) -> int:
    repo, revision = cfg["source"]["repo"], cfg["source"]["revision"]
    ok = True
    for key, remote in _remote_paths(cfg).items():
        if only and key != only:
            continue
        local = _source_paths(cfg)[key]
        info = hf_file_info(repo, revision, remote, cfg["fetch"]["timeout_seconds"])
        started = time.perf_counter()
        actual = sha256_file(local)
        match = actual == info["sha256"] and local.stat().st_size == info["size"]
        ok = ok and match
        stats.setdefault("source_files", {})[key] = {
            "repo": repo, "revision": revision, "path": remote,
            "bytes": local.stat().st_size, "sha256": actual,
            "huggingface_sha256": info["sha256"], "huggingface_bytes": info["size"],
            "huggingface_api_url": info["api_url"], "match": match, "verified_utc": _now(),
            "hash_seconds": round(time.perf_counter() - started, 1),
        }
        print(f"{remote}\n  local        {actual}\n  Hugging Face {info['sha256']}\n"
              f"  {'MATCH' if match else 'MISMATCH'}", flush=True)
    return 0 if ok else 1


def cmd_slice(cfg: dict, stats: dict) -> int:
    news = cfg["news"]
    result = slice_news(
        source=_source_paths(cfg)["news"],
        news_dir=ROOT / cfg["paths"]["news_dir"],
        counts_path=ROOT / cfg["paths"]["counts"],
        rejects_path=ROOT / cfg["paths"]["rejects"],
        tickers=cfg["tickers"],
        expected_columns=news["expected_columns"],
        symbol_column=news["symbol_column"],
        date_column=news["date_column"],
        max_rejects_saved=news["max_rejects_saved"],
        progress_every=1_000_000,
    )
    result["run_utc"] = _now()
    stats["news_pass"] = result
    print(json.dumps(result, indent=2))
    return 0 if result["reconciles"] and result["slices_match_count_table"] else 1


def cmd_prices(cfg: dict, stats: dict) -> int:
    zip_path = _source_paths(cfg)["prices"]
    layout = describe_archive(zip_path)
    result = extract_prices(zip_path, ROOT / cfg["paths"]["prices_dir"], cfg["tickers"])
    stats["prices"] = {"archive_layout": layout, **result, "run_utc": _now()}
    print(json.dumps(stats["prices"], indent=2))
    return 0


def cmd_clean_source(cfg: dict, stats: dict) -> int:
    """Delete the 23 GB news file, but only once its hash and the slice are recorded."""
    news = _source_paths(cfg)["news"]
    hashed = stats.get("source_files", {}).get("news", {}).get("match") is True
    sliced = stats.get("news_pass", {}).get("reconciles") is True
    if not (hashed and sliced):
        print("refusing: the hash match and a reconciled pass must both be recorded first")
        return 1
    if news.exists():
        news.unlink()
    stats["news_source_deleted_utc"] = _now()
    print(f"deleted {news}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["fetch", "verify", "slice", "prices", "clean-source"])
    parser.add_argument("--only", choices=["news", "prices"], help="fetch/verify one file only")
    args = parser.parse_args(argv)

    cfg = load_config()
    stats_path = ROOT / cfg["paths"]["stats"]
    before = _load_stats(stats_path)
    stats = json.loads(json.dumps(before))
    if args.command == "fetch":
        code = cmd_fetch(cfg, stats, args.only)
    elif args.command == "verify":
        code = cmd_verify(cfg, stats, args.only)
    elif args.command == "slice":
        code = cmd_slice(cfg, stats)
    elif args.command == "prices":
        code = cmd_prices(cfg, stats)
    else:
        code = cmd_clean_source(cfg, stats)

    # Another command may have finished while this one ran (a long fetch, say).
    # Re-read the file and apply only what THIS command changed, so neither
    # run overwrites the other's results.
    latest = _load_stats(stats_path)
    for key, value in stats.items():
        if before.get(key) == value:
            continue
        if isinstance(value, dict) and isinstance(latest.get(key), dict) and key in (
            "transfer", "source_files"
        ):
            latest[key].update({k: v for k, v in value.items() if before.get(key, {}).get(k) != v})
        else:
            latest[key] = value
    _save_stats(stats_path, latest)
    return code


if __name__ == "__main__":
    sys.exit(main())
