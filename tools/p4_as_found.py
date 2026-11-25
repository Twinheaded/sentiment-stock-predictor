"""Record the forecaster's AS-FOUND numbers on the committed IBM prices.

"As found" is the pipeline with both AUD-004 leaks, as it was at commit
309a8cb (P3, Phase B). P4 records it again on the committed FNSPID prices so
the leak comparison is told on one dataset.

That commit's code is run WITH NO CHANGE AT ALL, in a separate git worktree.
Its loader can only read one file, a yfinance-shaped cache
(``data/raw/data_cache/IBM_2020-01-01_2023-12-31.csv``: capitalised columns,
oldest row first), and would download if that file were missing. So this
tool gives it a PREPARED INPUT FILE: the same 1,005 repaired rows today's
forecaster reads, written in that shape under that name, inside the worktree.
The prepared file is a derived copy. It is never committed.

Three steps, each a subcommand (Phil's decision of 25 Nov 2026):

    # once, by hand: a worktree at the as-found commit, outside this repo
    git worktree add --detach <worktree> 309a8cb

    ./.venv/Scripts/python tools/p4_as_found.py prepare <worktree>
    ./.venv/Scripts/python tools/p4_as_found.py check   <worktree>
    ./.venv/Scripts/python tools/p4_as_found.py run     <worktree>

``prepare`` writes the prepared file into the worktree.
``check``   trains nothing. It runs the OLD loader in the worktree and
            compares what it reads with what today's loader reads. It stops
            unless the pass rule below holds.
``run``     runs the old commit's own recording tool, unchanged, with every
            network connection blocked and counted, then saves its record
            under P4's name with a note of where it came from.

P3's records (``docs/analysis/p3-regression-*.json``) are never touched: the
old tool writes inside the worktree only.

THE CHECK'S PASS RULE (Phil's decision of 25 Nov 2026)
------------------------------------------------------
The prepared file's text names every number exactly. But the old loader reads
it with pandas' default CSV number parser, which is fast and not exact for
long decimals: it can land on the neighbouring floating-point number. The
repaired values (a price divided by 1.046) are long decimals, so a few of
them are read one "unit in the last place" off (the smallest step a stored
number can take, about 1 part in 10^16). The old loader is not changed to
avoid this, and the repaired values are not rounded. The check passes when:

* the dates are identical;
* the 185 test samples are the ones in the honest record;
* every row from the repair date on is identical in every column;
* every cell that differs is in a repaired row, and the two numbers are
  neighbours: no floating-point number lies between them. This is measured
  cell by cell, not against one fixed tolerance.

The number of differing cells, their days, the largest difference and the
pandas version are recorded. The count is not a pass condition.

One more piece of evidence is recorded (it is not a pass condition): the
arrays the old pipeline hands the network, at the precision the network
trains in (32-bit), built once from the fast reader and once from an exact
reader. The exact reader is switched on inside the checking process only,
for this comparison only. It is never used for the run.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from src.config.loader import load_config  # noqa: E402
from src.data.loader import load_forecaster_prices  # noqa: E402
from src.data.prices import sha256_file  # noqa: E402

SETTINGS_FILE = ROOT / "tools" / "p4_regression.yaml"
# The old cache's column order (after its `Date` index column).
OLD_CACHE_COLUMNS = ["Close", "High", "Low", "Open", "Volume"]

# Run inside the old code's process, before it starts: every way of opening a
# network connection is replaced by one that counts the attempt and refuses.
# The old code itself is not touched; it is started with runpy.
NETWORK_GUARD = r"""
import atexit, json, os, runpy, socket, sys
attempts = []
def _refuse(kind):
    def refuse(*args, **kwargs):
        attempts.append(kind + ": " + repr(args[:2])[:200])
        raise OSError("network blocked by tools/p4_as_found.py")
    return refuse
socket.socket.connect = _refuse("connect")
socket.socket.connect_ex = _refuse("connect_ex")
socket.create_connection = _refuse("create_connection")
socket.getaddrinfo = _refuse("getaddrinfo")
def _report():
    with open(os.environ["P4_NETWORK_REPORT"], "w", encoding="utf-8") as handle:
        json.dump({"connection_attempts": len(attempts), "attempts": attempts}, handle)
atexit.register(_report)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
"""


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                          text=True, check=True).stdout.strip()


def settings():
    return yaml.safe_load(SETTINGS_FILE.read_text(encoding="utf-8"))


def check_worktree(worktree, commit):
    """Stop unless ``worktree`` is a separate checkout of the as-found commit."""
    worktree = Path(worktree).resolve()
    if not (worktree / ".git").exists():
        raise SystemExit(f"STOP: {worktree} is not a git worktree.")
    if worktree == ROOT or ROOT in worktree.parents:
        raise SystemExit("STOP: the worktree must be outside this repo's folder.")
    head = git("rev-parse", "HEAD", cwd=worktree)
    wanted = git("rev-parse", commit)
    if head != wanted:
        raise SystemExit(
            f"STOP: the worktree is at {head[:7]}, not the as-found commit "
            f"{wanted[:7]}.")
    return worktree, head


def code_is_unchanged(worktree):
    """True if no tracked file in the worktree differs from its commit,
    apart from the record the old tool writes."""
    # `git()` trims the output, which takes the leading space off the first
    # line, so each line is compared trimmed.
    changed = [line.strip()
               for line in git("status", "--porcelain", cwd=worktree).splitlines()
               if line.strip()]
    allowed = "M docs/analysis/p3-regression-as-found.json"
    return [line for line in changed if line != allowed]


def prepared_path(worktree, cfg):
    return (Path(worktree) / "data" / "raw" / "data_cache"
            / f"{cfg.TICKER}_{cfg.START_DATE}_{cfg.END_DATE}.csv")


def todays_rows(cfg):
    """The rows today's forecaster reads: the committed file, repaired."""
    return load_forecaster_prices(
        cfg.PRICE_FILE, cfg.START_DATE, cfg.END_DATE, cfg.PRICE_REPAIR)


def prepare(worktree):
    cfg = load_config("regression")
    worktree, head = check_worktree(worktree, settings()["as_found_commit"])
    rows = todays_rows(cfg)
    out = prepared_path(worktree, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Shortest text that names each number exactly (Python's repr).
    rows[OLD_CACHE_COLUMNS].to_csv(out, index_label="Date", lineterminator="\n",
                                   float_format=lambda v: repr(float(v)))
    print(f"Worktree: {worktree} at {head[:7]}")
    print(f"Source:   {cfg.PRICE_FILE}")
    print(f"          SHA-256 {sha256_file(cfg.PRICE_FILE)}")
    print(f"Wrote:    {out}")
    print(f"          {len(rows)} rows, {rows.index[0].date()} to "
          f"{rows.index[-1].date()}, SHA-256 {sha256_file(out)}")
    return out


PROBE = r"""
import json, sys
import numpy as np
import pandas as pd

frame_file, info_file, arrays_file, reader = sys.argv[1:5]
if reader == "exact":
    # For the comparison only: pandas' exact number parser, switched on here,
    # in this process. No file of the old code is changed.
    _fast = pd.read_csv
    def _exact(*args, **kwargs):
        kwargs.setdefault("float_precision", "round_trip")
        return _fast(*args, **kwargs)
    pd.read_csv = _exact

from src.config.loader import load_config
from src.data.loader import load_and_process_data
cfg = load_config('regression')
data = load_and_process_data(cfg.TICKER, cfg.START_DATE, cfg.END_DATE,
    n_steps=cfg.N_STEPS, feature_columns=cfg.FEATURE_COLUMNS,
    lookup_step=cfg.LOOKUP_STEP, shuffle=cfg.SHUFFLE,
    split_by_date=cfg.SPLIT_BY_DATE)
data['df'].to_pickle(frame_file)
np.savez(arrays_file, **{k: np.asarray(data[k], dtype='float64')
                         for k in ('X_train', 'y_train', 'X_test', 'y_test')})
close = data['scalers']['Close']
targets = close.inverse_transform(
    data['y_test'].reshape(-1, 1)).reshape(data['y_test'].shape)
json.dump({'train': len(data['X_train']), 'test': len(data['X_test']),
    'first_target_days': [str(np.datetime64(d, 'D')) for d in data['test_dates']],
    'targets': targets.tolist(),
    'feature_columns': list(cfg.FEATURE_COLUMNS),
    'scaler_min': {c: float(s.data_min_[0]) for c, s in data['scalers'].items()},
    'scaler_max': {c: float(s.data_max_[0]) for c, s in data['scalers'].items()},
    'pandas_version': pd.__version__, 'numpy_version': np.__version__},
    open(info_file, 'w'))
"""


def _old_loader_reads(worktree, reader="fast"):
    """Run the OLD loader, unchanged, in the worktree. Returns what it read.

    ``reader="fast"`` is the old code exactly as it runs. ``reader="exact"``
    swaps in pandas' exact number parser inside the probe's own process; it
    is used for one comparison and never for the run.
    """
    with tempfile.TemporaryDirectory() as folder:
        frame_file = Path(folder) / "old_frame.pkl"
        info_file = Path(folder) / "old_info.json"
        arrays_file = Path(folder) / "old_arrays.npz"
        env = dict(os.environ, PYTHONUTF8="1", TF_CPP_MIN_LOG_LEVEL="3")
        env.pop("PYTHONPATH", None)
        done = subprocess.run(
            [sys.executable, "-c", PROBE, str(frame_file), str(info_file),
             str(arrays_file), reader],
            cwd=worktree, capture_output=True, text=True, env=env)
        if done.returncode != 0:
            raise SystemExit("STOP: the old loader failed:\n" + done.stderr[-2000:])
        with np.load(arrays_file) as loaded:
            arrays = {name: loaded[name] for name in loaded.files}
        return (pd.read_pickle(frame_file),
                json.loads(info_file.read_text(encoding="utf-8")), done.stdout,
                arrays)


def _are_neighbours(a, b):
    """True where ``a`` and ``b`` are equal or are neighbouring floats: no
    floating-point number lies between them. That is "at most one unit in the
    last place", measured for each pair on its own."""
    return (a == b) | (np.nextafter(a, b) == b)


def _network_input_comparison(fast, exact):
    """How the arrays handed to the network differ between the two readers,
    at the 32-bit precision the network trains in."""
    out = {"precision": "float32", "arrays": {}}
    total = different = 0
    largest = 0.0
    for name in ("X_train", "y_train", "X_test", "y_test"):
        a = fast[name].astype("float32")
        b = exact[name].astype("float32")
        if a.shape != b.shape:
            out["arrays"][name] = {"shapes_differ": [list(a.shape), list(b.shape)]}
            continue
        differs = a != b
        gap = float(np.abs(a.astype("float64") - b.astype("float64")).max())
        out["arrays"][name] = {"values": int(a.size),
                               "values_that_differ": int(differs.sum()),
                               "largest_difference": gap}
        total += int(a.size)
        different += int(differs.sum())
        largest = max(largest, gap)
    out["values"] = total
    out["values_that_differ"] = different
    out["largest_difference"] = largest
    return out


def check(worktree):
    cfg = load_config("regression")
    config = settings()
    worktree, head = check_worktree(worktree, config["as_found_commit"])
    path = prepared_path(worktree, cfg)
    if not path.exists():
        raise SystemExit(f"STOP: no prepared file at {path}. Run `prepare` first.")

    old, info, old_stdout, fast_arrays = _old_loader_reads(worktree)
    new = todays_rows(cfg)
    seam = pd.Timestamp(cfg.PRICE_REPAIR["before_date"])

    result = {
        "worktree_commit": head,
        "old_code_unchanged": code_is_unchanged(worktree) == [],
        "old_loader_said": [line for line in old_stdout.splitlines()
                            if "Loading data" in line or "Downloading" in line],
        "old_loader_csv_reader": "pandas.read_csv, default number parser",
        "pandas_version": info["pandas_version"],
        "numpy_version": info["numpy_version"],
        "rows_old_loader_read": int(len(old)),
        "rows_todays_loader_reads": int(len(new)),
        "same_dates": bool(old.index.equals(new.index)),
        "columns_compared": OLD_CACHE_COLUMNS,
        "repair_date": str(seam.date()),
    }

    cells = []                       # every cell that differs
    not_neighbours = 0
    if result["same_dates"]:
        repaired_row = np.asarray(new.index < seam)
        result["repaired_rows"] = int(repaired_row.sum())
        result["rows_from_repair_date_on"] = int((~repaired_row).sum())
        for column in OLD_CACHE_COLUMNS:
            a = old[column].to_numpy(dtype="float64")
            b = new[column].to_numpy(dtype="float64")
            neighbours = _are_neighbours(a, b)
            not_neighbours += int((~neighbours).sum())
            for position in np.flatnonzero(a != b):
                cells.append({
                    "day": str(new.index[position].date()),
                    "column": column,
                    "in_repaired_row": bool(repaired_row[position]),
                    "difference": float(abs(a[position] - b[position])),
                    "relative_difference": float(
                        abs(a[position] - b[position]) / abs(b[position])),
                })
        outside = [c for c in cells if not c["in_repaired_row"]]
        result["cells_compared"] = int(len(new) * len(OLD_CACHE_COLUMNS))
        result["cells_that_differ"] = len(cells)
        result["cells_that_differ_by_column"] = {
            column: sum(1 for c in cells if c["column"] == column)
            for column in OLD_CACHE_COLUMNS}
        result["days_with_a_differing_cell"] = sorted({c["day"] for c in cells})
        result["differing_cells_outside_repaired_rows"] = len(outside)
        result["rows_from_repair_date_on_identical"] = len(outside) == 0
        result["differing_cells_more_than_one_unit_in_the_last_place"] = not_neighbours
        result["largest_difference"] = max(
            (c["difference"] for c in cells), default=0.0)
        result["largest_relative_difference"] = max(
            (c["relative_difference"] for c in cells), default=0.0)


    honest = json.loads((ROOT / config["outputs"]["honest"])
                        .read_text(encoding="utf-8"))["data"]
    targets_old = np.array(info["targets"])
    targets_new = np.array(honest["test_targets_dollars"])
    result["old_split"] = {"train": info["train"], "test": info["test"]}
    result["same_test_sample_days"] = (
        info["first_target_days"] == honest["test_sample_first_target_days"])
    result["test_samples"] = len(info["first_target_days"])
    result["largest_test_target_difference_dollars"] = (
        float(np.abs(targets_old - targets_new).max())
        if targets_old.shape == targets_new.shape else None)

    # Extra evidence, not a pass condition: the network's inputs under the
    # old code's own (fast) reader and under an exact reader.
    exact_frame, exact_info, _, exact_arrays = _old_loader_reads(worktree, "exact")
    if result["same_dates"]:
        result["exact_reader_cells_that_differ_from_todays"] = int(sum(
            (exact_frame[column].to_numpy(dtype="float64")
             != new[column].to_numpy(dtype="float64")).sum()
            for column in OLD_CACHE_COLUMNS))
        # The as-found scalers are fit on every row the old loader keeps
        # (one of its two leaks), so a misread lowest or highest value moves
        # a scaler's range. Record which, if any.
        result["scaler_range"] = {
            column: {
                "lowest_fast_reader": info["scaler_min"][column],
                "lowest_exact_reader": exact_info["scaler_min"][column],
                "lowest_moved": info["scaler_min"][column]
                != exact_info["scaler_min"][column],
                "highest_fast_reader": info["scaler_max"][column],
                "highest_exact_reader": exact_info["scaler_max"][column],
                "highest_moved": info["scaler_max"][column]
                != exact_info["scaler_max"][column],
            }
            for column in info["feature_columns"] if column in OLD_CACHE_COLUMNS}
    result["network_inputs_fast_vs_exact_reader"] = _network_input_comparison(
        fast_arrays, exact_arrays)

    print(json.dumps(result, indent=2))
    problems = []
    if not result["old_code_unchanged"]:
        problems.append("the worktree's code differs from its commit")
    if any("Downloading" in line for line in result["old_loader_said"]):
        problems.append("the old loader tried to download")
    if not result["same_dates"]:
        problems.append("the old loader's dates differ from today's")
    else:
        if result["differing_cells_outside_repaired_rows"]:
            problems.append("a row from the repair date on differs")
        if not_neighbours:
            problems.append(f"{not_neighbours} cell(s) differ by more than one "
                            "unit in the last place")
    # The honest record keeps targets to 4 decimal places, and the two
    # pipelines reach dollars through different scalers.
    gap = result["largest_test_target_difference_dollars"]
    if not result["same_test_sample_days"] or gap is None or gap > 1e-3:
        problems.append("the test samples differ from the honest record's")
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems) + ". Nothing trained.")
    print(f"OK: same dates; the same {result['test_samples']} test samples; every "
          f"row from {result['repair_date']} on identical; "
          f"{result['cells_that_differ']} cell(s) differ, all in repaired rows, "
          "none by more than one unit in the last place.")
    return result


def run(worktree):
    cfg = load_config("regression")
    config = settings()
    checked = check(worktree)          # never train on an unchecked input
    worktree, head = check_worktree(worktree, config["as_found_commit"])
    prepared = prepared_path(worktree, cfg)

    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "network.json"
        env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg",
                   TF_CPP_MIN_LOG_LEVEL="3", P4_NETWORK_REPORT=str(report))
        env.pop("PYTHONPATH", None)
        command = [sys.executable, "-c", NETWORK_GUARD,
                   "tools/p3_regression.py", "--label", "as-found"]
        print(f"Running {head[:7]}'s tools/p3_regression.py --label as-found, "
              "unchanged, with the network blocked ...")
        done = subprocess.run(command, cwd=worktree, capture_output=True,
                              text=True, env=env)
        kept = [line for line in done.stdout.splitlines()
                if line.strip() and "ReduceLROnPlateau" not in line]
        print("\n".join("  | " + line for line in kept))
        if done.returncode != 0:
            raise SystemExit("STOP: the old tool failed:\n" + done.stderr[-2000:])
        network = json.loads(report.read_text(encoding="utf-8"))

    downloads = [line for line in done.stdout.splitlines() if "Downloading" in line]
    print(f"Connection attempts by the old code: {network['connection_attempts']}; "
          f"'Downloading' lines printed: {len(downloads)}")
    if network["connection_attempts"] or downloads:
        raise SystemExit("STOP: the old code tried to reach the network: "
                         + json.dumps(network["attempts"][:5]) + ". Nothing saved.")
    unexpected = code_is_unchanged(worktree)
    if unexpected:
        raise SystemExit(f"STOP: the worktree changed beyond its record: {unexpected}")

    record = json.loads((worktree / "docs" / "analysis" / "p3-regression-as-found.json")
                        .read_text(encoding="utf-8"))
    if record["label"] != "as-found" or record["run_log"]["git_commit"] != head:
        raise SystemExit("STOP: the old tool's record isn't an as-found record "
                         "from the as-found commit. Nothing saved.")
    # The record is the old tool's, as written. One block is added to say
    # where it came from; nothing in it is edited.
    record["p4_provenance"] = {
        "what": ("The as-found pipeline (both AUD-004 leaks in place) measured on "
                 "the committed FNSPID IBM prices, repaired."),
        "code_commit": head,
        "code_changed": False,
        "old_tool_command": "tools/p3_regression.py --label as-found",
        "ran_in": "a separate git worktree, outside the repo",
        "input": ("a prepared file: the rows today's forecaster reads, written in "
                  "the old cache's shape. A derived copy; not committed."),
        "prepared_file_sha256": sha256_file(prepared),
        "source_price_file": str(Path(cfg.PRICE_FILE).relative_to(ROOT)).replace("\\", "/"),
        "source_price_file_sha256": sha256_file(cfg.PRICE_FILE),
        "price_repair": dict(cfg.PRICE_REPAIR),
        "check_before_training": checked,
        "network": network,
        "written_by": "tools/p4_as_found.py",
        "written_by_commit": git("rev-parse", "HEAD"),
        "written_by_tree_dirty": bool(git("status", "--porcelain")),
    }
    out_path = ROOT / config["outputs"]["as-found"]
    out_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["prepare", "check", "run"])
    parser.add_argument("worktree", help="a git worktree at the as-found commit, "
                                         "outside this repo")
    args = parser.parse_args()
    {"prepare": prepare, "check": check, "run": run}[args.step](args.worktree)


if __name__ == "__main__":
    main()
