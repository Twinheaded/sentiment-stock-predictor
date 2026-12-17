"""Write the P4 forecaster report from the two recorded runs.

    ./.venv/Scripts/python tools/p4_report.py

Reads the as-found record (written by ``tools/p4_as_found.py``) and the
honest record (written by ``tools/p4_regression.py``) and writes
``docs/analysis/p4-regression.md``. Trains nothing. Every measured number in
the report comes from those two JSON files, or from P3's two records for the
one line that compares with P3; none is typed here.

Stops without writing if the two records were not scored on the same test
samples, the same seeds, or the same source price file and repair.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

# The tables and sentences are the ones P3's report uses, so the two reports
# read the same way. The leak sentence is the exception: P4 has its own
# (PHI-199), and P3's report keeps its wording as a dated record.
from tools.p3_report import (  # noqa: E402
    by_day_table, claim_sentence, headline_table, range_row,
    repeat_sentence, spread_cell, usd)

SETTINGS_FILE = ROOT / "tools" / "p4_regression.yaml"
P3_SETTINGS_FILE = ROOT / "tools" / "p3_regression.yaml"


def leak_sentence(as_found, honest):
    """The gap between the two records, credited to everything the fix changed.

    The fix removed both leaks and also set aside a validation set and gaps at
    the split boundaries, so the training set shrank; the gap is the effect of
    all of these together (section 8 of the report).
    """
    a = as_found["summary"]["test_mae"]["mean"]
    h = honest["summary"]["test_mae"]["mean"]
    worse = sum(hr["test"]["mae"] > ar["test"]["mae"]
                for ar, hr in zip(as_found["runs"], honest["runs"]))
    seeds = len(honest["runs"])
    return (f"With the leaks in place the mean test MAE was {usd(a)}; with the "
            f"corrected setup it is {usd(h)}. The {usd(abs(h - a))} gap "
            f"({abs(h - a) / h * 100:.0f}% of the honest error) is the combined "
            f"effect of everything the fix changed: training-only scalers, a "
            f"validation set for early stopping, and gaps at the split boundaries. "
            f"The validation set and the gaps left "
            f"{honest['data']['train_samples']} training samples instead of "
            f"{as_found['data']['train_samples']} (section 8). The honest error is "
            f"higher than the as-found error on {worse} of {seeds} seeds.")


def check_comparable(as_found, honest):
    """The before and the after must differ only by the fix."""
    problems = []
    origin = as_found.get("p4_provenance")
    if not origin:
        raise SystemExit("STOP: the as-found record has no p4_provenance block, so "
                         "it wasn't written by tools/p4_as_found.py. Nothing written.")
    if (as_found["data"]["test_sample_first_target_days"]
            != honest["data"]["test_sample_first_target_days"]):
        problems.append("the test samples' target days differ")
    ours = np.array(honest["data"]["test_targets_dollars"])
    theirs = np.array(as_found["data"]["test_targets_dollars"])
    if ours.shape != theirs.shape or np.abs(ours - theirs).max() > 1e-3:
        problems.append("the test targets differ")
    if [r["seed"] for r in as_found["runs"]] != [r["seed"] for r in honest["runs"]]:
        problems.append("the seeds differ")
    if origin["source_price_file_sha256"] != honest["inputs"]["price_file_sha256"]:
        problems.append("the source price file differs")
    repair = honest["inputs"]["price_repair"]
    theirs_repair = origin["price_repair"]
    if (theirs_repair["file_sha256"] != repair["file_sha256"]
            or theirs_repair["before_date"] != repair["before_date"]
            or theirs_repair["factor"] != repair["factor"]):
        problems.append("the price repair differs")
    if origin["code_changed"] or origin["network"]["connection_attempts"]:
        problems.append("the as-found code was changed or reached for the network")
    if as_found["label"] != "as-found" or honest["label"] != "honest":
        problems.append("a record carries the wrong label")
    if problems:
        raise SystemExit("STOP: the two records can't be compared: "
                         + "; ".join(problems) + ". Nothing written.")
    return float(np.abs(ours - theirs).max())


def dirty_note(run_log):
    return " (working tree had uncommitted changes)" if run_log["git_dirty"] else ""


def scaler_sentences(check):
    """One line per feature whose as-found scaler range a misread cell moved."""
    lines = []
    for column, r in check["scaler_range"].items():
        for end, word in (("lowest", "lowest"), ("highest", "highest")):
            if r[f"{end}_moved"]:
                lines.append(
                    f"- **{column} is one of the forecaster's features, and its {word} "
                    f"value in the range is one of the misread cells.** The as-found "
                    f"pipeline fits its scalers on every row, so its scaler's range "
                    f"for {column} starts at {r[f'{end}_fast_reader']!r} where the "
                    f"exact value is {r[f'{end}_exact_reader']!r}: one unit in the "
                    f"last place.")
    if not lines:
        lines.append("- No scaler's lowest or highest value is one of the misread "
                     "cells.")
    return lines


def render(as_found, honest, largest_target_gap, p3):
    da, dh = as_found["data"], honest["data"]
    cfg = honest["config"]
    window = dh["test_window"]
    seeds = [run["seed"] for run in honest["runs"]]
    low, high = dh["scaled_test_target_range"]
    origin = as_found["p4_provenance"]
    check = origin["check_before_training"]
    repair = honest["inputs"]["price_repair"]
    net = check["network_inputs_fast_vs_exact_reader"]
    naive = honest["naive_forecast"]
    days = check["days_with_a_differing_cell"]
    by_column = ", ".join(f"{column} {count}" for column, count
                          in check["cells_that_differ_by_column"].items())
    w = []
    w.append("# P4: the forecaster on the committed IBM prices")
    w.append("")
    w.append("Generated by `tools/p4_report.py` (PHI-174) from "
             "`p4-regression-as-found.json` and `p4-regression-honest.json`. "
             "Don't edit by hand; every measured number is in those two files.")
    w.append("")
    w.append(f"- As found: recorded {as_found['run_log']['finished']} by the code at "
             f"git commit `{as_found['run_log']['git_commit'][:7]}`"
             f"{dirty_note(as_found['run_log'])}, unchanged, in a separate worktree.")
    w.append(f"- Honest: recorded {honest['run_log']['finished']} at git commit "
             f"`{honest['run_log']['git_commit'][:7]}`{dirty_note(honest['run_log'])}.")
    if honest["run_log"]["git_dirty"]:
        w.append("- The honest record was written just before the commit that holds "
                 "its code (Phase B of PHI-174), which is why it says the tree had "
                 "uncommitted changes.")
    w.append(f"- Price file: `{honest['inputs']['price_file']}`, SHA-256 "
             f"`{honest['inputs']['price_file_sha256']}`.")
    w.append("")

    w.append("## 1. The answer")
    w.append("")
    w.append(claim_sentence(honest))
    w.append("")
    w.append(leak_sentence(as_found, honest))
    w.append("")
    w.append("The rule was fixed on PHI-173 on 17 Nov 2026 and kept for P4 on PHI-174 "
             "on 24 Nov 2026, before any P4 number existed: \"beats the naive "
             "forecast\" may be claimed only if the honest pipeline's test MAE is "
             "lower than the naive forecast's on all five seeds.")
    w.append("")
    w.append(f"**Why these dollar figures differ from P3's:** P3 measured on a cached "
             f"yfinance file whose prices are adjusted for dividends; this file's "
             f"`close` is not, so its prices are higher (6% to 29% over these years "
             f"after the repair below, as stated on PHI-174), and errors in dollars "
             f"scale with the price. P3's numbers (honest mean MAE "
             f"{usd(p3['honest']['summary']['test_mae']['mean'])}, as found "
             f"{usd(p3['as-found']['summary']['test_mae']['mean'])}, naive "
             f"{usd(p3['honest']['naive_forecast']['mae'])}) stay as measured on the "
             f"old file. The model, its settings, the seeds and the split rules are "
             f"the same.")
    w.append("")

    w.append("## 2. The data")
    w.append("")
    w.append(f"- **The file:** `{honest['inputs']['price_file']}`, FNSPID's IBM price "
             f"file, committed byte for byte (credit and licence in "
             f"`data/raw/FNSPID_PRICES.md`). Columns `open`, `high`, `low`, `close` "
             f"and `volume`; `adj close` is not used.")
    w.append(f"- **The forecaster does not read the file exactly as it is. It reads it "
             f"with one repair.** The file joins two downloads on "
             f"{repair['before_date']}. The rows from that day on were restated after "
             f"IBM's Kyndryl spin-off (November 2021) and the rows before it were not, "
             f"so the earlier rows sit on a different scale. When the file is read, "
             f"rows dated before {repair['before_date']} have "
             f"{', '.join(repair['divided'])} divided by {repair['factor']} and "
             f"{', '.join(repair['multiplied'])} multiplied by {repair['factor']}. "
             f"{repair['rows_repaired_in_the_period']} of the "
             f"{repair['rows_in_the_period']:,} rows are repaired "
             f"({repair['first_repaired_day']} to {repair['last_repaired_day']}), all "
             f"of them training data. The committed file is not changed, and the "
             f"repair is applied only to the file with the SHA-256 above. Details: "
             f"`data/raw/FNSPID_PRICES.md`.")
    w.append(f"- **The period:** {cfg['start_date']} to {cfg['end_date']}; the file's "
             f"rows in it run from {repair['first_repaired_day']} to "
             f"{window['last_target_day']}.")
    w.append(f"- **The model:** the {cfg['layer_type']} as configured "
             f"({cfg['n_layers']} layers of {cfg['layer_size']} units). Nothing was "
             f"tuned. Each sample reads {dh['sequence_days']} days and predicts the "
             f"close on each of the next {dh['forecast_days']} days.")
    w.append(f"- **Seeds:** {', '.join(str(s) for s in seeds)}.")
    w.append("- **The number:** test error in dollars. MAE is the mean absolute error "
             "over every test sample and every forecast day. RMSE is the square root "
             "of the mean squared error over the same cells.")
    w.append("- **The naive forecast:** each of the next days equals the last known "
             "close (the close on the final day of the sample's input).")
    w.append("")
    w.append("| | As found | Honest |")
    w.append("|---|---|---|")
    w.append(f"| Price rows | {da['price_rows']:,} | {dh['price_rows']:,} |")
    w.append(f"| Rows after the indicators' warm-up | {da['rows_after_indicator_warm_up']:,} "
             f"| {dh['rows_after_indicator_warm_up']:,} |")
    w.append(f"| Samples (sequences) | {da['samples']:,} | {dh['samples']:,} |")
    w.append(f"| Train | {da['train_samples']:,} | {dh['train_samples']:,} |")
    w.append(f"| Validation | {da['validation_samples']:,} | {dh['validation_samples']:,} |")
    w.append(f"| Test | {da['test_samples']:,} | {dh['test_samples']:,} |")
    w.append(f"| Given up to the gaps | 0 | {dh['samples_given_up_to_the_gaps']:,} "
             f"({dh['gap_samples_at_each_boundary']} at each of two boundaries) |")
    w.append(f"| Early stopping watches | {da['early_stopping_watches']} "
             f"| {dh['early_stopping_watches']} |")
    w.append(f"| Scalers fit on | {da['scaler_fit_on']} | {dh['scaler_fit_on']} |")
    w.append("")
    w.append(f"The test set is the same {dh['test_samples']} samples in both (checked "
             f"by the tools: same target days, largest difference between the two "
             f"records' dollar targets ${largest_target_gap:.6f}). Its first sample "
             f"predicts {window['first_target_day']} onward; its last sample's first "
             f"target day is {window['last_sample_first_target_day']} and its last "
             f"target day is {window['last_target_day']}. The test window and the "
             f"naive forecast don't touch the repaired rows.")
    w.append("")

    w.append("## 3. Where the as-found numbers come from")
    w.append("")
    w.append(f"**The as-found numbers come from commit `{origin['code_commit'][:7]}`'s "
             f"unchanged code reading a derived copy of the same repaired rows.**")
    w.append("")
    w.append(f"- That commit's loader can read only one file, a cache in yfinance's "
             f"shape. `tools/p4_as_found.py` writes the {check['rows_todays_loader_reads']:,} "
             f"repaired rows in that shape into a separate worktree at that commit. "
             f"The prepared file is not committed (SHA-256 "
             f"`{origin['prepared_file_sha256'][:16]}…`).")
    w.append(f"- The old code was not changed (`git status` in the worktree was empty "
             f"before the run). It ran its own tool, `{origin['old_tool_command']}`, "
             f"with the network blocked: {origin['network']['connection_attempts']} "
             f"connection attempts, and it printed that it loaded the local file.")
    w.append(f"- **Before any training, what the old loader read was compared with "
             f"what today's loader reads.** Same {check['rows_old_loader_read']:,} "
             f"dates. The same {check['test_samples']} test samples. All "
             f"{check['rows_from_repair_date_on']} rows from {check['repair_date']} on "
             f"identical in all five columns.")
    w.append(f"- **{check['cells_that_differ']} of {check['cells_compared']:,} cells "
             f"differ, each by one unit in the last place** (the smallest step a "
             f"stored number can take; the largest is "
             f"{check['largest_relative_difference']:.1e} of the value, "
             f"{check['largest_difference']:.1e} in absolute terms). They are on "
             f"{len(days)} days from {days[0]} to {days[-1]}, all among the "
             f"{check['repaired_rows']} repaired rows, all training data "
             f"({by_column}).")
    w.append(f"- **The cause:** the prepared file's text names every number exactly "
             f"(an exact reader gets {check['exact_reader_cells_that_differ_from_todays']} "
             f"differing cells). The old loader reads it with pandas' default number "
             f"parser (pandas {check['pandas_version']}), which is fast and not exact "
             f"for long decimals, and a repaired value (a price divided by "
             f"{repair['factor']}) is a long decimal. The old loader was not changed "
             f"to avoid this and the repaired values were not rounded (Phil's "
             f"decision of 25 Nov 2026).")
    w.extend(scaler_sentences(check))
    w.append(f"- **What reaches the network:** the old pipeline's arrays were built "
             f"once from its own fast reader and once from an exact reader, and "
             f"compared at the 32-bit precision the network trains in. "
             f"{net['values_that_differ']:,} of {net['values']:,} values differ. The "
             f"exact reader was used for this comparison only, never for the run.")
    w.append("")

    w.append("## 4. As found against honest")
    w.append("")
    w.append(f"Test error in dollars over all {dh['forecast_days']} forecast days, on "
             f"the same {dh['test_samples']} test samples.")
    w.append("")
    w.extend(headline_table(as_found, honest))
    w.append("")
    w.append("\"Epochs run\" is where training stopped. Early stopping keeps the weights "
             "from the epoch with the lowest loss on the data it watches, shown in "
             "brackets.")
    w.append("")
    for metric, title in (("mae", "MAE"), ("rmse", "RMSE")):
        for record, name in ((as_found, "as found"), (honest, "honest")):
            w.append(f"**{title} for each forecast day, {name}:**")
            w.append("")
            w.extend(by_day_table(record, metric))
            w.append("")

    w.append("## 5. The naive forecast")
    w.append("")
    w.append(f"On the same {naive['samples']} test samples the naive forecast scores "
             f"MAE {usd(naive['mae'])} and RMSE {usd(naive['rmse'])}. It has no "
             "training and no seed, so it is one number. Its per-day errors are the "
             "last row of each table above.")
    w.append("")

    w.append("## 6. The price range")
    w.append("")
    w.append("\"Training rows\" are the rows up to the last training sample's last "
             "target day. \"Test targets\" are the closes the test samples are asked to "
             f"predict ({dh['close_range']['test_targets']:,} of them: "
             f"{dh['test_samples']} samples x {dh['forecast_days']} days).")
    w.append("")
    w.append("| | Training rows | Close in the training rows | Close on the test target days "
             "| Test targets above the training rows' highest close |")
    w.append("|---|---|---|---|---|")
    w.append(range_row("As found", da))
    w.append(range_row("Honest", dh))
    w.append("")
    w.append(f"In the honest pipeline the scaler has seen nothing above the training "
             f"rows' highest close, so scaled test targets run from {low:.2f} to "
             f"{high:.2f}, where 1.00 is that highest close.")
    w.append("")

    w.append("## 7. Repeatability")
    w.append("")
    w.append(repeat_sentence(as_found, "As found"))
    w.append(repeat_sentence(honest, "Honest"))
    w.append(f"- TensorFlow {honest['run_log']['tensorflow']} on CPU, Python "
             f"{honest['run_log']['python']}, with the seed from the config and "
             "TensorFlow's deterministic mode switched on. Repeatability was checked "
             "on this laptop only.")
    w.append("- **\"Run twice\" here means twice in a row inside one command; it "
             "does not mean every run is identical.** Later runs of the same seed on "
             "this laptop, each started on its own, did not all give the same "
             "numbers: they differed far below a cent. The runs and the size of "
             "the differences are listed in `PROJECT_CONTEXT.md` (\"A limit found "
             "in Phase E\"); the cause is not known (PHI-182).")
    w.append("")

    w.append("## 8. Limits")
    w.append("")
    w.append(f"- **One ticker, one period, one test window.** {cfg['ticker']} only, "
             f"with {dh['test_samples']} test samples covering about nine months.")
    w.append(f"- **The test samples overlap.** Neighbouring samples share "
             f"{dh['forecast_days'] - 1} of their {dh['forecast_days']} target days. "
             "No interval was computed.")
    w.append("- **Five seeds measure the luck of training, not the luck of the data.**")
    w.append("- **The fix changes several things at once.** The honest pipeline has "
             "training-only scalers, a validation set, and gaps, and it trains on "
             f"{dh['train_samples']} samples where the as-found pipeline trained on "
             f"{da['train_samples']}. The difference between the two columns is the "
             "effect of all of them together.")
    w.append("- **No tuning, by design.**")
    w.append("- **The repair's factor is one number for 63 rows.** It was checked "
             "against one other source (a yfinance download kept on the original "
             "laptop, see `data/raw/FNSPID_PRICES.md`), not against the exchange's "
             "record.")
    w.append(f"- **The as-found input is not literally value for value.** "
             f"{check['cells_that_differ']} training cells are one unit in the last "
             f"place off (section 3).")
    w.append("- **The ensemble's SARIMA part is never scored on the test set.** The "
             "numbers here are the network alone.")
    w.append("")

    w.append("## 9. How to reproduce")
    w.append("")
    w.append("The honest record, from the committed data (about two minutes on CPU):")
    w.append("")
    w.append("```bash")
    w.append("./.venv/Scripts/python tools/p4_regression.py --label honest")
    w.append("```")
    w.append("")
    w.append("The as-found record, in a worktree outside the repo:")
    w.append("")
    w.append("```bash")
    w.append(f"git worktree add --detach <folder> {honest['settings']['as_found_commit']}")
    w.append("./.venv/Scripts/python tools/p4_as_found.py prepare <folder>")
    w.append("./.venv/Scripts/python tools/p4_as_found.py check <folder>")
    w.append("./.venv/Scripts/python tools/p4_as_found.py run <folder>")
    w.append("```")
    w.append("")
    w.append("This report, from the two records (trains nothing):")
    w.append("")
    w.append("```bash")
    w.append("./.venv/Scripts/python tools/p4_report.py")
    w.append("```")
    w.append("")
    return "\n".join(w)


def main():
    settings = yaml.safe_load(SETTINGS_FILE.read_text(encoding="utf-8"))
    records = {
        label: json.loads((ROOT / settings["outputs"][label]).read_text(encoding="utf-8"))
        for label in ("as-found", "honest")}
    p3_settings = yaml.safe_load(P3_SETTINGS_FILE.read_text(encoding="utf-8"))
    p3 = {
        label: json.loads((ROOT / p3_settings["outputs"][label]).read_text(encoding="utf-8"))
        for label in ("as-found", "honest")}
    largest = check_comparable(records["as-found"], records["honest"])
    out_path = ROOT / settings["outputs"]["report"]
    out_path.write_text(render(records["as-found"], records["honest"], largest, p3),
                        encoding="utf-8", newline="\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
