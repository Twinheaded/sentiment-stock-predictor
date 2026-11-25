"""Write the P3 regression leakage report from the two recorded runs.

    ./.venv/Scripts/python tools/p3_report.py

Reads the as-found and the honest records written by
``tools/p3_regression.py`` and writes ``docs/analysis/p3-regression-leakage.md``.
Trains nothing. Every number in the report comes from the two JSON files;
none is typed here.

Stops without writing if the two records were not scored on the same test
samples, the same seeds, or the same price file.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_FILE = ROOT / "tools" / "p3_regression.yaml"

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


def usd(value):
    return f"${value:,.2f}"


def check_comparable(as_found, honest):
    """The before and the after must differ only by the fix."""
    problems = []
    if (as_found["data"]["test_sample_first_target_days"]
            != honest["data"]["test_sample_first_target_days"]):
        problems.append("the test samples' target days differ")
    ours = np.array(honest["data"]["test_targets_dollars"])
    theirs = np.array(as_found["data"]["test_targets_dollars"])
    if ours.shape != theirs.shape or np.abs(ours - theirs).max() > 1e-3:
        problems.append("the test targets differ")
    if [r["seed"] for r in as_found["runs"]] != [r["seed"] for r in honest["runs"]]:
        problems.append("the seeds differ")
    if as_found["inputs"]["price_file_sha256"] != honest["inputs"]["price_file_sha256"]:
        problems.append("the price file differs")
    if as_found["label"] != "as-found" or honest["label"] != "honest":
        problems.append("a record carries the wrong label")
    if problems:
        raise SystemExit("STOP: the two records can't be compared: "
                         + "; ".join(problems) + ". Nothing written.")
    return float(np.abs(ours - theirs).max())


def spread_cell(spread):
    return f"{usd(spread['low'])} to {usd(spread['high'])}"


def headline_table(as_found, honest):
    w = ["| Seed | As found: MAE | Honest: MAE | As found: RMSE | Honest: RMSE "
         "| As found: epochs run (weights kept from) | Honest: epochs run (weights kept from) |",
         "|---|---|---|---|---|---|---|"]
    for a, h in zip(as_found["runs"], honest["runs"]):
        w.append(
            f"| {a['seed']} | {usd(a['test']['mae'])} | {usd(h['test']['mae'])} "
            f"| {usd(a['test']['rmse'])} | {usd(h['test']['rmse'])} "
            f"| {a['epochs_run']} ({a['kept_weights_from_epoch']}) "
            f"| {h['epochs_run']} ({h['kept_weights_from_epoch']}) |")
    sa, sh = as_found["summary"], honest["summary"]
    w.append(
        f"| **Mean** | **{usd(sa['test_mae']['mean'])}** | **{usd(sh['test_mae']['mean'])}** "
        f"| **{usd(sa['test_rmse']['mean'])}** | **{usd(sh['test_rmse']['mean'])}** "
        f"| {sa['epochs_run']['mean']:.1f} | {sh['epochs_run']['mean']:.1f} |")
    w.append(
        f"| Range | {spread_cell(sa['test_mae'])} | {spread_cell(sh['test_mae'])} "
        f"| {spread_cell(sa['test_rmse'])} | {spread_cell(sh['test_rmse'])} "
        f"| {sa['epochs_run']['low']:.0f} to {sa['epochs_run']['high']:.0f} "
        f"| {sh['epochs_run']['low']:.0f} to {sh['epochs_run']['high']:.0f} |")
    na, nh = as_found["naive_forecast"], honest["naive_forecast"]
    w.append(
        f"| Naive forecast | {usd(na['mae'])} | {usd(nh['mae'])} "
        f"| {usd(na['rmse'])} | {usd(nh['rmse'])} | | |")
    return w


def by_day_table(record, metric):
    days = record["naive_forecast"]["forecast_days"]
    w = ["| Seed | " + " | ".join(f"Day {d + 1}" for d in range(days)) + " |",
         "|---|" + "---|" * days]
    for run in record["runs"]:
        w.append(f"| {run['seed']} | "
                 + " | ".join(usd(v) for v in run["test"][f"{metric}_by_day"]) + " |")
    summary = record["summary"][f"test_{metric}_by_day"]
    w.append("| **Mean** | " + " | ".join(f"**{usd(s['mean'])}**" for s in summary) + " |")
    w.append("| Range | " + " | ".join(spread_cell(s) for s in summary) + " |")
    w.append("| Naive forecast | "
             + " | ".join(usd(v) for v in record["naive_forecast"][f"{metric}_by_day"]) + " |")
    return w


def claim_sentence(honest):
    summary, naive = honest["summary"], honest["naive_forecast"]
    seeds = len(honest["runs"])
    below = summary["seeds_with_mae_below_naive"]
    if summary["beats_naive_on_all_seeds"]:
        return (f"**The honest forecaster beats the naive forecast**: its test MAE is "
                f"below the naive forecast's {usd(naive['mae'])} on all {seeds} seeds "
                f"(mean {usd(summary['test_mae']['mean'])}).")
    return (f"**The honest forecaster does not beat the naive forecast**: its test MAE "
            f"is below the naive forecast's {usd(naive['mae'])} on {below} of {seeds} "
            f"seeds (mean {usd(summary['test_mae']['mean'])}, range "
            f"{spread_cell(summary['test_mae'])}).")


def leak_sentence(as_found, honest):
    a = as_found["summary"]["test_mae"]["mean"]
    h = honest["summary"]["test_mae"]["mean"]
    worse = sum(hr["test"]["mae"] > ar["test"]["mae"]
                for ar, hr in zip(as_found["runs"], honest["runs"]))
    seeds = len(honest["runs"])
    direction = "smaller" if h > a else "larger"
    return (f"With the leaks in place the mean test MAE was {usd(a)}; without them it "
            f"is {usd(h)}. The leaks made the error look {usd(abs(h - a))} {direction} "
            f"({abs(h - a) / h * 100:.0f}% of the honest error). The honest error is "
            f"higher than the as-found error on {worse} of {seeds} seeds.")


def repeat_sentence(record, name):
    r = record["repeat_check"]
    if r["identical"]:
        return (f"- {name}: seed {r['seed']} run twice gave identical predictions "
                f"(largest difference {usd(r['largest_prediction_difference_dollars'])}), "
                f"the same test MAE ({usd(r['test_mae'][0])}) and the same number of "
                f"epochs ({r['epochs_run'][0]}).")
    return (f"- {name}: seed {r['seed']} run twice did NOT give identical results. "
            f"Largest prediction difference "
            f"${r['largest_prediction_difference_dollars']:.6f}; test MAE "
            f"{usd(r['test_mae'][0])} and {usd(r['test_mae'][1])}.")


def range_row(name, data):
    c = data["close_range"]
    t, g = c["training_rows"], c["test_target_rows"]
    return (f"| {name} | {t['rows']:,} ({t['from']} to {t['to']}) "
            f"| {usd(t['low'])} to {usd(t['high'])} "
            f"| {usd(g['low'])} to {usd(g['high'])} "
            f"| {c['test_targets_above_training_high']:,} of {c['test_targets']:,} "
            f"({c['share_above_training_high'] * 100:.1f}%) |")


def render(as_found, honest, largest_target_gap):
    da, dh = as_found["data"], honest["data"]
    cfg = honest["config"]
    window = dh["test_window"]
    seeds = [run["seed"] for run in honest["runs"]]
    low, high = dh["scaled_test_target_range"]
    w = []
    w.append("# P3: what the forecaster's leaks were worth")
    w.append("")
    w.append("Generated by `tools/p3_report.py` (PHI-173) from "
             "`p3-regression-as-found.json` and `p3-regression-honest.json`. "
             "Don't edit by hand; every number is in those two files.")
    w.append("")
    w.append(f"- As found: recorded {as_found['run_log']['finished']} at git commit "
             f"`{as_found['run_log']['git_commit'][:7]}`"
             f"{' (working tree had uncommitted changes)' if as_found['run_log']['git_dirty'] else ''}.")
    w.append(f"- Honest: recorded {honest['run_log']['finished']} at git commit "
             f"`{honest['run_log']['git_commit'][:7]}`"
             f"{' (working tree had uncommitted changes)' if honest['run_log']['git_dirty'] else ''}.")
    w.append("- Each record was written just before the commit that holds its code "
             "(Phase B and Phase C of PHI-173), which is why both say the tree had "
             "uncommitted changes.")
    w.append(f"- Price file: `{honest['inputs']['price_file']}`, SHA-256 "
             f"`{honest['inputs']['price_file_sha256'][:16]}…`, the same file for both.")
    w.append("")

    w.append("## 1. The answer")
    w.append("")
    w.append(claim_sentence(honest))
    w.append("")
    w.append(leak_sentence(as_found, honest))
    w.append("")
    w.append("The rule was fixed on PHI-173 on 17 Nov 2026, before any of these numbers "
             "existed: \"beats the naive forecast\" may be claimed only if the honest "
             "pipeline's test MAE is lower than the naive forecast's on all five seeds.")
    w.append("")

    w.append("## 2. What was measured")
    w.append("")
    w.append(f"- **The model:** the {cfg['layer_type']} as configured "
             f"({cfg['n_layers']} layers of {cfg['layer_size']} units). Nothing was tuned.")
    w.append(f"- **The data:** {cfg['ticker']}, {cfg['start_date']} to {cfg['end_date']}. "
             f"Each sample reads {dh['sequence_days']} days and predicts the close on "
             f"each of the next {dh['forecast_days']} days.")
    w.append("- **The number:** test error in dollars. MAE is the mean absolute error "
             "over every test sample and every forecast day. RMSE is the square root "
             "of the mean squared error over the same cells.")
    w.append("- **The naive forecast:** each of the next days equals the last known "
             "close (the close on the final day of the sample's input).")
    w.append(f"- **Seeds:** {', '.join(str(s) for s in seeds)}. One run of a neural "
             "network can be lucky, so every number is given for each seed.")
    w.append("- **As found** is the pipeline with its leaks: the scaler fit on every "
             "row, test period included, and early stopping and the learning-rate "
             "schedule watching the test set.")
    w.append("- **Honest** is the pipeline after the fix: scalers fit on training rows "
             "only, a validation set for early stopping and the learning-rate "
             "schedule, and a gap at each boundary so that no part shares a target "
             "day with a later part.")
    w.append("")

    w.append("## 3. The data")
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
    w.append(f"The test set is the same {dh['test_samples']} samples in both "
             f"(checked by the tools: same target days, largest difference between the "
             f"two records' dollar targets ${largest_target_gap:.6f}). Its first sample "
             f"predicts {window['first_target_day']} onward; its last sample's first "
             f"target day is {window['last_sample_first_target_day']} and its last "
             f"target day is {window['last_target_day']}.")
    w.append("")
    w.append(f"The gap is {dh['gap_samples_at_each_boundary']} samples: the forecast "
             f"days minus one. Two samples fewer than {dh['forecast_days']} apart share "
             "a target day, so the earlier part gives up its last "
             f"{dh['gap_samples_at_each_boundary']} samples at each boundary. Later "
             "parts never move.")
    w.append("")
    w.append("The two pipelines round differently when 20% doesn't divide the samples "
             "evenly: classification gives the odd sample to training and the "
             "forecaster gives it to test. Both rules were kept (the splitter is told "
             f"which to use) so that the forecaster's test set stayed the "
             f"{dh['test_samples']} samples fixed before any number existed, and KO's "
             "split stayed as reported in P2.")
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
    naive = honest["naive_forecast"]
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
             f"{high:.2f}, where 1.00 is that highest close. The model is asked for "
             "values outside the range it was trained on.")
    w.append("")

    w.append("## 7. Repeatability")
    w.append("")
    w.append(repeat_sentence(as_found, "As found"))
    w.append(repeat_sentence(honest, "Honest"))
    w.append(f"- TensorFlow {honest['run_log']['tensorflow']} on CPU, Python "
             f"{honest['run_log']['python']}, with the seed from the config and "
             "TensorFlow's deterministic mode switched on. Repeatability was checked "
             "on this laptop only.")
    w.append("")

    w.append("## 8. Limits")
    w.append("")
    w.append(f"- **One ticker, one period, one test window.** {cfg['ticker']} only, "
             f"with {dh['test_samples']} test samples covering about nine months.")
    w.append(f"- **The test samples overlap.** Neighbouring samples share "
             f"{dh['forecast_days'] - 1} of their {dh['forecast_days']} target days, so "
             f"{dh['test_samples']} samples carry less information than "
             f"{dh['test_samples']} independent ones. No interval was computed.")
    w.append("- **Five seeds measure the luck of training, not the luck of the data.** "
             "A different ticker or period could give a different picture.")
    w.append("- **The fix changes several things at once.** The honest pipeline has "
             "training-only scalers, a validation set, and gaps, and it trains on "
             f"{dh['train_samples']} samples where the as-found pipeline trained on "
             f"{da['train_samples']}. The difference between the two columns is the "
             "effect of all of them together; it isn't split between them.")
    w.append("- **No tuning, by design.** The model and its settings are as "
             "configured. A tuned model might do better; that was not tested, and "
             "tuning on this test set would be a leak of its own.")
    w.append("- **The ensemble's SARIMA part is never scored on the test set.** "
             "`regression-ensemble` fits SARIMA on the network's training residuals and "
             "uses it only for the plotted forecast. The numbers here are the network "
             "alone.")
    w.append("- **`regression-test`'s other model is not in these tables.** It trains "
             "the one LSTM entry in the config's `experiments` list, once, with the "
             "config's seed.")
    w.append("- **The as-found record can't be rewritten by today's code.** It was "
             f"written at commit `{as_found['run_log']['git_commit'][:7]}` plus the "
             "Phase B changes, committed as `309a8cb`. Check out that commit to "
             "reproduce it.")
    w.append("- **Batches are fed in time order** (no shuffling within training), as "
             "the pipeline always has.")
    w.append("")

    w.append("## 9. Notes for PHI-177")
    w.append("")
    w.append("What the forecaster would need before it could take the daily sentiment "
             "file. No code was written for this.")
    w.append("")
    w.append(f"- **Data source.** When this was measured the forecaster read one "
             f"cached yfinance price file "
             f"(`{honest['inputs']['price_file']}`). The daily sentiment files are built "
             "from the FNSPID slice. To join them the forecaster would have to read "
             "FNSPID prices, as the classification pipeline does, or the two sources "
             "would have to be shown to agree day for day.")
    w.append(f"- **Ticker.** The forecaster is configured for {cfg['ticker']}. The "
             "daily sentiment files in `data/processed/` are for KO and NVDA. Either "
             f"the forecaster moves to one of those, or {cfg['ticker']} is added to the "
             "slice and scored, if FNSPID covers it well enough.")
    w.append(f"- **Period.** The forecaster uses {cfg['start_date']} to "
             f"{cfg['end_date']} ({dh['price_rows']:,} rows). KO's classification runs "
             "use 2010 to 2023, and not every trading day has news. A sequence model "
             "needs an unbroken run of days, so days without news need a stated rule "
             "(for example a neutral score plus a no-news flag).")
    w.append("- **Timing.** A day's sentiment may only be used for targets after that "
             "day. With 5-day targets, each sample's inputs would have to end "
             "before its first target day, as its price inputs do now.")
    w.append("- **The scaler rule from this milestone applies to any new column.** A "
             "sentiment feature would be scaled with a scaler fit on training rows "
             "only.")
    w.append(f"- **The bar to clear.** On this data the honest forecaster "
             f"({usd(honest['summary']['test_mae']['mean'])} mean MAE) is behind the "
             f"naive forecast ({usd(naive['mae'])}). Sentiment would have to close that "
             "gap before it could show an improvement over naive.")
    w.append("")

    w.append("## 10. How to reproduce")
    w.append("")
    w.append("These numbers were measured on a cached yfinance price file that is not "
             "in the repo, with the code at commits `309a8cb` (as found) and "
             "`8ea8091` (honest). Since P4 (PHI-174) the forecaster reads the "
             "committed FNSPID price file instead, so today's code can't re-record "
             "them, and `tools/p3_regression.py` refuses to run. The forecaster's "
             "numbers on the committed file are in `p4-regression.md`.")
    w.append("")
    w.append("This report can still be rebuilt from the two records. It trains "
             "nothing:")
    w.append("")
    w.append("```bash")
    w.append("./.venv/Scripts/python tools/p3_report.py")
    w.append("```")
    w.append("")
    return "\n".join(w)


def main():
    settings = yaml.safe_load(SETTINGS_FILE.read_text(encoding="utf-8"))
    records = {
        label: json.loads((ROOT / settings["outputs"][label]).read_text(encoding="utf-8"))
        for label in ("as-found", "honest")}
    largest = check_comparable(records["as-found"], records["honest"])
    out_path = ROOT / settings["outputs"]["report"]
    out_path.write_text(render(records["as-found"], records["honest"], largest),
                        encoding="utf-8", newline="\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
