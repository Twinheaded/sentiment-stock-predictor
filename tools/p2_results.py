"""Run the P2 headline and comparison runs and write the results report.

    ./.venv/Scripts/python tools/p2_results.py
    ./.venv/Scripts/python tools/p2_results.py --compare-with HEAD

``--compare-with <git revision>`` writes nothing. It re-runs every run and
checks each number against ``p2-results-data.json`` as committed at that
revision, so a code change that moves a result can't pass unnoticed.

Reads the runs from ``tools/p2_results.yaml``. Each run goes through
``src.models.experiment.run_experiment`` (the same code ``main.py
train-models`` uses) with the committed config plus that run's one override.

Writes:
  docs/analysis/p2-results.md         the report (generated; don't hand-edit)
  docs/analysis/p2-results-data.json  every number in it, plus a run log:
                                      git commit, dirty flag, input hashes,
                                      config, seeds, runtime

The verdict in each run is produced by ``apply_verdict_rule``: the rule fixed
on PHI-172 before any result existed. Nothing here chooses between runs.
"""
import argparse
import contextlib
import datetime
import hashlib
import io
import json
import subprocess
import sys
import time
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

from src.config.loader import load_config  # noqa: E402
from src.evaluation.comparison import (  # noqa: E402
    VERDICT_HELPS,
    apply_verdict_rule,
    majority_guess_accuracy,
    paired_accuracy_interval,
)
from src.models.experiment import (  # noqa: E402
    model_params_for,
    prepare_data,
    run_experiment,
)

SETTINGS_FILE = Path(__file__).with_suffix(".yaml")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def model_block(result, y_test):
    metrics = result["metrics"]
    tn, fp, fn, tp = (int(v) for v in metrics["confusion_matrix"].ravel())
    return {
        "n_features": len(result["feature_names"]),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "auc": float(metrics["auc"]),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "predicted_up_share": float(np.mean(result["pred"] == 1)),
    }


def price_range(merged, data):
    """How far the test window's prices sit outside what training saw.

    The model's inputs include dollar-level prices, and a random forest can't
    reason beyond the range it was trained on. Ranges are the close on every
    trading day from the part's first modelled day to its last.
    """
    close = merged.set_index("Date")["Close"]

    def span(dates):
        part = close.loc[dates.iloc[0]:dates.iloc[-1]]
        return {"low": float(part.min()), "high": float(part.max()),
                "trading_days": int(len(part))}

    train, test = span(data["dates_train"]), span(data["dates_test"])
    test_close = close.loc[data["dates_test"]].to_numpy()
    above = int((test_close > train["high"]).sum())
    below = int((test_close < train["low"]).sum())
    return {
        "train_close": train,
        "test_close": test,
        "test_days": int(len(test_close)),
        "test_days_above_train_max": above,
        "test_days_below_train_min": below,
        "share_above_train_max": above / len(test_close),
    }


def interval_settings(cfg):
    return {"level": cfg.INTERVAL_LEVEL, "n_resamples": cfg.INTERVAL_RESAMPLES,
            "seed": cfg.INTERVAL_SEED}


def one_run(spec, settings):
    cfg = load_config("classification", overrides=spec.get("overrides") or {})
    settings = dict(settings, interval=interval_settings(cfg))
    started = time.perf_counter()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        merged, data = prepare_data(cfg)
        outcome = run_experiment(cfg, data=data, verbose=False)
    seconds = time.perf_counter() - started

    y_test = data["y_test"]
    interval = paired_accuracy_interval(
        y_test, outcome["baseline"]["pred"], outcome["enhanced"]["pred"],
        n_resamples=settings["interval"]["n_resamples"],
        seed=settings["interval"]["seed"],
        level=settings["interval"]["level"],
    )
    baseline = model_block(outcome["baseline"], y_test)
    enhanced = model_block(outcome["enhanced"], y_test)
    majority = majority_guess_accuracy(y_test)
    verdict = apply_verdict_rule(
        enhanced["accuracy"], baseline["accuracy"],
        interval["low"], interval["high"], majority)

    importance = outcome["enhanced"]["model"].feature_importance
    order = np.argsort(importance)[::-1][:settings["top_features"]]
    top = [{"feature": data["feature_names"][i],
            "importance": float(importance[i]),
            "is_sentiment": data["feature_names"][i] in outcome["sentiment_features"]}
           for i in order]
    sentiment_share = float(sum(
        importance[i] for i, name in enumerate(data["feature_names"])
        if name in outcome["sentiment_features"]))

    def window(dates):
        return [str(dates.iloc[0].date()), str(dates.iloc[-1].date())]

    return {
        "id": spec["id"],
        "label": spec["label"],
        "changes": spec["changes"],
        "exploratory": bool(spec.get("exploratory", False)),
        "price_range": price_range(merged, data),
        "overrides": spec.get("overrides") or {},
        "config": {
            "ticker": cfg.TICKER, "start_date": cfg.START_DATE,
            "end_date": cfg.END_DATE, "target": cfg.TARGET,
            "article_filter": cfg.ARTICLE_FILTER, "lag_days": cfg.LAG_DAYS,
            "model_type": cfg.MODEL_TYPE, "model_params": model_params_for(cfg),
            "test_size": cfg.TEST_SIZE, "validation_size": cfg.VALIDATION_SIZE,
            "sentiment_keywords": cfg.SENTIMENT_KEYWORDS,
            "model_random_state": outcome["enhanced"]["model"].random_state,
        },
        "inputs": {
            "price_file_sha256": sha256_file(cfg.PRICE_FILE),
            "daily_file": str(Path(cfg.DAILY_SENTIMENT_FILE).relative_to(ROOT)).replace("\\", "/"),
            "daily_file_sha256": sha256_file(cfg.DAILY_SENTIMENT_FILE),
        },
        "row_counts": data["row_counts"],
        "split": {
            "train": int(len(data["y_train"])),
            "validation": int(len(data["y_val"])),
            "test": int(len(y_test)),
            "train_window": window(data["dates_train"]),
            "validation_window": window(data["dates_val"]),
            "test_window": window(data["dates_test"]),
        },
        "up_share": {
            "train": float(np.mean(data["y_train"])),
            "validation": float(np.mean(data["y_val"])),
            "test": float(np.mean(y_test)),
        },
        "majority_guess_accuracy": majority,
        "majority_direction": "up" if np.mean(y_test) >= 0.5 else "down",
        "baseline": baseline,
        "enhanced": enhanced,
        "accuracy_difference": interval,
        "verdict": verdict,
        "top_features": top,
        "sentiment_importance_share": sentiment_share,
        "features": {
            "baseline": outcome["baseline_features"],
            "sentiment": outcome["sentiment_features"],
        },
        "seconds": round(seconds, 2),
    }


# --- the report ---------------------------------------------------------------

def pct(value, digits=1):
    return f"{value * 100:.{digits}f}%"


def points(value, digits=1):
    return f"{value * 100:+.{digits}f}"


def verdict_sentence(run):
    diff = run["accuracy_difference"]
    enhanced, baseline = run["enhanced"]["accuracy"], run["baseline"]["accuracy"]
    majority = run["majority_guess_accuracy"]
    interval = (f"{points(diff['difference'])} points, 95% interval "
                f"{points(diff['low'])} to {points(diff['high'])}")
    if run["verdict"] == VERDICT_HELPS:
        return (f"**Sentiment helps.** The enhanced model beat the baseline "
                f"({interval}, which excludes zero) and beat always guessing "
                f"\"{run['majority_direction']}\" ({pct(enhanced)} against {pct(majority)}).")
    reasons = []
    if not (enhanced > baseline and diff["low"] > 0):
        if diff["low"] <= 0 <= diff["high"]:
            reasons.append(f"the accuracy difference ({interval}) includes zero")
        else:
            reasons.append(f"the enhanced model did not beat the baseline ({interval})")
    if not enhanced > majority:
        reasons.append(
            f"the enhanced model ({pct(enhanced)}) did not beat always guessing "
            f"\"{run['majority_direction']}\" ({pct(majority)})")
    return "**No measurable effect.** " + (" and ".join(reasons)).capitalize() + "."


def exploratory_sentence(run):
    """An exploratory run can give a lead, never a finding."""
    diff = run["accuracy_difference"]
    interval = (f"{points(diff['difference'])} points, 95% interval "
                f"{points(diff['low'])} to {points(diff['high'])}")
    if diff["low"] > 0 or diff["high"] < 0:
        return (f"**A lead, not a finding.** The accuracy difference ({interval}) excludes zero. "
                "Because this run was declared after the headline was seen, that is something "
                "to test on data not yet looked at. It is not a result.")
    return (f"**No lead.** The accuracy difference ({interval}) includes zero, "
            "so removing the dollar-level features did not uncover an effect of sentiment.")


def price_range_table(runs):
    w = []
    w.append("| Run | Close in the training period | Close in the test window | "
             "Test days above the training maximum |")
    w.append("|---|---|---|---|")
    for run in runs:
        r = run["price_range"]
        w.append(f"| {run['label']} | {r['train_close']['low']:.2f} to {r['train_close']['high']:.2f} | "
                 f"{r['test_close']['low']:.2f} to {r['test_close']['high']:.2f} | "
                 f"{r['test_days_above_train_max']} of {r['test_days']} "
                 f"({pct(r['share_above_train_max'])}) |")
    return w


def run_section(run, number):
    w = []
    cfg, counts, split = run["config"], run["row_counts"], run["split"]
    base, enh, diff = run["baseline"], run["enhanced"], run["accuracy_difference"]
    w.append(f"## {number}. {run['label']}")
    w.append("")
    if run["exploratory"]:
        w.append("**Exploratory, declared after the headline was seen.** This run was added in P3 "
                 "(PHI-173, 17 Nov 2026), five days after the headline result. The features to "
                 "remove were named on the issue before the run was made. "
                 "**It can't change the headline or its verdict.**")
        w.append("")
        w.append("Why it was run: the review of P2 found that the model's inputs include "
                 "dollar-level prices, and that half the test days sit above anything in the "
                 "training period (see the limits section). This run asks whether that handicap "
                 "was hiding an effect.")
        w.append("")
    w.append(f"Changed from the headline: {run['changes']}.")
    w.append("")
    w.append(f"Settings: {cfg['ticker']}, {cfg['start_date']} to {cfg['end_date']}, "
             f"target `{cfg['target']}`, articles `{cfg['article_filter']}`.")
    w.append("")
    if run["exploratory"]:
        w.append("**Reading:** " + exploratory_sentence(run))
        w.append("")
        w.append("By the verdict rule's own arithmetic this run would read \""
                 + run["verdict"] + "\". That is shown for completeness only.")
    else:
        w.append("**Verdict:** " + verdict_sentence(run))
    w.append("")
    w.append("| Step | Rows |")
    w.append("|---|---|")
    w.append(f"| Trading days in the period | {counts['trading_days']:,} |")
    w.append(f"| With a target | {counts['with_target']:,} |")
    w.append(f"| With every price feature (after the warm-up days) | {counts['with_price_features']:,} |")
    w.append(f"| With news (the rows modelled) | {counts['modelling_rows']:,} |")
    w.append("")
    w.append("| Set | Days | From | To | Up days |")
    w.append("|---|---|---|---|---|")
    for name, key in (("Train", "train"), ("Validation", "validation"), ("Test", "test")):
        first, last = split[f"{key}_window"]
        w.append(f"| {name} | {split[key]:,} | {first} | {last} | {pct(run['up_share'][key])} |")
    w.append("")
    w.append(f"Majority guess on the test days: always \"{run['majority_direction']}\" "
             f"scores **{pct(run['majority_guess_accuracy'])}**.")
    w.append("")
    w.append("| Model | Features | Accuracy | Precision | Recall | F1 | AUC | Predicted up |")
    w.append("|---|---|---|---|---|---|---|---|")
    for name, block in (("Baseline (no sentiment)", base), ("Enhanced (with sentiment)", enh)):
        w.append(f"| {name} | {block['n_features']} | {pct(block['accuracy'])} | "
                 f"{block['precision']:.4f} | {block['recall']:.4f} | {block['f1']:.4f} | "
                 f"{block['auc']:.4f} | {pct(block['predicted_up_share'])} |")
    w.append("")
    w.append("| Confusion matrix | True down, said down | True down, said up | True up, said down | True up, said up |")
    w.append("|---|---|---|---|---|")
    for name, block in (("Baseline", base), ("Enhanced", enh)):
        c = block["confusion"]
        w.append(f"| {name} | {c['tn']} | {c['fp']} | {c['fn']} | {c['tp']} |")
    w.append("")
    w.append(f"Accuracy difference, enhanced minus baseline: **{points(diff['difference'])} points** "
             f"(95% interval {points(diff['low'])} to {points(diff['high'])}). "
             f"The models disagreed in outcome on {diff['days_only_enhanced_right'] + diff['days_only_baseline_right']} "
             f"of {diff['n_days']} test days: the enhanced model alone was right on "
             f"{diff['days_only_enhanced_right']}, the baseline alone on {diff['days_only_baseline_right']}.")
    w.append("")
    w.append(f"Top {len(run['top_features'])} feature importances, enhanced model "
             f"(sentiment features hold {pct(run['sentiment_importance_share'])} of the total):")
    w.append("")
    w.append("| # | Feature | Importance | Kind |")
    w.append("|---|---|---|---|")
    for rank, item in enumerate(run["top_features"], start=1):
        kind = "sentiment" if item["is_sentiment"] else "price"
        w.append(f"| {rank} | `{item['feature']}` | {item['importance']:.4f} | {kind} |")
    w.append("")
    return w


def render(payload, scoring):
    all_runs = payload["runs"]
    runs = [run for run in all_runs if not run["exploratory"]]
    exploratory = [run for run in all_runs if run["exploratory"]]
    headline = runs[0]
    interval = payload["settings"]["interval"]
    w = []
    w.append("# P2 results: does FinBERT news sentiment help predict the day's direction?")
    w.append("")
    w.append("Generated by `tools/p2_results.py` (PHI-172; extended in PHI-173 with the "
             "price-range limit and one exploratory run). Don't edit by hand; "
             "every number is also in `p2-results-data.json`.")
    w.append("")
    w.append(f"Run on {payload['run_log']['finished']} at git commit "
             f"`{payload['run_log']['git_commit'][:7]}` "
             f"(working tree {'had uncommitted changes' if payload['run_log']['git_dirty'] else 'clean'}).")
    w.append("")
    w.append("## Answer")
    w.append("")
    w.append("The headline was declared on PHI-172 on 12 Nov 2026, before any result existed: "
             "KO, 2010-01-04 to 2023-12-28, titles, all tagged articles, the strict target, "
             "days with news, a 72/8/20 chronological split, and the random forest as configured.")
    w.append("")
    w.append("**Headline verdict:** " + verdict_sentence(headline))
    w.append("")
    w.append("| Run | Test days | Majority guess | Baseline | Enhanced | Difference (95% interval) | Verdict |")
    w.append("|---|---|---|---|---|---|---|")
    for run in runs:
        d = run["accuracy_difference"]
        w.append(f"| {run['label']} | {run['split']['test']} | {pct(run['majority_guess_accuracy'])} | "
                 f"{pct(run['baseline']['accuracy'])} | {pct(run['enhanced']['accuracy'])} | "
                 f"{points(d['difference'])} ({points(d['low'])} to {points(d['high'])}) | "
                 f"{run['verdict']} |")
    w.append("")
    w.append("Accuracy columns are the share of test days called correctly. "
             "The difference is in percentage points.")
    w.append("")
    above_baseline = sum(r["enhanced"]["accuracy"] > r["baseline"]["accuracy"] for r in runs)
    excludes_zero = sum(r["accuracy_difference"]["low"] > 0 for r in runs)
    enhanced_beats_majority = sum(
        r["enhanced"]["accuracy"] > r["majority_guess_accuracy"] for r in runs)
    baseline_beats_majority = sum(
        r["baseline"]["accuracy"] > r["majority_guess_accuracy"] for r in runs)
    w.append("Across the four runs:")
    w.append("")
    w.append(f"- The enhanced model scored above the baseline in {above_baseline} of {len(runs)}. "
             f"The interval excluded zero in {excludes_zero} of {len(runs)}.")
    w.append(f"- The enhanced model beat the majority guess in {enhanced_beats_majority} of {len(runs)} "
             f"runs, the baseline in {baseline_beats_majority} of {len(runs)}.")
    w.append("- So the price-only baseline is itself no better than always guessing one direction. "
             "Adding sentiment did not change that by an amount these test sets can detect.")
    w.append("")
    if exploratory:
        w.append("One more run was added afterwards and is **exploratory only**. "
                 "It is not in the table above and can't change the headline:")
        w.append("")
        w.append("| Run | Test days | Majority guess | Baseline | Enhanced | Difference (95% interval) | Reading |")
        w.append("|---|---|---|---|---|---|---|")
        for run in exploratory:
            d = run["accuracy_difference"]
            lead = "a lead, not a finding" if (d["low"] > 0 or d["high"] < 0) else "no lead"
            w.append(f"| {run['label']} | {run['split']['test']} | {pct(run['majority_guess_accuracy'])} | "
                     f"{pct(run['baseline']['accuracy'])} | {pct(run['enhanced']['accuracy'])} | "
                     f"{points(d['difference'])} ({points(d['low'])} to {points(d['high'])}) | {lead} |")
        w.append("")
    w.append("## The verdict rule")
    w.append("")
    w.append("Fixed in advance on PHI-172: \"sentiment helps\" is claimed only if the enhanced model "
             "beats the baseline model with a 95% interval for the accuracy difference that excludes "
             "zero, **and** it beats always guessing the more common direction on the same test days. "
             "Anything else is reported as \"no measurable effect\". The rule is applied by "
             "`apply_verdict_rule` in `src/evaluation/comparison.py`, the same way for every run.")
    w.append("")
    w.append("The three comparison runs each change one thing. They are context for the headline. "
             "None of them replaces it, whatever they show.")
    w.append("")
    w.append("## How to read the numbers")
    w.append("")
    w.append("- **Row T predicts trading day T.** The *strict* target is \"T closes above T's own open\". "
             "The *loose* target is \"T closes above the previous close\".")
    w.append("- **What the model may see for day T:** FinBERT scores of titles dated before T, "
             "and prices up to the previous trading day's close. Nothing from day T itself.")
    w.append("- **Baseline and enhanced** are the same random forest. The baseline gets the 18 price "
             "features; the enhanced model gets those plus 10 sentiment features "
             "(12 and 22 in the exploratory run).")
    w.append("- **Majority guess:** the accuracy of always guessing whichever direction was more common "
             "in the test days. A model has to beat it to be worth anything.")
    w.append("- **Precision:** of the days the model called \"up\", the share that were up. "
             "**Recall:** of the days that were up, the share the model called \"up\". "
             "**F1:** one number combining the two.")
    w.append("- **AUC:** how well the model's probabilities rank up days above down days. "
             "0.5 is a coin toss, 1.0 is perfect.")
    w.append("- **Confusion matrix:** the four counts behind those figures.")
    w.append(f"- **The 95% interval** comes from paired resampling (a bootstrap). The test days are "
             f"redrawn with replacement {interval['n_resamples']:,} times (random seed {interval['seed']}). "
             f"Each time, both models are scored on the same redrawn days and the accuracy difference "
             f"is recorded. The interval runs from the 2.5th to the 97.5th percentile of those "
             f"differences. If it includes zero, the data can't tell the two models apart.")
    w.append("- **Feature importance** is the random forest's own measure of how much each input was "
             "used. It says nothing about whether using it helped.")
    w.append("")
    for number, run in enumerate(runs + exploratory, start=1):
        w.extend(run_section(run, number))

    number = len(all_runs) + 1
    w.append(f"## {number}. Company-naming titles: the keyword list")
    w.append("")
    w.append("A title \"names the company\" if it contains one of these as a whole word. "
             "Phrases match in any letter case; symbols match in the exact case shown. "
             "The list was fixed on 12 Nov 2026 before any result was computed "
             "(`company_keywords` in `configs/config.yaml`).")
    w.append("")
    w.append("| Ticker | Phrases | Symbols | Titles in the daily file | Of those, naming the company | "
             "Trading days | Days with news | Days with company-naming news |")
    w.append("|---|---|---|---|---|---|---|---|")
    for ticker, entry in scoring.items():
        a, k = entry["articles"], entry["company_keywords"]
        w.append(f"| {ticker} | {', '.join(k['phrases'])} | {', '.join(k['symbols'])} | "
                 f"{a['counted_in_daily_file']:,} | {a['counted_naming_the_company']:,} "
                 f"({pct(a['counted_naming_the_company'] / a['counted_in_daily_file'])}) | "
                 f"{a['trading_days_in_period']:,} | {a['days_with_news']:,} | "
                 f"{a['days_with_company_news']:,} |")
    w.append("")
    number += 1
    w.append(f"## {number}. Scoring")
    w.append("")
    w.append("Every title was scored by FinBERT (`ProsusAI/finbert`) alone, offline from the local "
             "cache, one title per call. The score is P(positive) minus P(negative). "
             "Each distinct title text is run through the model once.")
    w.append("")
    w.append("| Ticker | Source rows | Distinct titles scored | Scoring time | Same-date repeats removed | "
             "Dated on or after the last trading day | Feeding a day outside the period | Counted in the daily file |")
    w.append("|---|---|---|---|---|---|---|---|")
    for ticker, entry in scoring.items():
        a, s = entry["articles"], entry["scoring"]
        w.append(f"| {ticker} | {a['source_rows']:,} | {s['distinct_titles_scored']:,} | "
                 f"{s['seconds']:.0f} s ({s['distinct_titles_per_second']:.1f}/s) | "
                 f"{a['same_date_repeats_all_rows']:,} | {a['dated_on_or_after_last_trading_day']:,} | "
                 f"{a['feeds_a_day_outside_the_period']:,} | {a['counted_in_daily_file']:,} |")
    w.append("")
    w.append("Repeatability: each ticker was scored a second time and compared with the first run's "
             "saved per-article scores. The daily file is written to 6 decimal places.")
    w.append("")
    w.append("| Ticker | Rows compared | Largest score difference | Rows that differ | Daily file identical |")
    w.append("|---|---|---|---|---|")
    for ticker, entry in scoring.items():
        check = entry.get("repeat_check")
        if not check:
            w.append(f"| {ticker} | not run | | | |")
            continue
        w.append(f"| {ticker} | {check['rows_compared']:,} | {check['max_abs_score_difference']:.3e} | "
                 f"{check['rows_with_any_difference']:,} | {'yes' if check['daily_file_identical'] else 'NO'} |")
    w.append("")
    number += 1
    w.append(f"## {number}. Limits of these results")
    w.append("")
    head_range = headline["price_range"]
    w.append("- **The test window's prices are outside what the model was trained on** "
             "(found in the review of P2). The inputs include dollar-level prices: `prev_Open`, "
             "`prev_High`, `prev_Low`, `prev_Close` and the two moving averages. In the headline run "
             f"{headline['config']['ticker']}'s close was {head_range['train_close']['low']:.2f} to "
             f"{head_range['train_close']['high']:.2f} in the training period and "
             f"{head_range['test_close']['low']:.2f} to {head_range['test_close']['high']:.2f} in the "
             f"test window. **{head_range['test_days_above_train_max']} of {head_range['test_days']} "
             f"test days ({pct(head_range['share_above_train_max'])}) closed above the highest close "
             "in the training period.** A random forest can't reason beyond the range it was trained "
             "on, so on those days the price features carry little. That is a likely reason the "
             f"price-only baseline predicts \"up\" on only {pct(headline['baseline']['predicted_up_share'])} "
             "of test days and scores below the majority guess. Both models carry the same handicap, "
             "so the comparison between them is still fair. But the result is \"sentiment didn't help "
             "*this* model\", and this model is weak. Per run:")
    w.append("")
    w.extend("  " + line for line in price_range_table(all_runs))
    w.append("")
    w.append("- **Two tickers, one model, no tuning.** The random forest runs as configured. "
             "A different model or features might behave differently; that wasn't tested here.")
    w.append("- **\"No measurable effect\" is not \"no effect\".** With about 600 test days the "
             "interval is roughly 4 points either side, so a real effect smaller than that "
             "could not be seen.")
    w.append("- **Titles only.** Article text is mostly absent before 2021, so it isn't used.")
    w.append("- **Most KO-tagged titles aren't about Coca-Cola.** Comparison 2 shows the "
             "company-naming subset, on a smaller test set.")
    w.append("- **The date has no time of day.** Every article is held until the next trading day, "
             "which is safe but slow: news published before the open on its own date is used a day late.")
    w.append("- **The strict target leaves out the overnight move,** where much of a news reaction "
             "usually happens. Comparison 1 shows the loose target, which includes it but may also "
             "include news published after the previous close.")
    w.append("- **The test days are consecutive days of one stock,** so they aren't fully independent. "
             "The interval treats them as if they were, which makes it a little too narrow.")
    w.append("- **The seed is fixed** (random forest 42, resampling "
             f"{interval['seed']}). Robustness to other seeds wasn't measured.")
    w.append("")
    w.append("## Reproduce")
    w.append("")
    w.append("```bash")
    w.append("./.venv/Scripts/python tools/p2_results.py")
    w.append("```")
    w.append("")
    w.append("It needs `data/raw/fnspid/prices/KO.csv` and `NVDA.csv` (see `data/README.md`) "
             "and the committed daily score files in `data/processed/`.")
    w.append("")
    w.append("To check that every run still gives the numbers committed at a git revision, "
             "without writing anything:")
    w.append("")
    w.append("```bash")
    w.append("./.venv/Scripts/python tools/p2_results.py --compare-with HEAD")
    w.append("```")
    w.append("")
    return "\n".join(w)


def compare_with(revision, runs, settings):
    """Check every run in the committed data file against a fresh run of it."""
    committed = json.loads(git("show", f"{revision}:{settings['outputs']['data']}"))
    fresh = {run["id"]: run for run in runs}
    ignore = {"seconds"}
    failures = 0
    for old in committed["runs"]:
        new = fresh.get(old["id"])
        if new is None:
            print(f"  {old['id']}: MISSING from the fresh runs")
            failures += 1
            continue
        differing = [key for key in old
                     if key not in ignore and old[key] != new.get(key)]
        if differing:
            failures += 1
            print(f"  {old['id']}: DIFFERS in {differing}")
        else:
            print(f"  {old['id']}: identical "
                  f"({len([k for k in old if k not in ignore])} fields, "
                  "every number, date and feature importance)")
    added = [run_id for run_id in fresh
             if run_id not in {old["id"] for old in committed["runs"]}]
    if added:
        print(f"  not in {revision} (new): {added}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--compare-with", metavar="REVISION",
        help="write nothing; check every run against the data file at this git revision")
    args = parser.parse_args()

    settings = yaml.safe_load(SETTINGS_FILE.read_text(encoding="utf-8"))
    settings["interval"] = interval_settings(load_config("classification"))
    started = time.perf_counter()

    runs = []
    for spec in settings["runs"]:
        print(f"Running {spec['id']} ...")
        run = one_run(spec, settings)
        runs.append(run)
        d = run["accuracy_difference"]
        if run["exploratory"]:
            print("  (exploratory)")
        print(f"  test days {run['split']['test']}, majority {pct(run['majority_guess_accuracy'])}, "
              f"baseline {pct(run['baseline']['accuracy'])}, enhanced {pct(run['enhanced']['accuracy'])}, "
              f"difference {points(d['difference'])} ({points(d['low'])} to {points(d['high'])}) "
              f"-> {run['verdict']}")

    if args.compare_with:
        print(f"Comparing with {settings['outputs']['data']} at {args.compare_with}:")
        failures = compare_with(args.compare_with, runs, settings)
        if failures:
            raise SystemExit(f"STOP: {failures} run(s) differ from {args.compare_with}.")
        print("All committed runs reproduce exactly.")
        return

    usable = runs[0]["row_counts"]["modelling_rows"]
    if usable < settings["minimum_usable_days"]:
        raise SystemExit(
            f"STOP: the headline has {usable} usable days, fewer than "
            f"{settings['minimum_usable_days']}. Nothing written.")

    scoring_path = ROOT / settings["outputs"]["scoring_stats"]
    scoring = json.loads(scoring_path.read_text(encoding="utf-8"))

    payload = {
        "run_log": {
            "finished": datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")),
            "python": sys.version.split()[0],
            "seconds": round(time.perf_counter() - started, 2),
            "command": "./.venv/Scripts/python tools/p2_results.py",
        },
        "settings": settings,
        "runs": runs,
    }
    data_path = ROOT / settings["outputs"]["data"]
    data_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    report_path = ROOT / settings["outputs"]["report"]
    report_path.write_text(render(payload, scoring), encoding="utf-8", newline="\n")
    print(f"Wrote {report_path}")
    print(f"Wrote {data_path}")


if __name__ == "__main__":
    main()
