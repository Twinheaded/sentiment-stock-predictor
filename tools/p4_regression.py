"""Measure the price forecaster over several seeds and record the numbers.

    ./.venv/Scripts/python tools/p4_regression.py --label honest

Trains the forecaster configured in ``configs/config.yaml`` once per seed in
``tools/p4_regression.yaml`` and scores each run on the test set in dollars,
next to the naive forecast (each of the next days = the last known close).
Before that it runs one seed twice, to check that a seed repeats.

The forecaster's data is the committed FNSPID price file
``data/raw/fnspid/prices/IBM.csv`` with the one repair the config describes
(``price_repair``). Nothing is downloaded.

``--label`` names the state of the pipeline being measured, and must match
``PIPELINE_STATE`` below, so a record can't be written under the wrong name:

  honest     the pipeline as it is now, with no test-set leakage
  as-found   the pipeline with both AUD-004 leaks, as it was at commit
             309a8cb. This code can't write that record. It is written by
             that commit's own tool, run unchanged in a separate worktree on
             the same repaired prices (see docs/analysis/p4-regression.md).

Writes ``docs/analysis/p4-regression-honest.json``: every number plus a run
log (git commit, dirty flag, the price file's hash, config, seeds, runtime
and date). ``tools/p4_report.py`` turns the two records into the report and
stops if they were not scored on the same test samples.

P3's records (``p3-regression-*.json``) were measured on a cached yfinance
file and stay as they are. This tool never touches them.
"""
import argparse
import datetime
import json
import os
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
from src.data.prices import sha256_file  # noqa: E402
from src.evaluation.regression_metrics import to_dollars  # noqa: E402

SETTINGS_FILE = Path(__file__).with_suffix(".yaml")

# The state of the pipeline this code measures.
PIPELINE_STATE = "honest"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def price_file(cfg):
    return Path(cfg.PRICE_FILE)


def load_data(cfg):
    """Load the forecaster's data from the committed price file."""
    path = price_file(cfg)
    if not path.exists():
        raise SystemExit(
            f"STOP: the price file is missing: {path}. Nothing written.")
    from src.data.loader import load_and_process_data

    return load_and_process_data(
        cfg.PRICE_FILE, cfg.START_DATE, cfg.END_DATE,
        n_steps=cfg.N_STEPS, feature_columns=cfg.FEATURE_COLUMNS,
        lookup_step=cfg.LOOKUP_STEP, test_size=cfg.TEST_SIZE,
        validation_size=cfg.VALIDATION_SIZE,
        split_leftover=cfg.SPLIT_LEFTOVER,
        price_repair=cfg.PRICE_REPAIR)


def describe_repair(cfg, data):
    """What the price repair did to the rows the forecaster reads."""
    repair = cfg.PRICE_REPAIR
    if not repair:
        return {"applied": False}
    index = data["df"].index
    early = index < np.datetime64(repair["before_date"])
    return {
        "applied": True,
        "file_sha256": repair["file_sha256"],
        "before_date": repair["before_date"],
        "factor": repair["factor"],
        "divided": list(repair["divide"]),
        "multiplied": list(repair["multiply"]),
        "rows_repaired_in_the_period": int(early.sum()),
        "rows_in_the_period": int(len(index)),
        "first_repaired_day": str(index[early][0].date()) if early.any() else None,
        "last_repaired_day": str(index[early][-1].date()) if early.any() else None,
    }


def describe_data(cfg, data):
    """Row and sample counts, the test window, and the close's ranges."""
    close_scaler = data["scalers"]["Close"]
    n_train, n_val, n_test = (len(data["X_train"]), len(data["X_val"]),
                              len(data["X_test"]))
    samples = len(data["sample_target_dates"])
    rows_used = data["rows_used"]                 # rows left after the warm-up
    train_stop = data["split"]["train"][1]
    test_start = data["split"]["test"][0]

    raw = data["df"]
    close = raw["Close"].to_numpy(dtype="float64")[-rows_used:]
    dates = raw.index[-rows_used:]

    # Rows up to the last training sample's last target day: the rows the
    # scalers are fit on.
    training_rows = close[: data["scaler_fit_rows"]]
    # Every close a test sample is asked to predict.
    test_targets = to_dollars(data["y_test"], close_scaler)
    first_target_row = test_start + cfg.N_STEPS
    target_rows = close[first_target_row:]

    above = int((test_targets > training_rows.max()).sum())
    return {
        "price_rows": int(len(raw)),
        "rows_after_indicator_warm_up": int(rows_used),
        "samples": int(samples),
        "train_samples": int(n_train),
        "validation_samples": int(n_val),
        "test_samples": int(n_test),
        "split": {part: list(bounds) for part, bounds in data["split"].items()},
        "gap_samples_at_each_boundary": int(data["gap"]),
        "samples_given_up_to_the_gaps": int(samples - n_train - n_val - n_test),
        "split_leftover": cfg.SPLIT_LEFTOVER,
        "sequence_days": int(cfg.N_STEPS),
        "forecast_days": int(cfg.LOOKUP_STEP),
        "early_stopping_watches": "the validation set",
        "scaler_fit_on": (f"the first {data['scaler_fit_rows']} rows: up to the "
                          "last training sample's last target day"),
        "scaler_fit_rows": int(data["scaler_fit_rows"]),
        "scaled_test_target_range": [float(data["y_test"].min()),
                                     float(data["y_test"].max())],
        "test_window": {
            "first_sample_first_target_day": str(np.datetime64(data["test_dates"][0], "D")),
            "last_sample_first_target_day": str(np.datetime64(data["test_dates"][-1], "D")),
            "first_target_day": str(dates[first_target_row].date()),
            "last_target_day": str(dates[-1].date()),
        },
        "close_range": {
            "training_rows": {
                "rows": int(len(training_rows)),
                "from": str(dates[0].date()),
                "to": str(dates[data["scaler_fit_rows"] - 1].date()),
                "low": float(training_rows.min()),
                "high": float(training_rows.max()),
            },
            "test_target_rows": {
                "rows": int(len(target_rows)),
                "low": float(target_rows.min()),
                "high": float(target_rows.max()),
            },
            "test_targets_above_training_high": above,
            "test_targets": int(test_targets.size),
            "share_above_training_high": above / test_targets.size,
        },
        # So the report tool can check that the as-found and the honest runs
        # were scored on the same test samples.
        "test_sample_first_target_days": [
            str(np.datetime64(d, "D")) for d in data["test_dates"]],
        "test_targets_dollars": np.round(test_targets, 4).tolist(),
    }


def one_seed(cfg, data, seed):
    """Train with one seed and score it on the test set."""
    from src.models.forecaster import (
        evaluate_forecaster,
        settings_from_config,
        train_forecaster,
    )

    started = time.perf_counter()
    # Early stopping watches the validation set. The test set is only scored.
    model, record = train_forecaster(
        data["X_train"], data["y_train"], data["X_val"], data["y_val"],
        verbose=0, **settings_from_config(cfg, seed=seed))
    evaluation = evaluate_forecaster(
        model, data["X_test"], data["y_test"],
        cfg.FEATURE_COLUMNS, data["scalers"]["Close"])
    predictions = to_dollars(
        model.predict(data["X_test"], verbose=0), data["scalers"]["Close"])
    run = {
        "seed": int(seed),
        "epochs_run": record["epochs_run"],
        "kept_weights_from_epoch": record["kept_weights_from_epoch"],
        "val_loss": record["val_loss"],
        "test": evaluation["model"],
        "seconds": round(time.perf_counter() - started, 2),
    }
    return run, evaluation["naive"], predictions


def repeat_check(cfg, data, seed):
    """Run one seed twice and say whether the two runs agree."""
    first, _, first_pred = one_seed(cfg, data, seed)
    second, _, second_pred = one_seed(cfg, data, seed)
    gap = float(np.abs(first_pred - second_pred).max())
    return {
        "seed": int(seed),
        "identical": bool(np.array_equal(first_pred, second_pred)
                          and first["test"] == second["test"]
                          and first["epochs_run"] == second["epochs_run"]),
        "largest_prediction_difference_dollars": gap,
        "test_mae": [first["test"]["mae"], second["test"]["mae"]],
        "test_rmse": [first["test"]["rmse"], second["test"]["rmse"]],
        "epochs_run": [first["epochs_run"], second["epochs_run"]],
    }


def summarise(runs, naive):
    """Mean and range over the seeds, and the pre-declared claim."""
    def spread(values):
        return {"mean": float(np.mean(values)), "low": float(np.min(values)),
                "high": float(np.max(values))}

    mae = [run["test"]["mae"] for run in runs]
    beats = [value < naive["mae"] for value in mae]
    return {
        "test_mae": spread(mae),
        "test_rmse": spread([run["test"]["rmse"] for run in runs]),
        "test_mae_by_day": [
            spread([run["test"]["mae_by_day"][day] for run in runs])
            for day in range(naive["forecast_days"])],
        "test_rmse_by_day": [
            spread([run["test"]["rmse_by_day"][day] for run in runs])
            for day in range(naive["forecast_days"])],
        "epochs_run": spread([run["epochs_run"] for run in runs]),
        # PHI-173's rule: "beats the naive forecast" only if the test MAE is
        # lower than the naive forecast's on ALL the seeds.
        "seeds_with_mae_below_naive": int(sum(beats)),
        "beats_naive_on_all_seeds": bool(all(beats)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, choices=["honest", "as-found"],
                        help="the state of the pipeline being measured")
    args = parser.parse_args()
    if args.label != PIPELINE_STATE:
        raise SystemExit(
            f"STOP: this code measures the {PIPELINE_STATE!r} pipeline, so it "
            f"can't write the {args.label!r} record. Nothing written.")

    settings = yaml.safe_load(SETTINGS_FILE.read_text(encoding="utf-8"))
    cfg = load_config("regression")
    started = time.perf_counter()

    data = load_data(cfg)
    description = describe_data(cfg, data)
    print(f"{cfg.TICKER} {cfg.START_DATE} to {cfg.END_DATE}: "
          f"{description['price_rows']} rows, {description['samples']} samples, "
          f"{description['train_samples']} train / "
          f"{description['validation_samples']} validation / "
          f"{description['test_samples']} test")
    repair = describe_repair(cfg, data)
    if repair["applied"]:
        print(f"  price repair: {repair['rows_repaired_in_the_period']} rows before "
              f"{repair['before_date']} rescaled by {repair['factor']}")

    print(f"Repeat check: seed {settings['repeat_seed']} twice ...")
    repeat = repeat_check(cfg, data, settings["repeat_seed"])
    print(f"  identical: {repeat['identical']} (largest prediction difference "
          f"${repeat['largest_prediction_difference_dollars']:.6f})")

    runs, naive = [], None
    for seed in settings["seeds"]:
        run, naive, _ = one_seed(cfg, data, seed)
        runs.append(run)
        print(f"  seed {seed}: test MAE ${run['test']['mae']:.2f}, "
              f"RMSE ${run['test']['rmse']:.2f}, stopped after "
              f"{run['epochs_run']} epochs ({run['seconds']} s)")
    summary = summarise(runs, naive)
    print(f"  naive forecast: MAE ${naive['mae']:.2f}, RMSE ${naive['rmse']:.2f}")
    print(f"  mean of {len(runs)} seeds: MAE ${summary['test_mae']['mean']:.2f} "
          f"(${summary['test_mae']['low']:.2f} to ${summary['test_mae']['high']:.2f}); "
          f"below the naive forecast on {summary['seeds_with_mae_below_naive']} "
          f"of {len(runs)} seeds")

    import tensorflow as tf

    payload = {
        "label": args.label,
        "run_log": {
            "finished": datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")),
            "python": sys.version.split()[0],
            "tensorflow": tf.__version__,
            "TF_ENABLE_ONEDNN_OPTS": os.environ.get("TF_ENABLE_ONEDNN_OPTS", "(not set)"),
            "seconds": round(time.perf_counter() - started, 2),
            "command": f"./.venv/Scripts/python tools/p4_regression.py --label {args.label}",
        },
        "inputs": {
            "price_file": str(price_file(cfg).relative_to(ROOT)).replace("\\", "/"),
            "price_file_sha256": sha256_file(price_file(cfg)),
            "price_repair": repair,
        },
        "config": {key.lower(): (list(value) if isinstance(value, tuple) else value)
                   for key, value in sorted(vars(cfg).items())},
        "settings": settings,
        "data": description,
        "repeat_check": repeat,
        "naive_forecast": naive,
        "runs": runs,
        "summary": summary,
    }
    out_path = ROOT / settings["outputs"][args.label]
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
