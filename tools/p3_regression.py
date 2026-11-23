"""Measure the price forecaster over several seeds and record the numbers.

    ./.venv/Scripts/python tools/p3_regression.py --label as-found

Trains the forecaster configured in ``configs/config.yaml`` once per seed in
``tools/p3_regression.yaml`` and scores each run on the test set in dollars,
next to the naive forecast (each of the next days = the last known close).
Before that it runs one seed twice, to check that a seed repeats.

``--label`` names the state of the pipeline being measured, and must match
``PIPELINE_STATE`` below, so a record can't be written under the wrong name:

  as-found   the pipeline with both AUD-004 leaks still in place (Phase B,
             written at commit 309a8cb; this code can no longer write it)
  honest     the pipeline after the leaks are fixed (Phase C)

Writes one JSON file per label (see the YAML), holding every number plus a
run log: git commit, dirty flag, the price file's hash, config, seeds,
runtime and date.

The forecaster's data is the cached IBM price file only. If it is missing
this tool stops; it never downloads.
"""
import argparse
import datetime
import hashlib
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
from src.config.paths import SEQUENCE_CACHE_DIR  # noqa: E402
from src.evaluation.regression_metrics import to_dollars  # noqa: E402

SETTINGS_FILE = Path(__file__).with_suffix(".yaml")

# The state of the pipeline this code measures. Phase C changed it to
# "honest" in the same commit that fixed the leaks. The as-found record was
# written by this tool at commit 309a8cb (Phase B) and can't be rewritten
# from here; check out that commit to reproduce it.
PIPELINE_STATE = "honest"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def price_file(cfg):
    return Path(SEQUENCE_CACHE_DIR) / f"{cfg.TICKER}_{cfg.START_DATE}_{cfg.END_DATE}.csv"


def load_data(cfg):
    """Load the forecaster's data from the cached price file. Never downloads."""
    path = price_file(cfg)
    if not path.exists():
        raise SystemExit(
            f"STOP: the cached price file is missing: {path}. "
            "This tool does not download. Nothing written.")
    from src.data.loader import load_and_process_data

    return load_and_process_data(
        cfg.TICKER, cfg.START_DATE, cfg.END_DATE,
        n_steps=cfg.N_STEPS, feature_columns=cfg.FEATURE_COLUMNS,
        lookup_step=cfg.LOOKUP_STEP, test_size=cfg.TEST_SIZE,
        validation_size=cfg.VALIDATION_SIZE,
        split_leftover=cfg.SPLIT_LEFTOVER)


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
        # So Phase D can check that the as-found and the honest runs were
        # scored on the same test samples.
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


def same_test_samples(settings, description):
    """Stop unless the test samples are the ones the as-found record scored."""
    as_found_path = ROOT / settings["outputs"]["as-found"]
    as_found = json.loads(as_found_path.read_text(encoding="utf-8"))["data"]
    same_days = (description["test_sample_first_target_days"]
                 == as_found["test_sample_first_target_days"])
    ours = np.array(description["test_targets_dollars"])
    theirs = np.array(as_found["test_targets_dollars"])
    largest = (float(np.abs(ours - theirs).max())
               if ours.shape == theirs.shape else float("inf"))
    # The two records reach dollars through different scalers, so the targets
    # agree to rounding, not to the last digit.
    if not same_days or largest > 1e-3:
        raise SystemExit(
            "STOP: the test samples differ from the as-found record "
            f"(same target days: {same_days}; largest target difference "
            f"${largest:.6f}). Nothing written.")
    return {
        "compared_with": settings["outputs"]["as-found"],
        "same_first_target_days": True,
        "test_samples": len(description["test_sample_first_target_days"]),
        "largest_target_difference_dollars": largest,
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
    parser.add_argument("--label", required=True, choices=["as-found", "honest"],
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
    test_sample_check = same_test_samples(settings, description)
    print(f"  test samples: the same {test_sample_check['test_samples']} as the "
          "as-found record")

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
            "command": f"./.venv/Scripts/python tools/p3_regression.py --label {args.label}",
        },
        "inputs": {
            "price_file": str(price_file(cfg).relative_to(ROOT)).replace("\\", "/"),
            "price_file_sha256": sha256_file(price_file(cfg)),
        },
        "config": {key.lower(): (list(value) if isinstance(value, tuple) else value)
                   for key, value in sorted(vars(cfg).items())},
        "settings": settings,
        "data": description,
        "test_sample_check": test_sample_check,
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
