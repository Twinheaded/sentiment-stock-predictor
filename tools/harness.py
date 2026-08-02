"""M3a Phase 0 - behaviour baseline capture / compare.

Gitignored throwaway. Two modes:

    python .baseline/harness.py capture <outdir>
    python .baseline/harness.py compare <dirA> <dirB>

Captures the artifacts the M3a brief asks for: merged feature matrix, the
train/val/test splits, predictions, reported metrics, sentiment-derived
columns, plus the regression sequence pipeline. Also records every CSV path
actually read at runtime (instrumented, not inferred) so we can prove which
data_cache copy the runtime loads.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "regression_model_predict_stock_price"))

PY = sys.executable


# --------------------------------------------------------------------------
# capture
# --------------------------------------------------------------------------

def _instrument_read_csv(sink):
    """Record the absolute path of every CSV the runtime actually reads."""
    original = pd.read_csv

    def logging_read_csv(path, *args, **kwargs):
        try:
            sink.append(os.path.abspath(str(path)))
        except Exception:
            pass
        return original(path, *args, **kwargs)

    pd.read_csv = logging_read_csv
    return original


def capture(outdir):
    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def save_json(name, obj):
        (out / name).write_text(
            json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )

    def save_npy(name, arr):
        np.save(out / name, np.asarray(arr))

    timings = {}
    reads = []
    original_read_csv = _instrument_read_csv(reads)

    try:
        # -- 1. end-to-end CLI stdout (the reported metrics live here) -------
        t0 = time.perf_counter()
        proc = subprocess.run(
            [PY, "main.py", "train-models"],
            cwd=ROOT, capture_output=True, timeout=1800,
        )
        timings["cli_train_models_sec"] = round(time.perf_counter() - t0, 2)
        (out / "cli_train_models_stdout.txt").write_bytes(proc.stdout)
        (out / "cli_train_models_exit.txt").write_text(str(proc.returncode))

        # -- 2. classification internals (same calls main.py makes) ---------
        t0 = time.perf_counter()
        import sentiment_config as cfg
        from feature_engineering import StockFeatureEngineer, load_and_merge_data
        from classification_models import StockClassifier

        merged = load_and_merge_data(
            stock_ticker=cfg.TICKER,
            start_date=cfg.START_DATE,
            end_date=cfg.END_DATE,
            stock_cache_file=cfg.STOCK_DATA_FILE,
            sentiment_file=cfg.DAILY_SENTIMENT_FILE,
        )
        merged.to_csv(out / "clf_merged.csv", index=False)

        engineer = StockFeatureEngineer(prediction_horizon=cfg.PREDICTION_HORIZON)
        data = engineer.prepare_modeling_data(
            merged, test_size=cfg.TEST_SIZE,
            validation_size=cfg.VALIDATION_SIZE, scale=True,
        )
        for key in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"):
            save_npy(f"clf_{key}.npy", data[key])
        save_json("clf_feature_names.json", data["feature_names"])

        # baseline/enhanced feature split, exactly as main.py derives it
        sentiment_feats = [
            f for f in data["feature_names"]
            if any(s in f.lower() for s in cfg.SENTIMENT_KEYWORDS)
        ]
        baseline_feats = [f for f in data["feature_names"] if f not in sentiment_feats]
        baseline_idx = [
            i for i, f in enumerate(data["feature_names"]) if f in baseline_feats
        ]
        save_json("clf_feature_split.json", {
            "sentiment_removed": sentiment_feats,
            "baseline_kept": baseline_feats,
        })

        metrics = {}
        for tag, xtr, xva, xte in (
            ("baseline", data["X_train"][:, baseline_idx],
             data["X_val"][:, baseline_idx], data["X_test"][:, baseline_idx]),
            ("enhanced", data["X_train"], data["X_val"], data["X_test"]),
        ):
            model = StockClassifier(model_type=cfg.MODEL_TYPE)
            model.create_model(handle_imbalance=True, **cfg.MODEL_PARAMS)
            model.train(xtr, data["y_train"], xva, data["y_val"], verbose=False)
            save_npy(f"clf_{tag}_pred.npy", model.predict(xte))
            save_npy(f"clf_{tag}_proba.npy", model.predict_proba(xte))
            result = model.evaluate(xte, data["y_test"], set_name=tag)
            cm = result.pop("confusion_matrix", None)
            if cm is not None:
                save_npy(f"clf_{tag}_confusion.npy", cm)
            metrics[tag] = {k: float(v) for k, v in result.items()}
            if model.feature_importance is not None:
                save_npy(f"clf_{tag}_importance.npy", model.feature_importance)
        save_json("clf_metrics.json", metrics)
        timings["clf_internals_sec"] = round(time.perf_counter() - t0, 2)

        # -- 3. regression sequence pipeline (deterministic core) -----------
        t0 = time.perf_counter()
        import config as rcfg
        from data_processor import load_and_process_data

        rdata = load_and_process_data(
            rcfg.TICKER, rcfg.START_DATE, rcfg.END_DATE,
            n_steps=rcfg.N_STEPS, feature_columns=rcfg.FEATURE_COLUMNS,
            lookup_step=rcfg.LOOKUP_STEP, split_by_date=rcfg.SPLIT_BY_DATE,
            shuffle=rcfg.SHUFFLE,
        )
        for key in ("X_train", "y_train", "X_test", "y_test"):
            save_npy(f"reg_{key}.npy", rdata[key])
        save_npy("reg_test_dates.npy", rdata["test_dates"].astype("datetime64[ns]"))
        save_json("reg_scaler_params.json", {
            col: {"data_min": np.asarray(s.data_min_).tolist(),
                  "data_max": np.asarray(s.data_max_).tolist()}
            for col, s in rdata["scalers"].items()
        })
        timings["reg_data_sec"] = round(time.perf_counter() - t0, 2)

        # -- 4. regression end-to-end (stochastic: unseeded GRU training) ---
        t0 = time.perf_counter()
        env = {k: v for k, v in os.environ.items()}
        env["MPLBACKEND"] = "Agg"
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        env["TF_ENABLE_ONEDNN_OPTS"] = "0"
        rproc = subprocess.run(
            [PY, "-m", "regression_model_predict_stock_price.regression_main", "predict"],
            cwd=ROOT, capture_output=True, env=env, timeout=1800,
        )
        timings["cli_regression_predict_sec"] = round(time.perf_counter() - t0, 2)
        (out / "cli_regression_exit.txt").write_text(str(rproc.returncode))
        # strip keras progress-bar/timing lines: pure wall-clock noise
        text = rproc.stdout.decode("utf-8", "replace")
        kept = [ln for ln in text.splitlines()
                if "━" not in ln and "ms/step" not in ln and "s/step" not in ln]
        (out / "cli_regression_stdout_filtered.txt").write_text(
            "\n".join(kept), encoding="utf-8")

    finally:
        pd.read_csv = original_read_csv

    save_json("runtime_csv_reads.json", sorted(set(reads)))
    save_json("timings.json", timings)

    # manifest of content hashes
    manifest = {}
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    save_json("manifest.json", manifest)
    print(f"captured -> {out}")


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------

# artifacts whose content is wall-clock/stochastic by nature
NOISY = {"timings.json", "manifest.json", "cli_regression_stdout_filtered.txt"}


def compare(dir_a, dir_b):
    a, b = Path(dir_a).resolve(), Path(dir_b).resolve()
    names = sorted({p.name for p in a.iterdir()} | {p.name for p in b.iterdir()})
    identical, differing, missing = [], [], []

    for name in names:
        pa, pb = a / name, b / name
        if not pa.exists() or not pb.exists():
            missing.append(name)
            continue
        if name == "manifest.json":
            continue
        if pa.read_bytes() == pb.read_bytes():
            identical.append(name)
            continue
        detail = ""
        if name.endswith(".npy"):
            try:
                xa, xb = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
                if xa.shape != xb.shape:
                    detail = f"shape {xa.shape} vs {xb.shape}"
                elif np.issubdtype(xa.dtype, np.number):
                    delta = np.abs(xa.astype(float) - xb.astype(float))
                    detail = f"max|delta|={delta.max():.3e} mean|delta|={delta.mean():.3e}"
            except Exception as exc:
                detail = f"unreadable: {exc}"
        differing.append(f"{name}  {detail}".rstrip())

    print(f"=== compare {a.name} vs {b.name} ===")
    print(f"IDENTICAL ({len(identical)}):")
    for n in identical:
        print(f"   = {n}")
    print(f"DIFFERING ({len(differing)}):")
    for n in differing:
        print(f"   ! {n}")
    if missing:
        print(f"MISSING ON ONE SIDE ({len(missing)}):")
        for n in missing:
            print(f"   ? {n}")
    noisy_diffs = [d for d in differing if d.split()[0] in NOISY]
    real_diffs = [d for d in differing if d.split()[0] not in NOISY]
    print(f"\nSUMMARY: {len(identical)} identical, "
          f"{len(real_diffs)} differing (excl. known-noisy), "
          f"{len(noisy_diffs)} noisy-by-design")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    if sys.argv[1] == "capture":
        capture(sys.argv[2])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
