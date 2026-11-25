"""Behaviour baseline capture / compare (M3a).

Two modes:

    python tools/harness.py capture <outdir>
    python tools/harness.py compare <dirA> <dirB>

Captures the artifacts the refactor is measured against: the merged feature
matrix, train/val/test splits, predictions, reported metrics, and the
regression sequence pipeline. Also records every CSV path actually read at
runtime (instrumented, not inferred).

RESTRUCTURE RESILIENCE
----------------------
The primary gate is the CLI (`main.py`), which is layout-independent.

Everything deeper is resolved *by symbol*, not by hardcoded module path: the
harness asks "which module exports StockClassifier?" rather than "import
classification_models". Module hints are tried first, then a package walk.
Whatever resolves is written to ``resolution.json`` in every capture, so a
fallback can never silently hide a broken new path -- you can always see
exactly which module each symbol came from.
"""
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# Repo root first; legacy top-level dirs only while they still exist.
for _p in (ROOT, ROOT / "regression_model_predict_stock_price"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Modules never worth walking into: entry points and heavy DL imports.
_WALK_EXCLUDE_NAMES = {"main", "regression_main", "ensemble", "harness", "conftest"}
_WALK_EXCLUDE_PARTS = {
    "phil_venv", "venv", ".venv", ".baseline", ".git", "tools", "tests",
    "__pycache__", "notebooks", "docs",
}

# symbol -> ordered module hints (new layout first, legacy last)
_HINTS = {
    "StockFeatureEngineer": ["src.features.engineering", "src.features.feature_engineering",
                             "feature_engineering"],
    "load_and_merge_data": ["src.features.engineering", "src.features.feature_engineering",
                            "feature_engineering"],
    "StockClassifier": ["src.models.classification", "classification_models"],
    "load_and_process_data": ["src.data.loader", "src.data.data_processor", "data_processor"],
    # config modules identified by a distinctive constant each defines
    "SENTIMENT_KEYWORDS": ["configs.sentiment", "src.config.sentiment", "sentiment_config"],
    "N_STEPS": ["configs.regression", "src.config.regression", "config"],
}

# Regression entry point. Consolidation changes the INVOCATION CONTRACT, not
# just a module path: once the pipeline becomes a subcommand of main.py there
# is no module for find_spec to follow. So the consolidated form is probed by
# asking the CLI what verbs it offers (`main.py --help`), and only the legacy
# forms fall back to find_spec.
_REG_CLI_SUBCOMMAND = "regression-predict"

_REG_CLI_LEGACY = [
    ("src.models.regression_main", ["-m", "src.models.regression_main", "predict"]),
    ("regression_model_predict_stock_price.regression_main",
     ["-m", "regression_model_predict_stock_price.regression_main", "predict"]),
]

_RESOLUTION = {}


def _walk_module_names():
    for base in (ROOT / "src", ROOT):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            parts = path.relative_to(ROOT).parts
            if any(p in _WALK_EXCLUDE_PARTS for p in parts):
                continue
            if path.stem in _WALK_EXCLUDE_NAMES or path.stem == "__init__":
                continue
            yield ".".join(path.relative_to(ROOT).with_suffix("").parts)


def resolve(symbol):
    """Return `symbol`, locating whichever module currently exports it."""
    tried = []
    for name in list(_HINTS.get(symbol, [])) + list(_walk_module_names()):
        if name in tried:
            continue
        tried.append(name)
        try:
            module = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(module, symbol):
            _RESOLUTION[symbol] = name
            return getattr(module, symbol)
    raise ImportError(f"could not resolve {symbol!r}; tried {tried[:12]}")


def resolve_module(symbol):
    """Resolve the *module* that exports `symbol` (for config objects)."""
    resolve(symbol)
    return importlib.import_module(_RESOLUTION[symbol])


def resolve_config(namespace, probe_symbol):
    """Return the config object for `namespace`.

    Prefers the unified loader (``src.config.loader.load_config``). Falls back
    to the per-namespace Python config module, located via `probe_symbol` --
    which is how config was shaped before the Phase 3 collapse, and is what
    lets this harness still measure pre-Phase-3 commits.

    Which path was taken is recorded in resolution.json, so a fallback can
    never silently stand in for a broken loader.

    A MISSING loader falls back (expected pre-collapse). A loader that exists
    but raises is allowed to propagate -- that is a real failure, not a reason
    to quietly use the old path.
    """
    try:
        loader = importlib.import_module("src.config.loader")
    except (ImportError, ModuleNotFoundError):
        loader = None

    if loader is not None:
        cfg = loader.load_config(namespace)
        _RESOLUTION[f"config:{namespace}"] = f"src.config.loader({namespace})"
        return cfg

    cfg = resolve_module(probe_symbol)
    _RESOLUTION[f"config:{namespace}"] = (
        f"module-fallback:{_RESOLUTION[probe_symbol]}")
    return cfg


def select_regression_cli(env):
    """Return argv for running the regression pipeline, newest form first.

    The consolidated CLI is detected by asking `main.py --help` whether it
    advertises the subcommand -- argparse lists its choices there, so this
    needs no knowledge of main.py's internals and runs no pipeline work.
    Legacy `-m module` forms are probed with find_spec as before.

    Records the winner in resolution.json so a fallback to the old invocation
    can never silently stand in for a broken consolidated CLI.
    """
    try:
        helped = subprocess.run([PY, "main.py", "--help"], cwd=ROOT,
                                capture_output=True, timeout=600, env=env)
        advertised = (helped.stdout + helped.stderr).decode("utf-8", "replace")
        if _REG_CLI_SUBCOMMAND in advertised:
            _RESOLUTION["regression_cli"] = f"main.py {_REG_CLI_SUBCOMMAND}"
            return ["main.py", _REG_CLI_SUBCOMMAND]
    except (OSError, subprocess.SubprocessError):
        pass

    for probe, argv in _REG_CLI_LEGACY:
        try:
            if importlib.util.find_spec(probe) is not None:
                _RESOLUTION["regression_cli"] = f"legacy-fallback:-m {probe}"
                return argv
        except (ImportError, ModuleNotFoundError, ValueError):
            continue

    raise RuntimeError("no regression entry point found")


def _instrument_read_csv(sink):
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
            json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")

    def save_npy(name, arr):
        np.save(out / name, np.asarray(arr))

    timings = {}
    reads = []
    original_read_csv = _instrument_read_csv(reads)

    try:
        # -- 1. PRIMARY GATE: end-to-end CLI stdout (layout-independent) ----
        t0 = time.perf_counter()
        proc = subprocess.run([PY, "main.py", "train-models"],
                              cwd=ROOT, capture_output=True, timeout=1800)
        timings["cli_train_models_sec"] = round(time.perf_counter() - t0, 2)
        (out / "cli_train_models_stdout.txt").write_bytes(proc.stdout)
        (out / "cli_train_models_exit.txt").write_text(str(proc.returncode))

        # -- 2. classification internals -----------------------------------
        t0 = time.perf_counter()
        cfg = resolve_config("classification", "SENTIMENT_KEYWORDS")
        StockFeatureEngineer = resolve("StockFeatureEngineer")
        load_and_merge_data = resolve("load_and_merge_data")
        StockClassifier = resolve("StockClassifier")

        # P2 (PHI-172): the classification path reads FNSPID prices and the
        # daily FinBERT score file; the engineer takes a target and lag depth.
        merged = load_and_merge_data(
            price_file=cfg.PRICE_FILE, sentiment_file=cfg.DAILY_SENTIMENT_FILE,
            start_date=cfg.START_DATE, end_date=cfg.END_DATE,
            article_filter=cfg.ARTICLE_FILTER,
        )
        merged.to_csv(out / "clf_merged.csv", index=False)

        engineer = StockFeatureEngineer(
            target=cfg.TARGET, lags=cfg.LAG_DAYS,
            exclude_features=cfg.EXCLUDE_FEATURES)
        data = engineer.prepare_modeling_data(
            merged, test_size=cfg.TEST_SIZE,
            validation_size=cfg.VALIDATION_SIZE, scale=True,
            split_leftover=cfg.SPLIT_LEFTOVER)
        for key in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"):
            save_npy(f"clf_{key}.npy", data[key])
        save_npy("clf_test_dates.npy",
                 data["dates_test"].to_numpy().astype("datetime64[ns]"))
        save_json("clf_feature_names.json", data["feature_names"])
        save_json("clf_row_counts.json", data["row_counts"])

        sentiment_feats = [f for f in data["feature_names"]
                           if any(s in f.lower() for s in cfg.SENTIMENT_KEYWORDS)]
        baseline_feats = [f for f in data["feature_names"] if f not in sentiment_feats]
        baseline_idx = [i for i, f in enumerate(data["feature_names"])
                        if f in baseline_feats]
        save_json("clf_feature_split.json",
                  {"sentiment_removed": sentiment_feats, "baseline_kept": baseline_feats})

        metrics = {}
        for tag, xtr, xva, xte in (
            ("baseline", data["X_train"][:, baseline_idx],
             data["X_val"][:, baseline_idx], data["X_test"][:, baseline_idx]),
            ("enhanced", data["X_train"], data["X_val"], data["X_test"]),
        ):
            model = StockClassifier(model_type=cfg.MODEL_TYPE)
            # P3 (PHI-173): one settings block per model type (AUD-016).
            model.create_model(handle_imbalance=True,
                               **(cfg.MODEL_PARAMS.get(cfg.MODEL_TYPE) or {}))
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

        # -- 3. regression sequence pipeline (deterministic core) ----------
        t0 = time.perf_counter()
        rcfg = resolve_config("regression", "N_STEPS")
        load_and_process_data = resolve("load_and_process_data")

        rdata = load_and_process_data(
            rcfg.PRICE_FILE, rcfg.START_DATE, rcfg.END_DATE,
            n_steps=rcfg.N_STEPS, feature_columns=rcfg.FEATURE_COLUMNS,
            lookup_step=rcfg.LOOKUP_STEP, test_size=rcfg.TEST_SIZE,
            validation_size=rcfg.VALIDATION_SIZE,
            split_leftover=rcfg.SPLIT_LEFTOVER,
            price_repair=rcfg.PRICE_REPAIR)
        # P3 (PHI-173): the forecaster has a validation set since Phase C.
        for key in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"):
            save_npy(f"reg_{key}.npy", rdata[key])
        save_npy("reg_test_dates.npy", rdata["test_dates"].astype("datetime64[ns]"))
        save_json("reg_scaler_params.json", {
            col: {"data_min": np.asarray(s.data_min_).tolist(),
                  "data_max": np.asarray(s.data_max_).tolist()}
            for col, s in rdata["scalers"].items()})
        timings["reg_data_sec"] = round(time.perf_counter() - t0, 2)

        # -- 4. regression end-to-end (stochastic: unseeded GRU) -----------
        t0 = time.perf_counter()
        env = {k: v for k, v in os.environ.items()}
        env["MPLBACKEND"] = "Agg"
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        env["TF_ENABLE_ONEDNN_OPTS"] = "0"

        argv = select_regression_cli(env)

        rproc = subprocess.run([PY] + argv, cwd=ROOT, capture_output=True,
                               env=env, timeout=1800)
        timings["cli_regression_predict_sec"] = round(time.perf_counter() - t0, 2)
        (out / "cli_regression_exit.txt").write_text(str(rproc.returncode))
        text = rproc.stdout.decode("utf-8", "replace")
        kept = [ln for ln in text.splitlines()
                if "━" not in ln and "ms/step" not in ln and "s/step" not in ln]
        (out / "cli_regression_stdout_filtered.txt").write_text(
            "\n".join(kept), encoding="utf-8")

    finally:
        pd.read_csv = original_read_csv

    save_json("runtime_csv_reads.json", sorted(set(reads)))
    save_json("resolution.json", _RESOLUTION)
    save_json("timings.json", timings)

    manifest = {}
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    save_json("manifest.json", manifest)
    print(f"captured -> {out}")
    print("resolution: " + json.dumps(_RESOLUTION, indent=2, sort_keys=True))


# Artifacts that legitimately differ run-to-run or across layouts.
# resolution.json is listed so a layout change is not counted as a behaviour
# diff -- it is still printed under DIFFERING so the change stays visible.
NOISY = {"timings.json", "manifest.json", "cli_regression_stdout_filtered.txt",
         "resolution.json"}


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
