"""Compare a run of both pipelines with the committed reference log (P4, PHI-174).

``main.py reproduce`` runs ``train-models`` and ``regression-predict`` as
configured, from the committed data. Each writes its run log
(``src/run_log.py``). This module turns the two logs into one result and
compares it with the reference log, ``docs/analysis/reproduce-reference.json``,
which holds the numbers a clone should get.

The comparison has three parts:

* **inputs**: the SHA-256 of every data file read. Must be identical.
* **classification**: every number of the headline run. Must be identical;
  there is no tolerance.
* **forecaster**: the sample counts, the seed and the epochs must be
  identical. The errors in dollars must be within the tolerance the
  reference log states (``regression.reproduce_tolerance_dollars`` in
  ``configs/config.yaml`` when the reference was written). A neural network
  trained on another machine, or in another run on the same machine, can
  differ in its last digits (see "A limit found in Phase E" in
  ``PROJECT_CONTEXT.md``), so the result
  says which it was: "identical" or "within tolerance".

The functions here read and compare dictionaries. They run nothing and write
nothing.
"""

REFERENCE_FORMAT = 1

# What is taken from each run log (paths into its "metrics").
CLASSIFICATION_FIELDS = ("samples", "test_days", "test_window",
                         "up_days_share_in_test", "trading_days", "features",
                         "baseline", "enhanced", "comparison", "verdict")
FORECASTER_EXACT_FIELDS = ("samples", "scaler_fit_rows")
FORECASTER_TRAINING_FIELDS = ("epochs_run", "kept_weights_from_epoch")
FORECASTER_DOLLAR_FIELDS = ("test_dollars", "naive_forecast_test_dollars")
DOLLAR_KEYS = ("mae", "rmse", "mae_by_day", "rmse_by_day")
COUNT_KEYS = ("samples", "forecast_days")


def summarise(classification_log, regression_log):
    """One result from the two run logs."""
    for log in (classification_log, regression_log):
        if log.get("status") != "finished":
            raise ValueError(
                f"the {log.get('verb')} run did not finish (status "
                f"{log.get('status')!r}), so there is nothing to compare")

    inputs = {}
    for log in (classification_log, regression_log):
        for path, entry in log["inputs"].items():
            inputs[path] = entry["sha256"]

    c, r = classification_log["metrics"], regression_log["metrics"]
    exact = {name: r[name] for name in FORECASTER_EXACT_FIELDS}
    exact["training"] = {name: r["training"][name]
                         for name in FORECASTER_TRAINING_FIELDS}
    exact["seed"] = regression_log["seed"]
    dollars = {}
    for name in FORECASTER_DOLLAR_FIELDS:
        exact[name] = {key: r[name][key] for key in COUNT_KEYS}
        dollars[name] = {key: r[name][key] for key in DOLLAR_KEYS}
    classification = {name: c[name] for name in CLASSIFICATION_FIELDS}
    classification["seed"] = classification_log["seed"]
    return {
        "inputs": dict(sorted(inputs.items())),
        "classification": classification,
        "forecaster": {"exact": exact, "dollars": dollars},
    }


def build_reference(result, *, git, command, environment, tolerance_dollars):
    """The reference log for ``result``. Refused unless the tree is clean."""
    if git.get("git_dirty") is not False or not git.get("git_commit"):
        changed = git.get("git_changed_files")
        raise ValueError(
            "a reference log can only be written from a clean git tree, so that "
            "it names the commit whose code produced it. "
            + ("This folder is not a git repo." if changed is None
               else f"Changed files: {changed}"))
    return {
        "format": REFERENCE_FORMAT,
        "what": ("The numbers `python main.py reproduce` should give from the "
                 "committed data. Written by `python main.py reproduce "
                 "--write-reference`; don't edit by hand."),
        "produced_by": {
            "git_commit": git["git_commit"],
            "git_dirty": False,
            "command": command,
            "environment": environment,
        },
        "tolerance_dollars": tolerance_dollars,
        **result,
    }


def flatten(value, prefix=""):
    """``{"a": {"b": [1, 2]}}`` -> ``{"a.b[0]": 1, "a.b[1]": 2}``."""
    if isinstance(value, dict):
        flat = {}
        for key, item in value.items():
            flat.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    if isinstance(value, list):
        flat = {}
        for index, item in enumerate(value):
            flat.update(flatten(item, f"{prefix}[{index}]"))
        return flat
    return {prefix: value}


_MISSING = "(missing)"


def _differences(ours, theirs, tolerance=None):
    """Fields that differ. With a tolerance, numbers within it are not listed.
    Returns ``(differences, largest_numeric_gap)``."""
    ours, theirs = flatten(ours), flatten(theirs)
    differences, largest = [], 0.0
    for field in sorted(set(ours) | set(theirs)):
        mine = ours.get(field, _MISSING)
        reference = theirs.get(field, _MISSING)
        if mine == reference:
            continue
        both_numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool)
                           for v in (mine, reference))
        if both_numbers:
            gap = abs(mine - reference)
            largest = max(largest, gap)
            if tolerance is not None and gap <= tolerance:
                continue
        differences.append({"field": field, "reference": reference, "this_run": mine})
    return differences, largest


def compare(result, reference):
    """Compare this run's result with the reference log."""
    tolerance = reference["tolerance_dollars"]
    sections = {}

    found, _ = _differences(result["inputs"], reference["inputs"])
    sections["inputs"] = {"status": "mismatch" if found else "identical",
                          "compared": len(flatten(reference["inputs"])),
                          "differences": found}

    found, _ = _differences(result["classification"], reference["classification"])
    sections["classification"] = {
        "status": "mismatch" if found else "identical",
        "compared": len(flatten(reference["classification"])),
        "differences": found}

    exact, _ = _differences(result["forecaster"]["exact"],
                            reference["forecaster"]["exact"])
    dollars, largest = _differences(result["forecaster"]["dollars"],
                                    reference["forecaster"]["dollars"], tolerance)
    if exact or dollars:
        status = "mismatch"
    elif largest > 0:
        status = "within tolerance"
    else:
        status = "identical"
    sections["forecaster"] = {
        "status": status,
        "compared": len(flatten(reference["forecaster"])),
        "largest_difference_dollars": largest,
        "tolerance_dollars": tolerance,
        "differences": exact + dollars}

    return {"match": all(s["status"] != "mismatch" for s in sections.values()),
            "sections": sections}


def format_comparison(comparison, reference):
    """The comparison as printed lines, ending in RESULT: MATCH or MISMATCH."""
    produced = reference["produced_by"]
    sections = comparison["sections"]
    lines = [
        f"Reference log: written at git commit {produced['git_commit'][:7]} "
        "from a clean tree.",
        f"  Input files:     {sections['inputs']['status']} "
        f"({sections['inputs']['compared']} file hashes)",
        f"  Classification:  {sections['classification']['status']} "
        f"({sections['classification']['compared']} values, no tolerance)",
    ]
    forecaster = sections["forecaster"]
    detail = f"{forecaster['compared']} values"
    if forecaster["status"] != "identical":
        detail += (f"; largest difference in dollars "
                   f"${forecaster['largest_difference_dollars']:.6f}")
    detail += f"; tolerance ${forecaster['tolerance_dollars']}"
    lines.append(f"  Forecaster:      {forecaster['status']} ({detail})")
    for name, section in sections.items():
        for difference in section["differences"][:20]:
            lines.append(
                f"    {name}: {difference['field']}: reference "
                f"{difference['reference']!r}, this run {difference['this_run']!r}")
        if len(section["differences"]) > 20:
            lines.append(f"    {name}: ... and {len(section['differences']) - 20} more")
    lines.append("RESULT: MATCH" if comparison["match"] else "RESULT: MISMATCH")
    return lines
