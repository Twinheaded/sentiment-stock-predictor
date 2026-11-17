"""Comparing the enhanced model with the baseline (P2, PHI-172).

Three small pieces, kept free of model code so they can be tested alone:

  * the majority-guess accuracy: what "always guess the more common
    direction" scores on a set of days
  * a 95% interval for the accuracy difference, by paired resampling
  * the verdict rule fixed on PHI-172 before any result existed
"""
import numpy as np

VERDICT_HELPS = "sentiment helps"
VERDICT_NOTHING = "no measurable effect"


def majority_guess_accuracy(y_true):
    """Accuracy of always guessing the more common class in ``y_true``."""
    y_true = np.asarray(y_true)
    up_share = float((y_true == 1).mean())
    return max(up_share, 1.0 - up_share)


def paired_accuracy_interval(y_true, baseline_pred, enhanced_pred,
                             n_resamples=10_000, seed=42, level=0.95):
    """Enhanced-minus-baseline accuracy with a percentile bootstrap interval.

    "Paired" means each resample draws test DAYS (with replacement) and scores
    both models on the same drawn days, so day-to-day difficulty cancels out.
    The interval is the middle ``level`` of the resampled differences.
    """
    y_true = np.asarray(y_true)
    baseline_right = (np.asarray(baseline_pred) == y_true).astype(float)
    enhanced_right = (np.asarray(enhanced_pred) == y_true).astype(float)
    per_day = enhanced_right - baseline_right          # -1, 0 or +1 per day
    n = len(per_day)

    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples)
    for i in range(n_resamples):
        differences[i] = per_day[rng.integers(0, n, n)].mean()

    tail = (1.0 - level) / 2.0
    low, high = np.quantile(differences, [tail, 1.0 - tail])
    return {
        "difference": float(per_day.mean()),
        "low": float(low),
        "high": float(high),
        "level": level,
        "n_days": int(n),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "days_only_enhanced_right": int((per_day > 0).sum()),
        "days_only_baseline_right": int((per_day < 0).sum()),
    }


def apply_verdict_rule(enhanced_accuracy, baseline_accuracy,
                       interval_low, interval_high, majority_accuracy):
    """The rule from PHI-172, as written.

    "Sentiment helps" is claimed only if the enhanced model beats the baseline
    with a 95% interval for the accuracy difference that excludes zero, AND it
    beats always guessing the more common direction on the same test days.
    Anything else is "no measurable effect".
    """
    beats_baseline = enhanced_accuracy > baseline_accuracy and interval_low > 0
    beats_majority = enhanced_accuracy > majority_accuracy
    return VERDICT_HELPS if (beats_baseline and beats_majority) else VERDICT_NOTHING


def compare_models(y_true, baseline_pred, enhanced_pred,
                   n_resamples=10_000, seed=42, level=0.95):
    """Everything the verdict needs, from the two models' test predictions."""
    y_true = np.asarray(y_true)
    interval = paired_accuracy_interval(
        y_true, baseline_pred, enhanced_pred,
        n_resamples=n_resamples, seed=seed, level=level)
    baseline_accuracy = float((np.asarray(baseline_pred) == y_true).mean())
    enhanced_accuracy = float((np.asarray(enhanced_pred) == y_true).mean())
    majority = majority_guess_accuracy(y_true)
    return {
        "n_days": int(len(y_true)),
        "baseline_accuracy": baseline_accuracy,
        "enhanced_accuracy": enhanced_accuracy,
        "majority_accuracy": majority,
        "majority_direction": "up" if (y_true == 1).mean() >= 0.5 else "down",
        "interval": interval,
        "verdict": apply_verdict_rule(
            enhanced_accuracy, baseline_accuracy,
            interval["low"], interval["high"], majority),
    }


def format_comparison(summary):
    """Plain lines for the console: accuracies, the interval and the verdict."""
    interval = summary["interval"]
    level = round(interval["level"] * 100)
    return [
        f"Test days:                {summary['n_days']}",
        f"Always guessing \"{summary['majority_direction']}\" "
        f"(the majority guess): {summary['majority_accuracy'] * 100:.1f}%",
        f"Baseline accuracy:        {summary['baseline_accuracy'] * 100:.1f}%",
        f"Enhanced accuracy:        {summary['enhanced_accuracy'] * 100:.1f}%",
        f"Difference:               {interval['difference'] * 100:+.1f} points "
        f"({level}% interval {interval['low'] * 100:+.1f} to "
        f"{interval['high'] * 100:+.1f}; {interval['n_resamples']:,} paired "
        f"resamples of test days, seed {interval['seed']})",
        "Rule: \"sentiment helps\" only if that interval excludes zero AND the "
        "enhanced model beats the majority guess.",
        f"Verdict: {summary['verdict']}",
    ]
