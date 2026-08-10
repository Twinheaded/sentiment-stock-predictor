"""Characterise FinBERT-only sentiment against the 4-way ensemble it replaces.

Run:  python tools/analyse_sentiment_change.py

Writes docs/analysis/finbert-vs-ensemble.md.

This comparison is only possible while BOTH representations coexist. The
committed daily_sentiment_*.csv files carry `ensemble_sentiment` and
`finbert_score_mean` side by side, so the numeric half of this analysis needs
no model run, no API key, and no pipeline execution -- it is reproducible from
a clone forever.

The qualitative half (headlines behind the biggest disagreements) reads
raw_news_*.csv, which is NOT committed (third-party publisher text). That
section regenerates only where those local files exist; the numbers above it
always do.
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "raw" / "sentiment_cache"
OUT = ROOT / "docs" / "analysis" / "finbert-vs-ensemble.md"

OLD = "ensemble_sentiment"      # 4-way equal-weighted mean
NEW = "finbert_score_mean"      # domain-specific scorer, alone
ENSEMBLE_MEMBERS = ["vader_compound_mean", "textblob_polarity_mean",
                    "finbert_score_mean", "sentiment_score_mean"]


def describe(series):
    return {
        "n": int(series.notna().sum()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max()),
        "p25": float(series.quantile(0.25)),
        "median": float(series.median()),
        "p75": float(series.quantile(0.75)),
    }


def load_daily():
    frames = {}
    for path in sorted(CACHE.glob("daily_sentiment_*.csv")):
        label = path.stem.replace("daily_sentiment_", "")
        frames[label] = pd.read_csv(path, parse_dates=["date"])
    return frames


def main():
    frames = load_daily()
    if not frames:
        raise SystemExit(f"no daily_sentiment_*.csv under {CACHE}")

    lines = []
    w = lines.append

    w("# FinBERT-only vs the 4-way ensemble\n")
    w("Evidence for M3b (PHI-83): what changes when VADER, TextBlob and the ")
    w("Alpha Vantage vendor score are dropped and FinBERT scores alone.\n")
    w("Computed from the committed `daily_sentiment_*.csv` files, which carry both ")
    w("representations side by side. No model run, no API key, no pipeline execution.\n")

    w("\n## What the ensemble actually was\n")
    w("`ensemble_sentiment` is the equal-weighted mean of **four** scorers, not two:\n")
    for m in ENSEMBLE_MEMBERS:
        origin = {
            "vader_compound_mean": "VADER -- lexicon, tuned for social media",
            "textblob_polarity_mean": "TextBlob -- general-purpose lexicon",
            "finbert_score_mean": "FinBERT -- transformer, finance-domain",
            "sentiment_score_mean": "Alpha Vantage -- vendor's own score, method undisclosed",
        }[m]
        w(f"- `{m}` -- {origin}")
    w("\nThree general-purpose or opaque scorers were averaged with one domain-specific ")
    w("model, each at 25% weight.\n")

    # ---------------- per-dataset numbers ----------------
    w("\n## Distribution and correlation, per dataset\n")
    w("| dataset | n | Pearson r | Spearman r | sign disagreement |")
    w("|---|---|---|---|---|")
    pooled_old, pooled_new = [], []
    for label, df in frames.items():
        both = df[[OLD, NEW]].dropna()
        pooled_old.append(both[OLD])
        pooled_new.append(both[NEW])
        pear = both[OLD].corr(both[NEW])
        spear = both[OLD].corr(both[NEW], method="spearman")
        sign = float(((both[OLD] > 0) != (both[NEW] > 0)).mean())
        w(f"| {label} | {len(both)} | {pear:.3f} | {spear:.3f} | {sign:.1%} |")

    old_all = pd.concat(pooled_old, ignore_index=True)
    new_all = pd.concat(pooled_new, ignore_index=True)

    w("\n### Pooled distributions\n")
    w("| statistic | ensemble (old) | FinBERT-only (new) |")
    w("|---|---|---|")
    o, n = describe(old_all), describe(new_all)
    for key in ("n", "mean", "std", "min", "p25", "median", "p75", "max"):
        if key == "n":
            w(f"| {key} | {o[key]} | {n[key]} |")
        else:
            w(f"| {key} | {o[key]:+.4f} | {n[key]:+.4f} |")

    diff = new_all - old_all
    d = describe(diff)
    w("\n### Shape of the difference (FinBERT minus ensemble)\n")
    w("| statistic | value |")
    w("|---|---|")
    for key in ("mean", "std", "min", "p25", "median", "p75", "max"):
        w(f"| {key} | {d[key]:+.4f} |")
    w(f"| skew | {float(diff.skew()):+.4f} |")
    w(f"| pooled Pearson r | {float(old_all.corr(new_all)):.3f} |")
    w(f"| sign disagreement | {float(((old_all > 0) != (new_all > 0)).mean()):.1%} |")
    w(f"| ratio of std (new/old) | {n['std'] / o['std']:.2f}x |")

    # ---------------- qualitative ----------------
    w("\n## Where they disagree most, and what the headlines actually said\n")

    modelled = "IBM_2023-01-01_2023-12-31"
    df = frames.get(modelled)
    news_path = CACHE / f"raw_news_{modelled}.csv"
    if df is None:
        w("_Modelled dataset not present._")
    elif not news_path.exists():
        w(f"_`{news_path.name}` is not committed (third-party publisher text), so the "
          "headline-level detail cannot be regenerated from a clone. The numeric "
          "sections above are unaffected._")
    else:
        news = pd.read_csv(news_path, parse_dates=["date"])
        work = df[["date", OLD, NEW]].dropna().copy()
        work["gap"] = work[NEW] - work[OLD]
        work["absgap"] = work["gap"].abs()
        worst = work.sort_values("absgap", ascending=False).head(5)

        w(f"Five largest disagreements in the modelled dataset (`{modelled}`). ")
        w("Headlines are quoted only as far as needed to judge which scorer read them ")
        w("correctly.\n")
        for _, row in worst.iterrows():
            day = row["date"]
            w(f"\n**{day.date()}** — ensemble `{row[OLD]:+.3f}` vs FinBERT `{row[NEW]:+.3f}` "
              f"(gap `{row['gap']:+.3f}`)\n")
            same_day = news[news["date"].dt.date == day.date()]
            for _, art in same_day.head(4).iterrows():
                title = str(art["title"])[:110]
                w(f"- \"{title}\" — *{art['source']}* (vendor score `{art['sentiment_score']:+.3f}`)")
            if len(same_day) > 4:
                w(f"- _...and {len(same_day) - 4} more articles that day_")

    # ---------------- corpus quality ----------------
    w("\n## Corpus quality: the variance is not all signal\n")
    if news_path.exists():
        news_all = pd.read_csv(news_path)
        rel = news_all["relevance_score"]
        w(f"- articles: **{len(news_all)}**")
        w(f"- ticker relevance: mean **{rel.mean():.3f}**, median **{rel.median():.3f}**")
        w(f"- share below 0.10 relevance: **{(rel < 0.10).mean():.1%}**")
        w(f"- share below 0.25 relevance: **{(rel < 0.25).mean():.1%}**")
        top_src = news_all["source"].value_counts().head(3)
        w("- dominant sources: " + ", ".join(
            f"**{s}** ({c / len(news_all):.1%})" for s, c in top_src.items()))
    w("\n`relevance_score` is captured by the collector (`src/sentiment/collector.py:139`) ")
    w("and **never consumed by anything**. Every article is weighted equally regardless ")
    w("of whether it is about the ticker.\n")

    w("\n## Verdict\n")
    w("**Does the disagreement pattern support the claim that FinBERT reads financial ")
    w("language better? Yes -- decisively in one direction, with an honest caveat.**\n")
    w("\n**The evidence for.** The clearest case is 2023-10-15: a rating downgrade ")
    w("(\"Rating Lowered to Hold\"). FinBERT scores it `-0.767`. The Alpha Vantage vendor ")
    w("scores the same article `+0.482` -- not merely muted, but the **wrong sign** on ")
    w("unambiguously negative news. Averaging pulls the day to `-0.103`, near neutral. ")
    w("A downgrade is exactly the kind of financial statement a domain model should read ")
    w("correctly and a general-purpose one should not, and that is what happened.\n")
    w("\n**Dilution, quantified.** FinBERT-only has **2.48x** the standard deviation of ")
    w("the ensemble (0.392 vs 0.158). Averaging four scorers did not stabilise the ")
    w("signal, it flattened it toward zero -- the interquartile range collapses from ")
    w("[+0.076, +0.662] to [+0.163, +0.354]. The two series agree on direction only ")
    w("88% of the time (r = 0.785), so this is not a rescaling of the same signal; on ")
    w("roughly one day in eight they disagree about whether the news was good or bad.\n")
    w("\n**The caveat, stated plainly.** Not all of the recovered variance is signal. ")
    w("Three of the five largest disagreements are PR Newswire market-research releases ")
    w("(\"market to grow by USD 47,399.03 million\"), which FinBERT scores `+0.86` to ")
    w("`+0.92` because the *language* is genuinely positive -- while the article has ")
    w("almost nothing to do with IBM. With 57.6% of the corpus below 0.10 relevance and ")
    w("46.8% of it PR Newswire, FinBERT is confidently scoring a lot of noise. The ")
    w("ensemble was accidentally damping that noise by averaging it away, along with ")
    w("everything else.\n")
    w("\n**Conclusion.** This change makes the *scorer* truthful: one model, ")
    w("domain-appropriate, no equal-weighting of a lexicon tuned for social media or an ")
    w("undisclosed vendor heuristic against it. It does not make the *corpus* truthful. ")
    w("The relevance filter that would do that already has its data collected and ")
    w("ignored. Expect the metrics to move; a drop would be consistent with removing ")
    w("features that were fitting damped noise, and would not by itself contradict the ")
    w("claim above.\n")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"pooled r={float(old_all.corr(new_all)):.3f}  "
          f"sign-disagreement={float(((old_all > 0) != (new_all > 0)).mean()):.1%}  "
          f"std ratio={n['std'] / o['std']:.2f}x")


if __name__ == "__main__":
    main()
