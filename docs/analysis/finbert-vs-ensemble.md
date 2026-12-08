# FinBERT-only vs the 4-way ensemble

Evidence for M3b (PHI-83): what changes when VADER, TextBlob and the 
Alpha Vantage vendor score are dropped and FinBERT scores alone.

Computed from the committed `daily_sentiment_*.csv` files, which carry both 
representations side by side. No model run, no API key, no pipeline execution.
**Historical record (P5, PHI-175, 26 Nov 2026):** those four files, `tools/analyse_sentiment_change.py` and `src/sentiment/collector.py` have since been deleted; commit `2793ac7` is the last one where this document could be rebuilt, and nothing else here was changed.
**Redaction note (P6, PHI-176, 8 Dec 2026):** the news headlines this document quoted were removed after the fact and replaced with short descriptions in this document's own words, so the repo carries no publisher text. Dates, scores, publisher names and the reasoning are unchanged. The original quotes remain in the git history, in commits `c2cb1b5` and `7dbb31b`.


## What the ensemble actually was

`ensemble_sentiment` is the equal-weighted mean of **four** scorers, not two:

- `vader_compound_mean` -- VADER -- lexicon, tuned for social media
- `textblob_polarity_mean` -- TextBlob -- general-purpose lexicon
- `finbert_score_mean` -- FinBERT -- transformer, finance-domain
- `sentiment_score_mean` -- Alpha Vantage -- vendor's own score, method undisclosed

Three general-purpose or opaque scorers were averaged with one domain-specific 
model, each at 25% weight.


## Distribution and correlation, per dataset

| dataset | n | Pearson r | Spearman r | sign disagreement |
|---|---|---|---|---|
| IBM_2023-01-01_2023-12-31 | 181 | 0.818 | 0.741 | 5.5% |
| IBM_2024-01-01_2024-12-31 | 248 | 0.797 | 0.761 | 8.5% |
| KO_2018-01-01_2023-12-31 | 83 | 0.746 | 0.751 | 26.5% |
| KO_2023-01-01_2024-12-31 | 155 | 0.698 | 0.693 | 18.1% |

### Pooled distributions

| statistic | ensemble (old) | FinBERT-only (new) |
|---|---|---|
| n | 667 | 667 |
| mean | +0.2539 | +0.3331 |
| std | +0.1579 | +0.3921 |
| min | -0.6769 | -0.9640 |
| p25 | +0.1629 | +0.0761 |
| median | +0.2556 | +0.3087 |
| p75 | +0.3542 | +0.6620 |
| max | +0.6562 | +0.9372 |

### Shape of the difference (FinBERT minus ensemble)

| statistic | value |
|---|---|
| mean | +0.0791 |
| std | +0.2855 |
| min | -0.9272 |
| p25 | -0.1154 |
| median | +0.0590 |
| p75 | +0.2915 |
| max | +0.8200 |
| skew | -0.1495 |
| pooled Pearson r | 0.785 |
| sign disagreement | 12.1% |
| ratio of std (new/old) | 2.48x |

## Where they disagree most, and what the headlines actually said

Five largest disagreements in the modelled dataset (`IBM_2023-01-01_2023-12-31`). 
Each headline is described, not quoted, in enough detail to judge which scorer 
read it correctly.


**2023-08-10** — ensemble `+0.040` vs FinBERT `+0.860` (gap `+0.820`)

- A market-research press release forecasting growth in the fraud detection and prevention market to 2027 — *PR Newswire* (vendor score `+0.034`)

**2023-07-05** — ensemble `+0.285` vs FinBERT `-0.450` (gap `-0.735`)

- An article comparing several high-yield Dow stocks and asking which one is the best buy — *Motley Fool* (vendor score `+0.289`)
- An article recommending IBM as a momentum stock to hold for the long term — *Zacks Commentary* (vendor score `+0.253`)

**2023-10-15** — ensemble `-0.103` vs FinBERT `-0.767` (gap `-0.663`)

- A ratings-site notice that IBM's rating was cut to hold — *Stocknews.com* (vendor score `+0.482`)

**2023-12-01** — ensemble `+0.246` vs FinBERT `+0.884` (gap `+0.638`)

- A market-research press release forecasting growth in IT professional services in Europe, the Middle East and Africa to 2028 — *PR Newswire* (vendor score `+0.000`)

**2023-08-03** — ensemble `+0.285` vs FinBERT `+0.921` (gap `+0.635`)

- A market-research press release forecasting yearly growth in the network automation market to 2027 — *PR Newswire* (vendor score `+0.000`)
- A market-research press release forecasting yearly growth in the risk management software market to 2027 — *PR Newswire* (vendor score `+0.056`)

## Corpus quality: the variance is not all signal

- articles: **618**
- ticker relevance: mean **0.186**, median **0.071**
- share below 0.10 relevance: **57.6%**
- share below 0.25 relevance: **76.5%**
- dominant sources: **PR Newswire** (46.8%), **Benzinga** (14.4%), **Zacks Commentary** (12.1%)

`relevance_score` is captured by the collector (`src/sentiment/collector.py:139`) 
and **never consumed by anything**. Every article is weighted equally regardless 
of whether it is about the ticker.


## Verdict

**Does the disagreement pattern support the claim that FinBERT reads financial 
language better? Yes -- decisively in one direction, with an honest caveat.**


**The evidence for.** The clearest case is 2023-10-15: a rating downgrade 
(a notice that IBM's rating was cut to hold). FinBERT scores it `-0.767`. The Alpha Vantage vendor 
scores the same article `+0.482` -- not merely muted, but the **wrong sign** on 
unambiguously negative news. Averaging pulls the day to `-0.103`, near neutral. 
A downgrade is exactly the kind of financial statement a domain model should read 
correctly and a general-purpose one should not, and that is what happened.


**Dilution, quantified.** FinBERT-only has **2.48x** the standard deviation of 
the ensemble (0.392 vs 0.158). Averaging four scorers did not stabilise the 
signal, it flattened it toward zero -- the interquartile range collapses from 
[+0.076, +0.662] to [+0.163, +0.354]. The two series agree on direction only 
88% of the time (r = 0.785), so this is not a rescaling of the same signal; on 
roughly one day in eight they disagree about whether the news was good or bad.


**The caveat, stated plainly.** Not all of the recovered variance is signal. 
Three of the five largest disagreements are PR Newswire market-research releases 
(forecasts that a market will grow by a stated dollar amount), which FinBERT scores `+0.86` to 
`+0.92` because the *language* is genuinely positive -- while the article has 
almost nothing to do with IBM. With 57.6% of the corpus below 0.10 relevance and 
46.8% of it PR Newswire, FinBERT is confidently scoring a lot of noise. The 
ensemble was accidentally damping that noise by averaging it away, along with 
everything else.


**Conclusion.** This change makes the *scorer* truthful: one model, 
domain-appropriate, no equal-weighting of a lexicon tuned for social media or an 
undisclosed vendor heuristic against it. It does not make the *corpus* truthful. 
The relevance filter that would do that already has its data collected and 
ignored. Expect the metrics to move; a drop would be consistent with removing 
features that were fitting damped noise, and would not by itself contradict the 
claim above.

