"""Write the README's result figures from the committed records (P5, PHI-175).

    ./.venv/Scripts/python tools/readme_results.py            # rewrite the blocks
    ./.venv/Scripts/python tools/readme_results.py --check    # compare, write nothing

Every result figure in ``README.md`` sits in a block between two markers:

    <!-- results:NAME:begin ... -->
    ...
    <sub>Source: ...</sub> <!-- results:NAME:end -->

This tool writes those blocks from the records in ``docs/analysis/`` named in
``tools/readme_results.yaml``. It trains nothing and reads no run log. No
figure is typed here: each one is read from a record and rounded for display.
The prose around the blocks is written by hand and carries no result figure.

``--check`` exits 1 and names the stale blocks if the README's blocks differ
from what the records give. ``tests/test_p5_readme.py`` makes the same check.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from src import reproduce  # noqa: E402

SETTINGS_FILE = ROOT / "tools" / "readme_results.yaml"
TOOL = "tools/readme_results.py"


# --- settings and records -----------------------------------------------------

def load_settings():
    return yaml.safe_load(SETTINGS_FILE.read_text(encoding="utf-8"))


def load_records(records=None):
    """The records as dictionaries. ``records`` maps each name to a file, for
    a check against altered copies; by default the committed files are read."""
    settings = load_settings()
    paths = {name: ROOT / relative
             for name, relative in settings["records"].items()}
    paths.update(records or {})
    return {name: json.loads(Path(path).read_text(encoding="utf-8"))
            for name, path in paths.items()}


# --- formatting ---------------------------------------------------------------

def pct(value):
    return f"{value * 100:.1f}%"


def points(value):
    """A difference between two shares, in percentage points, signed."""
    return f"{value * 100:+.1f}"


def usd(value):
    return f"${value:.2f}"


def level(value):
    return f"{value * 100:.0f}%"


def markers(name):
    return f"<!-- results:{name}:begin", f"<!-- results:{name}:end -->"


def _begin_line(name, sources):
    begin, _ = markers(name)
    return (f"{begin} (written by {TOOL} from {', '.join(sources)}; "
            "don't edit by hand) -->")


def _source_line(sources, report=None):
    files = " and ".join(f"`{source}`" for source in sources)
    line = f"<sub>Source: {files}, written into this file by `{TOOL}`."
    if report:
        line += f" Full report: [`{report}`]({report})."
    return line + "</sub>"


# --- the blocks ---------------------------------------------------------------

def _headline(p2):
    (headline,) = [run for run in p2["runs"] if run["id"] == "headline"]
    return headline


def _forecaster_verdict(honest):
    if honest["summary"]["beats_naive_on_all_seeds"]:
        return "beats the naive forecast"
    return "does not beat the naive forecast"


def _check_the_two_forecaster_records_match(honest, found):
    """Both records must be about the same seeds, test set and naive forecast."""
    same = [
        [run["seed"] for run in honest["runs"]]
        == [run["seed"] for run in found["runs"]],
        honest["data"]["test_samples"] == found["data"]["test_samples"],
        honest["naive_forecast"]["mae"] == found["naive_forecast"]["mae"],
        honest["config"]["ticker"] == found["config"]["ticker"],
    ]
    if not all(same):
        raise ValueError(
            "the honest and as-found forecaster records don't describe the "
            "same seeds, test samples, naive forecast and ticker")


def summary_block(records, settings):
    p2, honest = records["classification"], records["forecaster_honest"]
    run = _headline(p2)
    difference = run["accuracy_difference"]
    seeds = len(honest["runs"])
    lines = [
        f"- **Direction ({run['config']['ticker']}, "
        f"{run['split']['test']:,} test days).** "
        f"Without sentiment the model was right on "
        f"{pct(run['baseline']['accuracy'])} of days, with sentiment on "
        f"{pct(run['enhanced']['accuracy'])}. Always guessing "
        f"\"{run['majority_direction']}\" scores "
        f"{pct(run['majority_guess_accuracy'])}. The difference is "
        f"{points(difference['difference'])} points, with a "
        f"{level(difference['level'])} interval of "
        f"{points(difference['low'])} to {points(difference['high'])}. "
        f"**Verdict: {run['verdict']}.**",
        f"- **Price forecast ({honest['config']['ticker']}, "
        f"{honest['data']['test_samples']:,} test samples, {seeds} seeds).** "
        f"The forecaster's mean error is "
        f"{usd(honest['summary']['test_mae']['mean'])} a share. The naive "
        f"forecast's is {usd(honest['naive_forecast']['mae'])}. The "
        f"forecaster's error is below the naive forecast's on "
        f"{honest['summary']['seeds_with_mae_below_naive']} of {seeds} seeds. "
        f"**Verdict: {_forecaster_verdict(honest)}.**",
    ]
    return lines


def classification_block(records, settings):
    p2 = records["classification"]
    interval = level(_headline(p2)["accuracy_difference"]["level"])
    lines = [
        "| Run | Test days | Majority guess | Without sentiment | "
        f"With sentiment | Difference ({interval} interval) | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in p2["runs"]:
        kind, what = run["label"].split(": ", 1)
        kind = kind.split()[0]              # Headline, Comparison, Exploratory
        name = f"**{kind}:** {what}"
        verdict = run["verdict"]
        if run["exploratory"]:
            name = f"**Exploratory only:** {what}"
            verdict += " (exploratory, not a result)"
        difference = run["accuracy_difference"]
        lines.append(
            f"| {name} | {run['split']['test']:,} | "
            f"{pct(run['majority_guess_accuracy'])} | "
            f"{pct(run['baseline']['accuracy'])} | "
            f"{pct(run['enhanced']['accuracy'])} | "
            f"{points(difference['difference'])} "
            f"({points(difference['low'])} to {points(difference['high'])}) | "
            f"{verdict} |")
    resamples = _headline(p2)["accuracy_difference"]["n_resamples"]
    lines += [
        "",
        "The three accuracy columns are the share of test days called "
        "correctly. The difference is in percentage points, with sentiment "
        f"minus without. The interval comes from {resamples:,} paired "
        "resamples of the test days.",
    ]
    return lines


def forecaster_block(records, settings):
    honest = records["forecaster_honest"]
    found = records["forecaster_as_found"]
    _check_the_two_forecaster_records_match(honest, found)
    naive = honest["naive_forecast"]["mae"]
    lines = [
        "| Seed | With the leaks (as found) | Without the leaks (honest) | "
        "Naive forecast |",
        "|---|---|---|---|",
    ]
    for honest_run, found_run in zip(honest["runs"], found["runs"]):
        lines.append(
            f"| {honest_run['seed']} | {usd(found_run['test']['mae'])} | "
            f"{usd(honest_run['test']['mae'])} | {usd(naive)} |")
    lines.append(
        f"| **Mean** | **{usd(found['summary']['test_mae']['mean'])}** | "
        f"**{usd(honest['summary']['test_mae']['mean'])}** | "
        f"**{usd(naive)}** |")
    hd, fd = honest["data"], found["data"]
    lines += [
        "",
        f"Mean absolute error in dollars a share on the test set, over all "
        f"{hd['forecast_days']} forecast days. The naive forecast has no "
        "seed, so it is one number. "
        f"Samples ({honest['config']['ticker']}): without the leaks, "
        f"{hd['train_samples']} train, {hd['validation_samples']} validation "
        f"and {hd['test_samples']} test, with "
        f"{hd['samples_given_up_to_the_gaps']} given up at the boundaries. "
        f"With the leaks, {fd['train_samples']} train, "
        f"{fd['validation_samples']} validation and the same "
        f"{fd['test_samples']} test.",
    ]
    return lines


def leak_block(records, settings):
    honest = records["forecaster_honest"]
    found = records["forecaster_as_found"]
    _check_the_two_forecaster_records_match(honest, found)
    honest_mean = honest["summary"]["test_mae"]["mean"]
    found_mean = found["summary"]["test_mae"]["mean"]
    gap = honest_mean - found_mean
    higher = sum(h["test"]["mae"] > f["test"]["mae"]
                 for h, f in zip(honest["runs"], found["runs"]))
    seeds = len(honest["runs"])
    # The fix changed more than the two leaks (PHI-199), so the gap is
    # described as the effect of all of the changes together.
    return [
        f"With both leaks in place the forecaster's mean test error was "
        f"{usd(found_mean)}. With the corrected setup it is "
        f"{usd(honest_mean)}. The {usd(gap)} gap, "
        f"{gap / honest_mean * 100:.0f}% of the honest error, is the combined "
        f"effect of everything the fix changed: scalers fitted on training "
        f"rows only, a validation set for early stopping, and gaps at the "
        f"split boundaries. The validation set and the gaps left "
        f"{honest['data']['train_samples']} training samples instead of "
        f"{found['data']['train_samples']}. The honest "
        f"error is the higher of the two on {higher} of {seeds} seeds. Even "
        f"with the leaks, the forecaster's error was below the naive "
        f"forecast's ({usd(found['naive_forecast']['mae'])}) on "
        f"{found['summary']['seeds_with_mae_below_naive']} of {seeds} seeds.",
    ]


def reproduce_block(records, settings):
    reference = records["reproduce_reference"]
    result = {key: reference[key]
              for key in ("inputs", "classification", "forecaster")}
    comparison = reproduce.compare(result, reference)
    lines = ["```text"]
    lines += reproduce.format_comparison(comparison, reference)
    lines.append("```")
    return lines


BLOCKS = {
    "summary": (summary_block, ["classification", "forecaster_honest"], None),
    "classification": (classification_block, ["classification"],
                       "classification"),
    "forecaster": (forecaster_block,
                   ["forecaster_as_found", "forecaster_honest"], "forecaster"),
    "reproduce": (reproduce_block, ["reproduce_reference"], None),
    "leak": (leak_block, ["forecaster_as_found", "forecaster_honest"],
             "forecaster"),
}


def build_blocks(records=None):
    """Each block's full text, from its begin marker to its end marker."""
    settings = load_settings()
    loaded = load_records(records)
    blocks = {}
    for name, (builder, record_names, report) in BLOCKS.items():
        sources = [settings["records"][record] for record in record_names]
        body = builder(loaded, settings)
        if not body or not any(line.strip() for line in body):
            raise ValueError(f"the {name} block came out empty")
        _, end = markers(name)
        # The end marker shares the source line, to keep the README short.
        source = _source_line(sources, settings["reports"].get(report))
        lines = [_begin_line(name, sources), *body, "", f"{source} {end}"]
        blocks[name] = "\n".join(lines)
    return blocks


# --- the README ---------------------------------------------------------------

def _span(readme, name):
    begin, end = markers(name)
    if readme.count(begin) != 1 or readme.count(end) != 1:
        raise ValueError(
            f"the README must hold the '{name}' block's two markers exactly "
            f"once each: {begin} ... --> and {end}")
    start = readme.index(begin)
    stop = readme.index(end) + len(end)
    if stop <= start:
        raise ValueError(f"the '{name}' block's end marker comes before its start")
    return start, stop


def current_blocks(readme):
    return {name: readme[slice(*_span(readme, name))] for name in BLOCKS}


def stale_blocks(readme, blocks):
    """The names of the blocks whose text in the README isn't the tool's."""
    current = current_blocks(readme)
    return [name for name in BLOCKS if current[name] != blocks[name]]


def render(readme, blocks):
    """The README with every block replaced by the tool's text."""
    for name in BLOCKS:
        start, stop = _span(readme, name)
        readme = readme[:start] + blocks[name] + readme[stop:]
    return readme


def main():
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="compare the README's blocks with the records "
                             "and write nothing; exit 1 if any is stale")
    parser.add_argument("--readme", default=str(ROOT / settings["readme"]),
                        help="the file to check or rewrite (default: the "
                             "repo's README.md)")
    args = parser.parse_args()

    path = Path(args.readme)
    readme = path.read_text(encoding="utf-8")
    blocks = build_blocks()
    stale = stale_blocks(readme, blocks)

    if args.check:
        if stale:
            print(f"STALE: {len(stale)} of {len(BLOCKS)} result blocks in "
                  f"{path.name} differ from the committed records: "
                  f"{', '.join(stale)}")
            print(f"Run `./.venv/Scripts/python {TOOL}` to rewrite them.")
            sys.exit(1)
        print(f"OK: all {len(BLOCKS)} result blocks in {path.name} equal "
              "what the committed records give.")
        return

    if not stale:
        print(f"All {len(BLOCKS)} result blocks are already up to date; "
              f"{path.name} not rewritten.")
        return
    path.write_text(render(readme, blocks), encoding="utf-8", newline="\n")
    print(f"Rewrote {len(stale)} result block(s) in {path.name}: "
          f"{', '.join(stale)}")


if __name__ == "__main__":
    main()
