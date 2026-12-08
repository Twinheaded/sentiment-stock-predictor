"""P5 (PHI-175) Phase C: the README's result figures.

Written before the tool and the README.

* Every result figure in ``README.md`` sits in a block that
  ``tools/readme_results.py`` writes from a committed record in
  ``docs/analysis/``. The blocks in the README equal what the tool writes.
* A changed record makes the check fail.
* No block is empty, and each names the record it came from.
* The prose outside the blocks carries no result figure.
* The README says what it has to say and leaves out what it must not hold.
"""
import json
import re
import shutil
import subprocess
import sys

import pytest

from src.config.paths import REPO_ROOT
from tools import readme_results

README = REPO_ROOT / "README.md"
BLOCKS = ["summary", "classification", "forecaster", "reproduce", "leak"]


@pytest.fixture(scope="module")
def readme():
    return README.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def blocks():
    return readme_results.build_blocks()


def _copy_of_the_records(tmp_path):
    """The committed records, copied so that one can be altered."""
    settings = readme_results.load_settings()
    folder = tmp_path / "records"
    folder.mkdir()
    records = {}
    for name, relative in settings["records"].items():
        target = folder / (REPO_ROOT / relative).name
        shutil.copyfile(REPO_ROOT / relative, target)
        records[name] = target
    return records


# --- the blocks ---------------------------------------------------------------

def test_the_tool_writes_exactly_the_expected_blocks(blocks):
    assert sorted(blocks) == sorted(BLOCKS)


@pytest.mark.parametrize("name", BLOCKS)
def test_no_block_is_empty_and_each_names_its_record(blocks, name):
    text = blocks[name]
    assert len(text.strip().splitlines()) >= 2
    assert re.search(r"\d", text)
    assert "docs/analysis/" in text and ".json" in text


@pytest.mark.parametrize("name", BLOCKS)
def test_the_readme_holds_each_block_once(readme, name):
    begin, end = readme_results.markers(name)
    assert readme.count(begin) == 1
    assert readme.count(end) == 1
    assert readme.index(begin) < readme.index(end)


def test_the_blocks_in_the_readme_equal_what_the_tool_writes(readme, blocks):
    assert readme_results.stale_blocks(readme, blocks) == []
    assert readme_results.render(readme, blocks) == readme


def test_the_check_command_passes_and_writes_nothing():
    before = README.read_bytes()
    done = subprocess.run(
        [sys.executable, "tools/readme_results.py", "--check"], cwd=REPO_ROOT,
        capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr
    assert README.read_bytes() == before


@pytest.mark.parametrize("record, change, block", [
    ("classification", lambda d: d["runs"][0]["enhanced"].update(accuracy=0.75),
     "classification"),
    ("classification", lambda d: d["runs"][0]["split"].update(test=599),
     "summary"),
    ("forecaster_honest", lambda d: d["runs"][0]["test"].update(mae=1.0),
     "forecaster"),
    ("forecaster_as_found", lambda d: d["summary"]["test_mae"].update(mean=2.0),
     "leak"),
    ("reproduce_reference", lambda d: d.update(tolerance_dollars=0.5),
     "reproduce"),
])
def test_a_changed_record_makes_the_check_fail(tmp_path, readme, record,
                                               change, block):
    records = _copy_of_the_records(tmp_path)
    data = json.loads(records[record].read_text(encoding="utf-8"))
    change(data)
    records[record].write_text(json.dumps(data), encoding="utf-8")

    altered = readme_results.build_blocks(records=records)
    assert block in readme_results.stale_blocks(readme, altered)


def test_the_check_command_fails_on_a_stale_readme(tmp_path):
    stale = tmp_path / "README.md"
    text = README.read_text(encoding="utf-8")
    begin, _ = readme_results.markers("summary")
    stale.write_text(text.replace(begin, begin + "\nan extra line"),
                     encoding="utf-8", newline="\n")
    done = subprocess.run(
        [sys.executable, "tools/readme_results.py", "--check",
         "--readme", str(stale)], cwd=REPO_ROOT,
        capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 1
    assert "summary" in done.stdout


# --- what the blocks say ------------------------------------------------------

def test_the_figures_are_the_records_figures(blocks):
    """Spot checks against the committed records, read here directly."""
    p2 = json.loads((REPO_ROOT / "docs/analysis/p2-results-data.json")
                    .read_text(encoding="utf-8"))
    headline = p2["runs"][0]
    assert headline["id"] == "headline"
    assert f"{headline['split']['test']:,}" in blocks["summary"]
    assert f"{headline['baseline']['accuracy'] * 100:.1f}%" in blocks["summary"]
    assert f"{headline['enhanced']['accuracy'] * 100:.1f}%" in blocks["summary"]
    assert headline["verdict"] in blocks["summary"]
    for run in p2["runs"]:
        assert run["label"].split(": ", 1)[1] in blocks["classification"]
        assert str(run["split"]["test"]) in blocks["classification"]

    honest = json.loads((REPO_ROOT / "docs/analysis/p4-regression-honest.json")
                        .read_text(encoding="utf-8"))
    found = json.loads((REPO_ROOT / "docs/analysis/p4-regression-as-found.json")
                       .read_text(encoding="utf-8"))
    assert f"${honest['summary']['test_mae']['mean']:.2f}" in blocks["summary"]
    assert f"${honest['naive_forecast']['mae']:.2f}" in blocks["summary"]
    assert "does not beat the naive forecast" in blocks["summary"]
    for record in (honest, found):
        for run in record["runs"]:
            assert f"${run['test']['mae']:.2f}" in blocks["forecaster"]
    for count in (honest["data"]["train_samples"],
                  honest["data"]["validation_samples"],
                  honest["data"]["test_samples"], found["data"]["train_samples"]):
        assert str(count) in blocks["forecaster"]
    assert f"${found['summary']['test_mae']['mean']:.2f}" in blocks["leak"]
    assert "RESULT: MATCH" in blocks["reproduce"]


def test_the_exploratory_run_is_labelled(blocks):
    rows = [line for line in blocks["classification"].splitlines()
            if "dollar-level price features removed" in line]
    assert len(rows) == 1
    assert "exploratory" in rows[0].lower()


# --- the prose ----------------------------------------------------------------

# Decimals allowed outside the blocks: the two 2025 figures quoted as history,
# the data licence's version, the Python version and the dataset paper's
# arXiv number.
ALLOWED_DECIMALS = {"0.22", "0.57", "4.0", "3.12", "2402.06698"}


def _prose(readme):
    """The README with the tool's blocks and code blocks taken out."""
    for name in BLOCKS:
        begin, end = readme_results.markers(name)
        readme = readme[:readme.index(begin)] + readme[readme.index(end):]
    return re.sub(r"```.*?```", "", readme, flags=re.DOTALL)


def test_the_prose_carries_no_result_figure(readme):
    prose = _prose(readme)
    assert "%" not in prose
    assert not re.search(r"\$\s?\d", prose)
    decimals = set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", prose))
    assert decimals <= ALLOWED_DECIMALS


def test_the_readme_says_what_it_must(readme):
    prose = " ".join(readme.split())
    for phrase in [
        "no measurable effect",
        "does not beat the naive forecast",
        "python main.py reproduce",
        "RESULT: MATCH",
        "within tolerance",
        "FNSPID",
        "CC BY-NC 4.0",
        "0.22",
        "0.57",
        "docs/analysis/p2-results.md",
        "docs/analysis/p4-regression.md",
        "docs/audit/AUDIT_2026-07-25.md",
        "data/README.md",
        "two Windows machines, not on macOS or Linux",  # P6: laptop + GitHub's machine
    ]:
        assert phrase in prose, phrase


@pytest.mark.parametrize("unwanted", [
    "D:\\", "C:\\", "Users", "_Workspace",
    "0.5234", "0.5678", "0.0842", "2.34", "3.67",   # AUD-002's figures
    "regression_main",      # AUD-008's command
    "GRU_3_layers",
    "collect-news", "Alpha Vantage", "VADER", "TextBlob",
    "Comprehensive Codebase Analysis",
    "MIT", "Apache",        # no licence for the code is stated yet
])
def test_the_readme_leaves_out(readme, unwanted):
    assert unwanted not in readme


def test_the_readme_holds_no_student_id(readme):
    """Banned by its shape, a run of exactly nine digits, so that this file
    doesn't hold the ID either."""
    assert not re.search(r"(?<!\d)\d{9}(?!\d)", readme)


def test_this_test_file_holds_no_student_id_or_local_folder_name():
    source = open(__file__, encoding="utf-8").read()
    assert not re.search(r"(?<!\d)\d{9}(?!\d)", source)
    assert not re.search(r"\d{3}_Workspace", source)


def test_the_plot_caption_says_the_dashed_line_is_not_skill(readme):
    prose = " ".join(readme.split())
    assert "starts from the latest known close" in prose
    assert "the naive forecast has the lower one-day-ahead error on every seed" in prose


def test_the_readme_names_who_built_it(readme):
    assert "Built by Philipus Sanjaya directing Claude Code" in readme
    assert "the author" not in readme


def test_the_readme_does_not_say_the_repo_is_public(readme):
    assert not re.search(r"\bpublic(ly)?\b", readme, flags=re.IGNORECASE)


def test_the_readme_is_short_and_shows_one_committed_plot(readme):
    assert len(readme.splitlines()) <= 160
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme)
    assert len(images) == 1
    assert images[0].startswith("docs/")
    image = REPO_ROOT / images[0]
    assert image.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    tracked = subprocess.run(["git", "ls-files", "--", images[0]], cwd=REPO_ROOT,
                             capture_output=True, text=True).stdout.strip()
    assert tracked == images[0]


def test_every_file_the_readme_links_to_exists(readme):
    links = re.findall(r"\]\(([^)#]+)\)", readme)
    paths = re.findall(r"`((?:docs|data|tools|src|configs|tests)/[^`*<>]+)`", readme)
    for target in links + paths:
        if target.startswith("http"):
            continue
        assert (REPO_ROOT / target).exists(), target
