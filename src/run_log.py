"""Run logs: the one module that writes them (P4, PHI-174).

Every verb of ``main.py`` that produces a number opens a ``RunLog``. When the
verb ends, the log is written to its own folder:

    artifacts/runs/<date>-<time>_<verb>/run.json     the log
    artifacts/runs/<date>-<time>_<verb>/*.png        the run's plots

The folder is gitignored, so writing a log never changes ``git status``.

A log holds what is needed to say where a number came from:

    git_commit, git_dirty   the code: its commit, and whether any file
                            differed from that commit when the run started
    inputs                  SHA-256 and size of every data file the run read
    config                  the settings the run used
    seed                    every seed the run used
    metrics                 the numbers the run produced
    runtime_seconds, started, finished, command, environment, plots, status

Use it as a context manager, so a run that fails is still logged (with
``status: failed``)::

    with RunLog("train-models", config=cfg, seed={...},
                input_files=[cfg.PRICE_FILE]) as run:
        ...
        run.add_metrics(accuracy=0.51)
        plot(save_path=run.plot_path("plot.png"))
"""
import datetime
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from src.config.paths import REPO_ROOT, RUNS_DIR

LOG_NAME = "run.json"

# Versions recorded in every log (when the package is installed).
PACKAGES = ("numpy", "pandas", "scikit-learn", "tensorflow", "keras",
            "statsmodels", "pandas_ta", "matplotlib")


def git_state(repo_root=REPO_ROOT):
    """The code's commit and whether the tree differs from it.

    "Dirty" means ``git status --porcelain`` lists anything: a changed
    tracked file or a new untracked one (ignored files don't count). Outside
    a git repo, or without git, the answers are ``None``: unknown, which is
    not the same as clean.
    """
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo_root, capture_output=True,
                              text=True, check=True).stdout

    try:
        inside = git("rev-parse", "--show-toplevel").strip()
        if Path(inside).resolve() != Path(repo_root).resolve():
            raise ValueError("repo_root is inside another repo, not a repo itself")
        commit = git("rev-parse", "HEAD").strip()
        changed = [" ".join(line.split(maxsplit=1))
                   for line in git("status", "--porcelain").splitlines()
                   if line.strip()]
    except (OSError, subprocess.CalledProcessError, ValueError):
        return {"git_commit": None, "git_dirty": None, "git_changed_files": None}
    return {"git_commit": commit, "git_dirty": bool(changed),
            "git_changed_files": changed}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _shown_path(path, repo_root):
    """A path as written in a log: relative to the repo, forward slashes."""
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def hash_inputs(files, repo_root=REPO_ROOT):
    """``{path: {"sha256", "bytes"}}`` for every input file. A missing file
    is an error: a run can't be logged against data that isn't there."""
    hashed = {}
    for path in files:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"input file not found: {path}")
        hashed[_shown_path(path, repo_root)] = {
            "sha256": sha256_file(path), "bytes": path.stat().st_size}
    return hashed


def to_plain(value, repo_root=REPO_ROOT):
    """Make a value JSON can hold: NumPy numbers and arrays, tuples, dates and
    paths become plain numbers, lists and strings."""
    if isinstance(value, dict):
        return {str(key): to_plain(item, repo_root) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_plain(item, repo_root) for item in value]
    if isinstance(value, Path):
        return _shown_path(value, repo_root)
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    if hasattr(value, "tolist"):            # NumPy scalars and arrays
        return to_plain(value.tolist(), repo_root)
    if isinstance(value, float) and value != value:
        return None                         # NaN has no JSON spelling
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def config_snapshot(config, repo_root=REPO_ROOT):
    """The config object as a plain dictionary. Paths inside the repo are
    written relative to it, so a log reads the same on any machine."""
    root = Path(repo_root).resolve()
    snapshot = {}
    for key, value in sorted(vars(config).items()):
        if isinstance(value, str) and Path(value).is_absolute():
            try:
                Path(value).resolve().relative_to(root)
                value = Path(value)
            except ValueError:
                pass
        snapshot[key] = to_plain(value, repo_root)
    return snapshot


def environment():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions}


class RunLog:
    """One run's log. See the module's notes."""

    def __init__(self, verb, *, config, seed, input_files, runs_dir=None,
                 repo_root=REPO_ROOT, command=None):
        self._clock = time.perf_counter()
        self._started = datetime.datetime.now().astimezone()
        self._repo_root = repo_root
        self.verb = verb
        self.metrics = {}
        self._plots = []
        self._written = False
        self._record = {
            "verb": verb,
            "command": command if command is not None else " ".join(
                ["python", *(Path(sys.argv[0]).name, *sys.argv[1:])]),
            **git_state(repo_root),
            "inputs": hash_inputs(input_files, repo_root),
            "config": config_snapshot(config, repo_root),
        }
        # A dictionary the verb may add to while it runs (a model reports its
        # own seed only once it is built).
        self.seed = dict(seed)
        runs_dir = Path(runs_dir) if runs_dir else RUNS_DIR
        name = f"{self._started:%Y%m%d-%H%M%S}_{verb}"
        self.folder = runs_dir / name
        attempt = 1
        while self.folder.exists():
            attempt += 1
            self.folder = runs_dir / f"{name}_{attempt}"
        self.folder.mkdir(parents=True)
        self.path = self.folder / LOG_NAME

    def add_metrics(self, **metrics):
        """Add numbers to the log. A name given twice keeps the later value."""
        self.metrics.update(metrics)

    def plot_path(self, filename):
        """Where to save a plot of this run. The file is listed in the log."""
        if filename not in self._plots:
            self._plots.append(filename)
        return self.folder / filename

    def finish(self, status="finished", error=None):
        finished = datetime.datetime.now().astimezone()
        record = dict(self._record)
        record.update({
            "status": status,
            "started": self._started.isoformat(timespec="seconds"),
            "finished": finished.isoformat(timespec="seconds"),
            "runtime_seconds": round(time.perf_counter() - self._clock, 2),
            "seed": to_plain(self.seed, self._repo_root),
            "metrics": to_plain(self.metrics, self._repo_root),
            "plots": [name for name in self._plots if (self.folder / name).exists()],
            "environment": environment(),
        })
        if error is not None:
            record["error"] = error
        self.path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8", newline="\n")
        self._written = True
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.finish()
        else:
            self.finish(status="failed", error=f"{kind.__name__}: {value}")
        print(f"Run log: {self.path}")
        return False
