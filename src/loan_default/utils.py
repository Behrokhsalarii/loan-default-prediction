"""Small, dependency-light helpers shared by the pipeline scripts.

Nothing here fits anything on data: the module only handles seeds, logging, hashing,
JSON I/O, plotting defaults and environment fingerprints.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import numpy as np

LOGGER_NAME = "loan_default"


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------
def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    """Return the project logger, configured once.

    Warnings are *never* globally suppressed: a reviewer must be able to see
    convergence, leakage and encoding warnings in the run log.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


@contextmanager
def timed(label: str, logger: logging.Logger | None = None):
    """Log the wall-clock duration of a block (useful in a committed run log)."""
    logger = logger or get_logger()
    start = time.perf_counter()
    logger.info("START %s", label)
    try:
        yield
    finally:
        logger.info("DONE  %s (%.1fs)", label, time.perf_counter() - start)


# --------------------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------------------
def set_global_seed(seed: int) -> None:
    """Seed every RNG we use. Full bit-level determinism across BLAS threads is not
    guaranteed for multithreaded boosting, so every reported metric also carries a
    bootstrap confidence interval and a multi-seed stability check.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------------------
# Hashing / fingerprints
# --------------------------------------------------------------------------------------
def utc_note() -> str:
    """UTC timestamp used in provenance files and result headers."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_dataframe(df) -> str:
    """Deterministic content hash of a DataFrame (column order, dtypes and values)."""
    digest = hashlib.sha256()
    digest.update("|".join(map(str, df.columns)).encode("utf-8"))
    digest.update("|".join(map(str, df.dtypes.astype(str))).encode("utf-8"))
    digest.update(np.ascontiguousarray(df.to_numpy(dtype=str)).tobytes())
    return digest.hexdigest()


def git_sha(default: str = "unknown") -> str:
    """Best-effort short git SHA of the working tree."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return out.stdout.strip()
    except Exception:  # pragma: no cover - not a git checkout
        return default


def environment_fingerprint() -> dict[str, Any]:
    """Versions that produced the numbers, recorded in every result file."""
    import matplotlib
    import pandas as pd
    import sklearn

    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    for optional in ("xgboost", "lightgbm", "imbalanced-learn", "shap", "scipy"):
        try:
            module = __import__(optional.replace("-", "_"))
            versions[optional] = getattr(module, "__version__", "unknown")
        except Exception:  # pragma: no cover
            versions[optional] = "not installed"
    versions["git_sha"] = git_sha()
    return versions


# --------------------------------------------------------------------------------------
# JSON I/O with numpy-aware encoding
# --------------------------------------------------------------------------------------
class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):  # noqa: D102
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, tuple):
            return list(o)
        return super().default(o)


def json_dump(obj: Any, path: str | Path, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=indent, cls=_NumpyEncoder, ensure_ascii=False)
        fh.write("\n")
    return path


def json_load(path: str | Path) -> Any:
    with open(Path(path), "r", encoding="utf-8") as fh:
        return json.load(fh)


def require_results(*paths: str | Path) -> list[Any]:
    """Load result files, failing with an actionable message when the pipeline has not run."""
    loaded = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(
                f"Missing result file: {p}. Run `make reproduce` (or the numbered script "
                f"that produces it) before generating the report."
            )
        loaded.append(json_load(p))
    return loaded


# --------------------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------------------
def setup_matplotlib():
    """Configure a headless, deterministic matplotlib and return ``pyplot``."""
    cache = Path(tempfile.gettempdir()) / "loan_default_mpl"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "figure.autolayout": False,
    })
    return plt


PALETTE = {
    "primary": "#1f3b73",
    "secondary": "#c8102e",
    "accent": "#2a9d8f",
    "muted": "#8d99ae",
    "warning": "#e9c46a",
    "grid": "#d9dde3",
}


def save_figure(fig, name: str, figures_dir: str | Path) -> Path:
    """Save a figure to ``reports/figures/<name>.png`` and close it."""
    out = Path(figures_dir) / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Formatting helpers used by the report
# --------------------------------------------------------------------------------------
def fmt(value: Any, digits: int = 4) -> str:
    """Format a number for a markdown table without ever hiding its magnitude."""
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "—"
        return f"{value:,.{digits}f}"
    return str(value)


def pct(value: float, digits: int = 2) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def markdown_table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    """Render a markdown table (aligned pipes, no trailing whitespace, escaped cell pipes)."""
    def _cell(value) -> str:
        # A literal pipe inside a cell would silently break the table; escape it instead.
        return "" if value is None else str(value).replace("|", "\\|")

    headers = [_cell(h) for h in headers]
    rows = [[_cell(c) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, row)]
    line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = [
        "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |" for row in rows
    ]
    return "\n".join([line, sep, *body])
