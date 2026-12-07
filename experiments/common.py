"""Shared helpers for the experiment scripts: metadata, export, plotting style."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
RESULTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))

from engines import __version__  # noqa: E402

# Reference categorical slots 1-3 (validated palette), neutral for references
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
NEUTRAL = "#8a8985"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def git_commit():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                      stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "engines"], cwd=ROOT).decode().strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def metadata(script: str, **settings):
    import scipy
    return dict(script=script, engine_version=__version__, git_commit=git_commit(),
                date_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                machine=f"{platform.system()} {platform.machine()}", settings=settings)


def save(name: str, rows: list[dict], meta: dict):
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{name}.csv", index=False)
    with open(RESULTS / f"{name}.json", "w") as f:
        json.dump(dict(metadata=meta, rows=rows), f, indent=1, default=float)
    print(f"-> results/{name}.csv / .json ({len(rows)} rows)")
    return df


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
        "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
        "lines.linewidth": 2, "legend.frameon": False, "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    return plt
