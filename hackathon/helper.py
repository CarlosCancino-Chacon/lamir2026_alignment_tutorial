# -*- coding: utf-8 -*-
"""Helpers for the benchmark submission notebook.

Author: Carlos Cancino-Chacón
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BENCHMARK_URL = "https://github.com/pymatchmaker/matchmaker_benchmark.git"
BENCHMARK_DIR = Path("matchmaker_benchmark").resolve()
DATA_DIR = Path("data").resolve()


def get_benchmark() -> Path:
    """Clone the benchmark (branch for submissions) unless it is already there.

    Returns
    -------
    Path
        Folder of the benchmark.
    """
    if not BENCHMARK_DIR.exists():
        subprocess.run(
            ["git", "clone", "--branch", "submissions", BENCHMARK_URL, str(BENCHMARK_DIR)],
            check=True,
        )
    return BENCHMARK_DIR


def run_benchmark(script: str, *args: str) -> None:
    """Run a script of `matchmaker_eval` in a new process and show its output.

    Parameters
    ----------
    script : str
        Name of the script.
    args : str
        Command line arguments.
    """
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.setdefault("MATCHMAKER_DATA_DIR", str(DATA_DIR))
    command = [sys.executable, f"matchmaker_eval/{script}", *args]
    with subprocess.Popen(
        command,
        cwd=BENCHMARK_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        for line in process.stdout:
            # these are printed for every piece
            if not line.startswith("* "):
                print(line, end="", flush=True)
    if process.returncode:
        raise RuntimeError(f"{script} failed, see the output above")


def run_dir(name: str) -> Path:
    """Folder with the results of a submission on the validation fold."""
    return BENCHMARK_DIR / "results" / "runs" / "valid" / name


def results_table(name: str) -> pd.DataFrame:
    """Results of each validation piece.

    Parameters
    ----------
    name : str
        Name of the submission.

    Returns
    -------
    pd.DataFrame
        One row per piece, the worst first.
    """
    metrics = json.loads((run_dir(name) / "metrics.json").read_text())
    columns = ["index", "piece_id", "tracked", "mean_b", "median_b", "accuracy_0.5b", "rtf"]
    table = pd.DataFrame(metrics["pieces"]).reindex(columns=columns)
    return table.sort_values(["tracked", "mean_b"], ascending=[True, False]).set_index("index")


def plot_piece(
    name: str,
    index: Optional[int] = None,
) -> None:
    """Plot the estimated and the true score position over the performance.

    Parameters
    ----------
    name : str
        Name of the submission.
    index : int, optional
        Piece (column `index` of the results table). The worst one by default.
    """
    table = results_table(name)
    index = table.index[0] if index is None else index
    estimate = np.loadtxt(run_dir(name) / f"wp_{index}.tsv", skiprows=1, ndmin=2)
    truth = np.loadtxt(run_dir(name) / f"gt_{index}.tsv", skiprows=1, ndmin=2)

    plt.figure(figsize=(9, 4))
    plt.plot(truth[:, 0], truth[:, 1], label="ground truth", color="black")
    plt.plot(estimate[:, 0], estimate[:, 1], label=name, color="tab:red")
    plt.xlabel("performance time (s)")
    plt.ylabel("score position (beats)")
    plt.title(table.loc[index, "piece_id"])
    plt.legend()
    plt.tight_layout()
    plt.show()
