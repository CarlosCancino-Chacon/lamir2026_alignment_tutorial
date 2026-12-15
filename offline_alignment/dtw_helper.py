# -*- coding: utf-8 -*-
"""
Helpers for the DTW tutorial: which cells do FastDTW and MrMsDTW compute?

Author: Carlos Cancino-Chacón
"""

import importlib
from typing import Callable, List, NamedTuple, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from synctoolbox.dtw import mrmsdtw

_fastdtw = importlib.import_module("fastdtw.fastdtw")

LEVEL_COLORS = ListedColormap(["white", "#a6c8ff"])


class Level(NamedTuple):
    """Cells computed at one resolution."""

    shape: Tuple[int, int]
    mask: np.ndarray  # True where a cell was computed
    path: np.ndarray  # (L, 2)
    n_computed: int  # including cells computed twice
    largest_block: int  # cells held in memory at once


def cosine_cost(x: np.ndarray, y: np.ndarray) -> float:
    """Local cost of the Sync Toolbox: 1 + cosine distance, between 1 and 2.

    Parameters
    ----------
    x : np.ndarray
        Feature vector.
    y : np.ndarray
        Feature vector.

    Returns
    -------
    float
        Cost.
    """
    return 2 - np.dot(x, y) / (np.sqrt(np.dot(x, x) * np.dot(y, y)) + 1e-9)


def fastdtw_levels(
    X: np.ndarray,
    Y: np.ndarray,
    radius: int,
    dist: Callable = cosine_cost,
) -> List[Level]:
    """Run FastDTW and keep the search window of every level.

    Parameters
    ----------
    X : np.ndarray
        First sequence, (n, n_features).
    Y : np.ndarray
        Second sequence, (m, n_features).
    radius : int
        Neighborhood around the projected path.
    dist : Callable
        Local cost.

    Returns
    -------
    List[Level]
        From coarse to fine.
    """
    # the steps of the `fastdtw` package, one by one
    reduce_by_half = getattr(_fastdtw, "__reduce_by_half")
    expand_window = getattr(_fastdtw, "__expand_window")
    constrained_dtw = getattr(_fastdtw, "__dtw")
    levels: List[Level] = []

    def run(x, y):
        n, m = len(x), len(y)
        if n < radius + 2 or m < radius + 2:
            window = None
        else:
            coarse_path = run(reduce_by_half(x), reduce_by_half(y))
            window = expand_window(coarse_path, n, m, radius)
        _, path = constrained_dtw(x, y, window, dist)
        mask = np.ones((n, m), dtype=bool)
        if window is not None:
            mask[:] = False
            mask[tuple(np.array(window).T)] = True
        size = int(mask.sum())
        levels.append(Level((n, m), mask, np.array(path), size, size))
        return path

    run(np.asarray(X, dtype=float), np.asarray(Y, dtype=float))
    return levels


def mrmsdtw_levels(**kwargs) -> Tuple[np.ndarray, List[Level]]:
    """Run `sync_via_mrmsdtw` and record the rectangles it computes.

    Parameters
    ----------
    kwargs
        Arguments of `sync_via_mrmsdtw`.

    Returns
    -------
    wp : np.ndarray
        Warping path, (2, L).
    levels : List[Level]
        From coarse to fine.
    """
    original = mrmsdtw.compute_cost_matrices_between_anchors
    calls = []

    def record(**call):
        calls.append((call["f_chroma1"].shape[1], call["f_chroma2"].shape[1], call["anchors"]))
        return original(**call)

    mrmsdtw.compute_cost_matrices_between_anchors = record
    try:
        wp = mrmsdtw.sync_via_mrmsdtw(**kwargs)
    finally:
        mrmsdtw.compute_cost_matrices_between_anchors = original

    levels = {}
    for n, m, anchors in calls:
        mask, sizes = levels.setdefault((n, m), (np.zeros((n, m), dtype=bool), []))
        anchors = anchors.astype(int)
        for k in range(anchors.shape[1] - 1):
            rows = slice(anchors[0, k], anchors[0, k + 1] + 1)
            cols = slice(anchors[1, k], anchors[1, k + 1] + 1)
            mask[rows, cols] = True
            sizes.append(mask[rows, cols].size)

    return wp, [
        Level(shape, mask, None, sum(sizes), max(sizes)) for shape, (mask, sizes) in levels.items()
    ]


def plot_levels(levels: List[Level], title: str) -> None:
    """Show the computed cells (blue) of every level, and the path if known.

    Parameters
    ----------
    levels : List[Level]
        From coarse to fine.
    title : str
        Title of the figure.
    """
    n_cols = min(len(levels), 4)
    n_rows = int(np.ceil(len(levels) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 2.2 * n_rows), squeeze=False)
    for ax in axes.flat[len(levels) :]:
        ax.axis("off")
    for number, (ax, level) in enumerate(zip(axes.flat, levels), start=1):
        ax.imshow(
            level.mask,
            origin="lower",
            aspect="auto",
            cmap=LEVEL_COLORS,
            vmin=0,
            vmax=1,
            interpolation="antialiased",
        )
        if level.path is not None:
            ax.plot(level.path[:, 1], level.path[:, 0], color="red", linewidth=1)
        share = level.mask.mean()
        ax.set_title(
            f"Level {number}: {level.shape[0]} x {level.shape[1]} ({share:.0%})", fontsize=9
        )
        ax.tick_params(labelsize=7)
    fig.suptitle(title)
    fig.supxlabel("Sequence Y (frames)", fontsize=9)
    fig.supylabel("Sequence X (frames)", fontsize=9)
    plt.tight_layout()
    plt.show()


def position_in_y(path: np.ndarray) -> np.ndarray:
    """Mean frame of Y aligned to every frame of X.

    Parameters
    ----------
    path : np.ndarray
        Warping path, (L, 2).

    Returns
    -------
    np.ndarray
        One value per frame of X.
    """
    return np.bincount(path[:, 0], weights=path[:, 1]) / np.bincount(path[:, 0])
