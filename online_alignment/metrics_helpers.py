#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
Helper functions for the `alignment_metrics` notebook.

Extracted from `alignment_1/alignment.py` and `alignment_1/helper.py` of the Musical
Informatics course (WS2026), Copyright (c) 2025 The CP Musical Informatics Team,
MIT License (see LICENSE.md).
"""

import io
from typing import Any, Callable, Dict, List, Tuple, Union

import ipywidgets as widgets
import numpy as np
from fastdtw import fastdtw
from IPython.display import Image, display
from matplotlib.figure import Figure
from scipy.spatial import distance as sp_dist


def fast_dynamic_time_warping(
    X: np.ndarray,
    Y: np.ndarray,
    metric: str = "euclidean",
    return_distance: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
    """
    Approximate DTW.

    Parameters
    ----------
    X : np.ndarray
        First sequence.
    Y : np.ndarray
        Second sequence.
    metric : str
        Metric in `scipy.spatial.distance`.
    return_distance : bool
        Also return the distance.

    Returns
    -------
    warping_path : np.ndarray
        Indices of X and Y, (n, 2).
    dtwd : float
        DTW distance (if `return_distance`).
    """

    # Get distance measure from scipy dist
    dist = getattr(sp_dist, metric)
    dtwd, warping_path = fastdtw(X, Y, dist=dist)

    # Make path a numpy array
    warping_path = np.array(warping_path, dtype=int)

    if return_distance:
        return warping_path, dtwd

    return warping_path


def greedy_note_alignment(
    warping_path: np.ndarray,
    idx1: np.ndarray,
    note_array1: np.ndarray,
    idx2: np.ndarray,
    note_array2: np.ndarray,
) -> List[dict]:
    """
    Match notes of equal pitch along a warping path.

    Parameters
    ----------
    warping_path : np.ndarray
        Indices of both sequences.
    idx1 : np.ndarray
        Piano roll coordinates of the score notes.
    note_array1 : np.ndarray
        Score note array.
    idx2 : np.ndarray
        Piano roll coordinates of the performed notes.
    note_array2 : np.ndarray
        Performance note array.

    Returns
    -------
    alignment : List[dict]
        Note alignment.
    """
    note_alignment = []
    used_notes1 = []
    used_notes2 = []

    coord_info1 = idx1
    if idx1.shape[1] == 3:
        # Assume that the first column contains the correct MIDI pitch
        coord_info1 = np.column_stack((idx1, idx1[:, 0]))

    coord_info2 = idx2

    if idx2.shape[1] == 3:
        # Assume that the first column contains the correct MIDI pitch
        coord_info2 = np.column_stack((idx2, idx2[:, 0]))

    # loop over all notes in sequence 1
    for note1, coord1 in zip(note_array1, coord_info1):
        note1_id = note1["id"]
        pc1, s1, e1, pitch1 = coord1

        # find the coordinates of the note in the warping_path

        idx_in_warping_path = np.all([warping_path[:, 0] >= s1, warping_path[:, 0] <= e1], axis=0)
        # print(idx_in_warping_path, idx_in_warping_path.shape)
        range_in_sequence2 = warping_path[idx_in_warping_path, 1]
        max2 = np.max(range_in_sequence2)
        min2 = np.min(range_in_sequence2)

        # loop over all notes in sequence 2 and pick the notes with same pitch
        # and position
        for note2, coord2 in zip(note_array2, coord_info2):
            note2_id = note2["id"]
            pc2, s2, e2, pitch2 = coord2
            if note2_id not in used_notes2:
                if pitch2 == pitch1 and s2 <= max2 and e2 >= min2:

                    note_alignment.append(
                        {
                            "label": "match",
                            "score_id": note1_id,
                            "performance_id": str(note2_id),
                        }
                    )
                    used_notes2.append(str(note2_id))
                    used_notes1.append(note1_id)

        # check if a note has been found for the sequence 1 note,
        # otherwise add it as deletion
        if note1_id not in used_notes1:
            note_alignment.append({"label": "deletion", "score_id": note1_id})
            used_notes1.append(note1_id)

    # check again for all notes in sequence 2, if not used,
    # add them as insertions
    for note2 in note_array2:
        note2_id = note2["id"]
        if note2_id not in used_notes2:
            note_alignment.append(
                {
                    "label": "insertion",
                    "performance_id": str(note2_id),
                }
            )
            used_notes2.append(str(note2_id))

    return note_alignment


def dummy_linear_alignment(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Straight-line alignment.

    Parameters
    ----------
    X : np.ndarray
        First sequence.
    Y : np.ndarray
        Second sequence.

    Returns
    -------
    path : np.ndarray
        Indices of X and Y, (n, 2).
    """

    alignment_times_score = np.arange(X.shape[0])
    alignment_times_perf = np.floor(
        np.arange(X.shape[0]) * Y.shape[0] / X.shape[0],
    )

    linear_alignment = np.column_stack(
        [
            alignment_times_score,
            alignment_times_perf,
        ],
    ).astype(int)

    return linear_alignment


def figure_to_png(fig: Figure) -> bytes:
    """
    Figure as PNG.

    Parameters
    ----------
    fig : Figure
        Figure.

    Returns
    -------
    png : bytes
        PNG data.
    """
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    return buffer.getvalue()


def show_figure(fig: Figure) -> None:
    """
    Display a figure made without pyplot.

    Parameters
    ----------
    fig : Figure
        Figure.
    """
    display(Image(data=figure_to_png(fig)))


def interactive_figure(
    make_figure: Callable[..., Figure], controls: Dict[str, widgets.Widget]
) -> widgets.Image:
    """
    Image that is redrawn when a widget changes.

    Parameters
    ----------
    make_figure : Callable[..., Figure]
        Gets the widget values; must not use pyplot.
    controls : Dict[str, widgets.Widget]
        Widgets by argument name.

    Returns
    -------
    image : widgets.Image
        Image widget.
    """
    image = widgets.Image(format="png")

    def update(change: Any = None) -> None:
        """Redraw."""
        values = {name: control.value for name, control in controls.items()}
        image.value = figure_to_png(make_figure(**values))

    for control in controls.values():
        control.observe(update, names="value")
    update()
    return image
