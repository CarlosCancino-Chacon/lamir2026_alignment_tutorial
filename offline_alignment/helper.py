# -*- coding: utf-8 -*-
"""
Helpers for the offline alignment notebook.

Taken from the Musical Informatics course (WS2026): `alignment_1/alignment.py`,
`alignment_1/helper.py`, `alignment_1/Audio_Music_Alignment.ipynb` and
`alignment_2/metrics_utils.py`, Copyright (c) 2025 Carlos Cancino-Chacón,
MIT License (see LICENSE.md).
"""

import io
import subprocess
import sys
from typing import Dict, List, Optional, Set, Tuple, Union

import IPython.display as ipd
import libtsm
import numpy as np
import partitura as pt
from fastdtw import fastdtw
import matplotlib.patches as mpatches
from matplotlib import lines
from matplotlib import pyplot as plt
from IPython.display import Image, display
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from partitura.performance import PerformanceLike
from partitura.score import ScoreLike
from partitura.utils.fluidsynth import HAS_FLUIDSYNTH
from partitura.utils.misc import PathLike
from scipy.spatial import distance as sp_dist
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs
from synctoolbox.dtw.mrmsdtw import sync_via_mrmsdtw
from synctoolbox.dtw.utils import (
    compute_optimal_chroma_shift,
    make_path_strictly_monotonic,
    shift_chroma_vectors,
)
from synctoolbox.feature.chroma import (
    pitch_to_chroma,
    quantize_chroma,
    quantized_chroma_to_CENS,
)
from synctoolbox.feature.pitch import audio_to_pitch_features
from synctoolbox.feature.utils import estimate_tuning

RNG = np.random.RandomState(1984)
SAMPLE_RATE = 22050

CORRECT_COLOR = "tab:green"
WRONG_COLOR = "tab:red"
MISSED_COLOR = "tab:blue"
UNALIGNED_COLOR = "darkorange"

_USE_FLUIDSYNTH = None


def generate_example_sequences(
    lenX: int = 100,
    centers: int = 3,
    n_features: int = 5,
    maxreps: int = 4,
    minreps: int = 1,
    noise_scale: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Toy sequences: Y is a noisy, time-stretched X.

    Parameters
    ----------
    lenX : int
        Length of X.
    centers : int
        Number of classes of elements.
    n_features : int
        Feature dimensions.
    maxreps : int
        Max. repetitions of an element (exclusive).
    minreps : int
        Min. repetitions of an element.
    noise_scale : float
        Noise in Y.

    Returns
    -------
    X : np.ndarray
        Reference, (n, n_features).
    Y : np.ndarray
        Stretched sequence, (m, n_features).
    ground_truth_path : np.ndarray
        Indices of X and Y, (m, 2).
    """
    X, _ = make_blobs(n_samples=lenX, centers=centers, n_features=n_features)
    # Time stretching X! each element in sequence X is
    # repeated a random number of times
    # and then we add some noise to spice things up :)
    if minreps == maxreps:
        n_reps = np.ones(len(X), dtype=int) * minreps
    else:
        n_reps = RNG.randint(minreps, maxreps, len(X))
    y_idxs = [rp * [i] for i, rp in enumerate(n_reps)]
    y_idxs = np.array([el for reps in y_idxs for el in reps], dtype=int)
    # Add a bias, so that Y has a different "scaling" than X
    Y = X[y_idxs]
    # add some noise
    Y += noise_scale * RNG.randn(*Y.shape)
    ground_truth_path = np.column_stack((y_idxs, np.arange(len(Y))))
    return X, Y, ground_truth_path


def plot_alignment(X: np.ndarray, Y: np.ndarray, alignment_path: np.ndarray) -> None:
    """
    Plot two sequences and their alignment.

    Parameters
    ----------
    X : np.ndarray
        Reference sequence.
    Y : np.ndarray
        Sequence aligned to X.
    alignment_path : np.ndarray
        Indices of X and Y, (n, 2).
    """
    vmax = max(np.abs(X).max(), np.abs(Y).max())
    fig, axes = plt.subplots(2, sharex=True)
    for ax, Z, label in zip(axes, (X, Y), (r"$\mathbf{X}$", r"$\mathbf{Y}$")):
        ax.imshow(
            Z.T,
            cmap="gray",
            origin="lower",
            aspect="equal",
            interpolation=None,
            vmax=vmax,
            vmin=-vmax,
        )
        ax.set_ylabel(label)
        ax.set_xlim((-1, max(len(X), len(Y)) + 1))
        ax.set_ylim((-1, Z.shape[1] + 1))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.get_xaxis().set_ticks([])
        ax.get_yaxis().set_ticks([])

    for ref_idx, perf_idx in alignment_path:
        # Add line from one subplot to the other
        xyA = [ref_idx, 0]
        axes[0].plot(*xyA)
        xyB = [perf_idx, Y.shape[1] - 0.75]
        axes[1].plot(*xyB)
        transFigure = fig.transFigure.inverted()
        coord1 = transFigure.transform(axes[0].transData.transform(xyA))
        coord2 = transFigure.transform(axes[1].transData.transform(xyB))
        line = lines.Line2D(
            (coord1[0], coord2[0]),
            (coord1[1], coord2[1]),
            transform=fig.transFigure,
            color="red",
            linewidth=0.5,
        )
        fig.lines.append(line)

    plt.show()


def pairwise_distance_matrix(X: np.ndarray, Y: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """
    Local cost matrix.

    Parameters
    ----------
    X : np.ndarray
        First sequence.
    Y : np.ndarray
        Second sequence.
    metric : str
        Metric in `scipy.spatial.distance`.

    Returns
    -------
    C : np.ndarray
        Cost matrix, (n, m).
    """
    if X.ndim == 1:
        X, Y = np.atleast_2d(X, Y)
        X = X.T
        Y = Y.T
    return cdist(X, Y, metric=metric)


def accumulated_cost_matrix(C: np.ndarray) -> np.ndarray:
    """
    DTW accumulated cost.

    Parameters
    ----------
    C : np.ndarray
        Local cost matrix.

    Returns
    -------
    D : np.ndarray
        Accumulated cost matrix.
    """
    N, M = C.shape
    D = np.zeros((N, M))
    D[0, 0] = C[0, 0]
    for n in range(1, N):
        D[n, 0] = D[n - 1, 0] + C[n, 0]
    for m in range(1, M):
        D[0, m] = D[0, m - 1] + C[0, m]
    for n in range(1, N):
        for m in range(1, M):
            D[n, m] = C[n, m] + min(D[n - 1, m], D[n, m - 1], D[n - 1, m - 1])
    return D


def optimal_warping_path(D: np.ndarray) -> np.ndarray:
    """
    Backtrack the optimal path.

    Parameters
    ----------
    D : np.ndarray
        Accumulated cost matrix.

    Returns
    -------
    P : np.ndarray
        Warping path, (n, 2).
    """
    n, m = D.shape[0] - 1, D.shape[1] - 1
    P = [(n, m)]
    while n > 0 or m > 0:
        if n == 0:
            cell = (0, m - 1)
        elif m == 0:
            cell = (n - 1, 0)
        else:
            val = min(D[n - 1, m - 1], D[n - 1, m], D[n, m - 1])
            if val == D[n - 1, m - 1]:
                cell = (n - 1, m - 1)
            elif val == D[n - 1, m]:
                cell = (n - 1, m)
            else:
                cell = (n, m - 1)
        P.append(cell)
        n, m = cell
    P.reverse()
    return np.array(P)


def dynamic_time_warping(
    X: np.ndarray,
    Y: np.ndarray,
    metric: str = "euclidean",
    return_distance: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
    """
    Vanilla (slow) DTW.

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
    D = accumulated_cost_matrix(pairwise_distance_matrix(X, Y, metric=metric))
    warping_path = optimal_warping_path(D)
    if return_distance:
        return warping_path, D[-1, -1]
    return warping_path


def fluidsynth_works(timeout: float = 120) -> bool:
    """
    Check FluidSynth in a subprocess (it can crash the kernel).

    Parameters
    ----------
    timeout : float
        Seconds to wait.

    Returns
    -------
    works : bool
        True if the soundfont loads.
    """
    code = (
        "from partitura.utils.fluidsynth import HAS_FLUIDSYNTH, DEFAULT_SOUNDFONT\n"
        "assert HAS_FLUIDSYNTH\n"
        "from fluidsynth import Synth\n"
        "Synth().sfload(DEFAULT_SOUNDFONT)\n"
    )
    try:
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=timeout)
    except Exception:
        return False
    return result.returncode == 0


def render_audio(note_info: Union[ScoreLike, PerformanceLike], bpm: float = 120) -> np.ndarray:
    """
    Synthesize a score or performance.

    Parameters
    ----------
    note_info : Union[ScoreLike, PerformanceLike]
        Score or performance.
    bpm : float
        Tempo (scores only).

    Returns
    -------
    audio : np.ndarray
        Signal at `SAMPLE_RATE`.
    """
    global _USE_FLUIDSYNTH
    if _USE_FLUIDSYNTH is None:
        _USE_FLUIDSYNTH = HAS_FLUIDSYNTH and fluidsynth_works()
        print("Synthesis method:", "FluidSynth" if _USE_FLUIDSYNTH else "additive synthesis")
    if _USE_FLUIDSYNTH:
        return pt.utils.fluidsynth.synthesize_fluidsynth(
            note_info=note_info, samplerate=SAMPLE_RATE, bpm=bpm
        )
    return pt.utils.synth.synthesize(
        note_info=note_info, samplerate=SAMPLE_RATE, harmonic_dist=10, bpm=bpm
    )


def get_chroma_from_audio(
    audio: np.ndarray,
    tuning_offset: float,
    Fs: int,
    feature_rate: int,
    visualize: bool = False,
) -> np.ndarray:
    """
    Quantized chroma (Sync Toolbox).

    Parameters
    ----------
    audio : np.ndarray
        Signal.
    tuning_offset : float
        Tuning deviation (cents).
    Fs : int
        Sampling rate.
    feature_rate : int
        Frames per second.
    visualize : bool
        Plot intermediate steps.

    Returns
    -------
    chroma : np.ndarray
        (12, n).
    """
    f_pitch = audio_to_pitch_features(
        f_audio=audio,
        Fs=Fs,
        tuning_offset=tuning_offset,
        feature_rate=feature_rate,
        verbose=visualize,
    )
    f_chroma = pitch_to_chroma(f_pitch=f_pitch)
    return quantize_chroma(f_chroma=f_chroma)


def synchronize_and_sonify(
    warp_audio: np.ndarray,
    reference_audio: np.ndarray,
    Fs: int,
    feature_rate: int,
    step_weights: np.ndarray,
    threshold_rec: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Align two recordings and warp one onto the other.

    Parameters
    ----------
    warp_audio : np.ndarray
        Recording to warp.
    reference_audio : np.ndarray
        Recording that stays as it is.
    Fs : int
        Sampling rate.
    feature_rate : int
        Frames per second.
    step_weights : np.ndarray
        DTW step weights.
    threshold_rec : int
        MrMsDTW recursion threshold.

    Returns
    -------
    stereo : np.ndarray
        Reference (left) and warped audio (right).
    wp : np.ndarray
        Warping path in frames.
    """
    c_w = get_chroma_from_audio(warp_audio, estimate_tuning(warp_audio, Fs), Fs, feature_rate)
    c_r = get_chroma_from_audio(
        reference_audio, estimate_tuning(reference_audio, Fs), Fs, feature_rate
    )

    # Account for a possible key difference (typically 0 for the same work).
    cens_w = quantized_chroma_to_CENS(c_w, 201, 50, feature_rate)[0]
    cens_r = quantized_chroma_to_CENS(c_r, 201, 50, feature_rate)[0]
    shift = compute_optimal_chroma_shift(cens_w, cens_r)
    c_r = shift_chroma_vectors(c_r, shift)

    wp = sync_via_mrmsdtw(
        f_chroma1=c_w,
        f_chroma2=c_r,
        input_feature_rate=feature_rate,
        step_weights=step_weights,
        threshold_rec=threshold_rec,
        verbose=False,
    )
    wp = make_path_strictly_monotonic(wp)

    pitch_shift = -shift % 12
    if pitch_shift > 6:
        pitch_shift -= 12
    warp_shifted = libtsm.pitch_shift(warp_audio, pitch_shift * 100, order="tsm-res")

    time_map = wp.T / feature_rate * Fs
    time_map[time_map[:, 0] > len(warp_audio), 0] = len(warp_audio) - 1
    time_map[time_map[:, 1] > len(reference_audio), 1] = len(reference_audio) - 1
    y_warped = libtsm.hps_tsm(warp_shifted, time_map)

    L = min(len(reference_audio), y_warped.shape[0])
    stereo = np.column_stack((reference_audio[:L], y_warped[:L].reshape(-1)))
    return stereo, wp


def show_both_directions(
    first: np.ndarray,
    second: np.ndarray,
    work_name: str,
    Fs: int,
    feature_rate: int,
    step_weights: np.ndarray,
    threshold_rec: int,
    names: Tuple[str, str] = ("Piano", "Orchestra"),
) -> None:
    """
    Players with each recording as reference.

    Parameters
    ----------
    first : np.ndarray
        First recording.
    second : np.ndarray
        Second recording.
    work_name : str
        Title.
    Fs : int
        Sampling rate.
    feature_rate : int
        Frames per second.
    step_weights : np.ndarray
        DTW step weights.
    threshold_rec : int
        MrMsDTW recursion threshold.
    names : Tuple[str, str]
        Labels of the recordings.
    """
    params = (Fs, feature_rate, step_weights, threshold_rec)
    a, b = names
    print(f"=== {work_name} ===", flush=True)
    for name, audio in zip(names, (first, second)):
        print(f"{name} (original)", flush=True)
        ipd.display(ipd.Audio(audio, rate=Fs, normalize=True))

    for reference, warped, ref_name, warped_name in ((first, second, a, b), (second, first, b, a)):
        stereo, _ = synchronize_and_sonify(warped, reference, *params)
        print(
            f"{ref_name} as reference: {ref_name} (left) + TSM-warped {warped_name} (right)",
            flush=True,
        )
        ipd.display(ipd.Audio(stereo.T, rate=Fs, normalize=True))


def audio_alignment_errors(
    wp_sec: np.ndarray,
    score: ScoreLike,
    match_fn_1: PathLike,
    match_fn_2: PathLike,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Error of a warping path at each score onset.

    Parameters
    ----------
    wp_sec : np.ndarray
        Warping path in seconds, (2, n).
    score : ScoreLike
        Unfolded score.
    match_fn_1 : PathLike
        Match file of version 1.
    match_fn_2 : PathLike
        Match file of version 2.

    Returns
    -------
    error_sec : np.ndarray
        Errors in seconds of version 2.
    error_beat : np.ndarray
        Errors in score beats.
    """
    snote_array = score.note_array()
    onsets = np.unique(snote_array["onset_beat"])
    maps = []
    for match_fn in (match_fn_1, match_fn_2):
        performance, alignment = pt.load_match(match_fn)
        maps.append(
            pt.musicanalysis.performance_codec.get_time_maps_from_alignment(
                performance, snote_array, alignment
            )
        )
    (_, stime_to_ptime_1), (ptime_to_stime_2, stime_to_ptime_2) = maps
    prediction = np.interp(stime_to_ptime_1(onsets), wp_sec[0], wp_sec[1])
    return prediction - stime_to_ptime_2(onsets), ptime_to_stime_2(prediction) - onsets


def plot_tempo_curves(
    score: ScoreLike, alignments: Dict[str, tuple], interval: float = 2
) -> Figure:
    """
    Tempo curves from alignments.

    Parameters
    ----------
    score : ScoreLike
        Unfolded score.
    alignments : Dict[str, tuple]
        (performance, alignment) by name.
    interval : float
        Beats between tempo estimates.

    Returns
    -------
    fig : Figure
        Figure.
    """
    snote_array = score.note_array()
    onsets = np.unique(snote_array["onset_beat"])
    eval_times = np.arange(onsets.min(), onsets.max() + interval, interval)
    fig = Figure(figsize=(14, 5))
    ax = fig.subplots()
    for name, (performance, alignment) in alignments.items():
        _, stime_to_ptime = pt.musicanalysis.performance_codec.get_time_maps_from_alignment(
            performance, score, alignment, onset_aggregation_fun=np.min
        )
        tempo = 60 * np.diff(eval_times) / np.diff(stime_to_ptime(eval_times))
        ax.plot(eval_times[:-1], tempo, label=name, marker="x", alpha=0.8)
    ax.set_xticks(score.beat_map([m.start.t for m in score.iter_all(pt.score.Measure)]))
    ax.set_xlabel("Score time (beats)")
    ax.set_ylabel("Tempo (bpm)")
    ax.grid(axis="x")
    ax.legend(frameon=False)
    return fig


def align_to_reference(
    reference: np.ndarray,
    others: List[np.ndarray],
    names: List[str],
    Fs: int,
    feature_rate: int,
    step_weights: np.ndarray,
    threshold_rec: int,
) -> List[np.ndarray]:
    """
    Align several recordings to a reference and play each one warped.

    Parameters
    ----------
    reference : np.ndarray
        Recording that stays as it is.
    others : List[np.ndarray]
        Recordings to warp.
    names : List[str]
        Labels of the recordings in `others`.
    Fs : int
        Sampling rate.
    feature_rate : int
        Frames per second.
    step_weights : np.ndarray
        DTW step weights.
    threshold_rec : int
        MrMsDTW recursion threshold.

    Returns
    -------
    paths : List[np.ndarray]
        Warping path (in frames) of each recording, with the recording in the first
        row and the reference in the second.
    """
    paths = []
    for name, audio in zip(names, others):
        stereo, wp = synchronize_and_sonify(
            audio, reference, Fs, feature_rate, step_weights, threshold_rec
        )
        print(f"Reference (left) + TSM-warped {name} (right)", flush=True)
        ipd.display(ipd.Audio(stereo.T, rate=Fs, normalize=True))
        paths.append(wp)
    return paths


def plot_relative_tempo(
    paths: List[np.ndarray],
    names: List[str],
    feature_rate: int,
    window: float = 10.0,
) -> Figure:
    """
    Tempo of recordings relative to a reference.

    Parameters
    ----------
    paths : List[np.ndarray]
        Warping paths in frames (recording in the first row, reference in the second).
    names : List[str]
        Labels of the recordings.
    feature_rate : int
        Frames per second.
    window : float
        Seconds of the reference between tempo estimates.

    Returns
    -------
    fig : Figure
        Figure. A value of 2 means that the recording is twice as fast as the reference.
    """
    fig = Figure(figsize=(12, 4))
    ax = fig.subplots()
    for name, wp in zip(names, paths):
        t_other, t_ref = wp / feature_rate
        grid = np.arange(t_ref[0], t_ref[-1], window)
        ratio = np.diff(grid) / np.diff(np.interp(grid, t_ref, t_other))
        ax.plot(grid[:-1] + window / 2, ratio, label=name, marker="o", alpha=0.8)
    ax.axhline(1, color="gray", linestyle="--", label="Reference")
    ax.set_xlabel("Time in the reference (s)")
    ax.set_ylabel("Tempo relative to the reference")
    ax.legend(frameon=False)
    return fig


def download_youtube_audio(
    url: str,
    out_basename: str,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> str:
    """
    YouTube audio to WAV (yt-dlp).

    Parameters
    ----------
    url : str
        Video URL.
    out_basename : str
        Output name without extension.
    start_sec : Optional[float]
        Section start (s).
    end_sec : Optional[float]
        Section end (s).

    Returns
    -------
    path : str
        WAV file.
    """
    cmd = ["yt-dlp", "-x", "--audio-format", "wav", "--force-overwrites"]
    if start_sec is not None and end_sec is not None:
        cmd += ["--download-sections", f"*{start_sec}-{end_sec}"]
    cmd += ["-o", out_basename + ".%(ext)s", url]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "yt-dlp failed").strip())
    return out_basename + ".wav"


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


def alignment_to_sets(alignment: List[dict]) -> Tuple[Set[Tuple[str, str]], Set[str], Set[str]]:
    """
    Split an alignment by label.

    Parameters
    ----------
    alignment : List[dict]
        Note alignment.

    Returns
    -------
    matches : Set[Tuple[str, str]]
        (score_id, performance_id) pairs.
    deletions : Set[str]
        Score ids.
    insertions : Set[str]
        Performance ids.
    """
    matches = {
        (str(a["score_id"]), str(a["performance_id"])) for a in alignment if a["label"] == "match"
    }
    deletions = {str(a["score_id"]) for a in alignment if a["label"] == "deletion"}
    insertions = {str(a["performance_id"]) for a in alignment if a["label"] == "insertion"}
    return matches, deletions, insertions


def _draw_piano_roll(
    ax: Axes,
    note_array: np.ndarray,
    onset_key: str,
    duration_key: str,
    color: str,
    unaligned_ids: Set[str],
    selected_ids: Set[str],
) -> None:
    """Draw notes as rectangles."""
    for note in note_array:
        if str(note["id"]) not in selected_ids:
            continue
        ax.add_patch(
            Rectangle(
                (note[onset_key], note["pitch"] - 0.4),
                max(note[duration_key], 0.05),
                0.8,
                facecolor=UNALIGNED_COLOR if str(note["id"]) in unaligned_ids else color,
                edgecolor="none",
            )
        )


def plot_note_alignment(
    score_notes: np.ndarray,
    performance_notes: np.ndarray,
    prediction: List[dict],
    ground_truth: Optional[List[dict]] = None,
    beat_range: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 6),
) -> Figure:
    """
    Plot a note alignment, performance (top) and score (bottom).

    Parameters
    ----------
    score_notes : np.ndarray
        Score note array.
    performance_notes : np.ndarray
        Performance note array.
    prediction : List[dict]
        Note alignment.
    ground_truth : Optional[List[dict]]
        Colors pairs: correct (green), wrong (red), missed (blue).
    beat_range : Optional[Tuple[float, float]]
        Score range to plot (beats).
    title : Optional[str]
        Plot title.
    figsize : Tuple[float, float]
        Figure size.

    Returns
    -------
    fig : Figure
        Figure.
    """
    pred_matches, pred_del, pred_ins = alignment_to_sets(prediction)
    if ground_truth is None:
        gt_matches, gt_del, gt_ins = set(), set(), set()
    else:
        gt_matches, gt_del, gt_ins = alignment_to_sets(ground_truth)
    all_matches = pred_matches | gt_matches

    score_ids = {str(n["id"]) for n in score_notes}
    perf_ids = {str(n["id"]) for n in performance_notes}
    onset_beat = {str(n["id"]): n["onset_beat"] for n in score_notes}
    onset_sec = {str(n["id"]): n["onset_sec"] for n in performance_notes}
    pitch_of = {str(n["id"]): n["pitch"] for n in list(score_notes) + list(performance_notes)}

    # Select the notes that we plot
    if beat_range is not None:
        score_ids = {i for i in score_ids if beat_range[0] <= onset_beat[i] < beat_range[1]}
        partners = {p for s, p in all_matches if s in score_ids}
        t0 = min(onset_sec[p] for p in partners) - 0.3
        t1 = max(onset_sec[p] for p in partners) + 0.3
        perf_ids = {i for i in perf_ids if t0 <= onset_sec[i] <= t1}
        beat_lim = beat_range
        sec_lim = (t0, t1)
    else:
        beat_lim = (0, score_notes["onset_beat"].max() + 1)
        sec_lim = (0, performance_notes["onset_sec"].max() + 0.5)

    fig = Figure(figsize=figsize)
    ax_p, ax_s = fig.subplots(2, 1, gridspec_kw={"hspace": 0.55})
    _draw_piano_roll(
        ax_s,
        score_notes,
        "onset_beat",
        "duration_beat",
        "0.45",
        pred_del | gt_del,
        score_ids,
    )
    _draw_piano_roll(
        ax_p,
        performance_notes,
        "onset_sec",
        "duration_sec",
        "0.45",
        pred_ins | gt_ins,
        perf_ids,
    )

    # Draw the lines between the aligned notes
    for s, p in sorted(all_matches):
        if s not in score_ids or p not in perf_ids:
            continue
        if ground_truth is None:
            color, style, width, zorder = "0.2", "-", 0.7, 2
        elif (s, p) in pred_matches and (s, p) in gt_matches:
            color, style, width, zorder = CORRECT_COLOR, "-", 0.8, 2
        elif (s, p) in pred_matches:
            color, style, width, zorder = WRONG_COLOR, "-", 1.6, 4
        else:
            color, style, width, zorder = MISSED_COLOR, "--", 1.6, 3
        fig.add_artist(
            ConnectionPatch(
                xyA=(onset_sec[p], pitch_of[p] - 0.4),
                coordsA=ax_p.transData,
                xyB=(onset_beat[s], pitch_of[s] + 0.4),
                coordsB=ax_s.transData,
                color=color,
                linestyle=style,
                linewidth=width,
                zorder=zorder,
            )
        )

    pitches = [pitch_of[i] for i in score_ids | perf_ids]
    for ax, xlim, xlabel in [
        (ax_s, beat_lim, "Score time (beats)"),
        (ax_p, sec_lim, "Performance time (s)"),
    ]:
        ax.set_xlim(xlim)
        ax.set_ylim(min(pitches) - 2, max(pitches) + 2)
        ax.set_xlabel(xlabel)
    ax_s.set_ylabel("Score\nMIDI pitch")
    ax_p.set_ylabel("Performance\nMIDI pitch")
    # performance axis on top, so that the labels are not crossed by the lines between the notes
    ax_p.xaxis.tick_top()
    ax_p.xaxis.set_label_position("top")

    handles = [
        (
            Line2D([], [], color="0.2", label="aligned")
            if ground_truth is None
            else Line2D(
                [], [], color=CORRECT_COLOR, label="correct (in prediction and ground truth)"
            )
        )
    ]
    if ground_truth is not None:
        handles += [
            Line2D([], [], color=WRONG_COLOR, linewidth=1.6, label="wrong (only in prediction)"),
            Line2D(
                [],
                [],
                color=MISSED_COLOR,
                linestyle="--",
                linewidth=1.6,
                label="missed (only in ground truth)",
            ),
        ]
    handles += [
        mpatches.Patch(color=UNALIGNED_COLOR, label="note without partner (deletion / insertion)")
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(title if title is not None else "")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.14)
    return fig
