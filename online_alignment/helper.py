#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
Plots, players and evaluation code for `real_time_alignment.ipynb`.

See LICENSE.md for the sources.
"""

import base64
import html
import io
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import librosa
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import partitura as pt
from IPython.display import HTML, Audio, clear_output, display
from matchmaker import Matchmaker
from matchmaker.features.midi import CHORD_THRESHOLD, onset_pianoroll
from matchmaker.features.processor import KorzeniowskiObservation, Processor
from matchmaker.io.audio import QUEUE_TIMEOUT
from matchmaker.io.stream import STREAM_END
from matchmaker.utils.eval import evaluate_alignment, resolve_gt
from partitura.musicanalysis.performance_codec import get_time_maps_from_alignment
from scipy.interpolate import interp1d

PathLike = Union[str, Path]

# Score followers shown in the MIDI player
METHODS = {"pfkorz": "Particle Filter", "outerhmm": "Outer Product HMM", "arzt": "OLTW Arzt"}

FRAME_RATES = {
    "pfkorz": "fixed frame rate (one frame every 0.01 s)",
    "outerhmm": "variable frame rate (every note-on event)",
    "arzt": f"variable frame rate, with a window ({CHORD_THRESHOLD * 1000:.0f} ms)",
}

FEATURE_PLAYER = """
<div style="font-family: sans-serif; background: white; color: black; width: __W__px">
  <img src="data:image/png;base64,__SCORE__" style="width: 100%">
  <canvas id="c" width="__W__" height="__H__"></canvas>
  <div style="display: flex; gap: 8px; align-items: center">
    <button id="play" style="width: 80px">&#9654; Play</button>
    <button id="prev" title="previous frame">&#9664;</button>
    <button id="next" title="next frame">&#9654;</button>
    <input id="slider" type="range" min="1" max="__N__" value="__N__" style="flex: 1">
    <span id="label" style="width: 190px; font-size: 12px"></span>
  </div>
  <audio id="audio" src="data:audio/wav;base64,__AUDIO__"></audio>
</div>
<script>
  const $ = (id) => document.getElementById(id);
  const canvas = $("c"), ctx = canvas.getContext("2d"), audio = $("audio"), slider = $("slider");
  const nFrames = __N__, hop = __HOP__, left = __LEFT__, top_ = __TOP__, width = __WIDTH__, height = __HEIGHT__;
  const image = new Image();

  // Show the features of the first k frames and hide the "future"
  function draw(k) {
    ctx.drawImage(image, 0, 0);
    const x = left + width * k / nFrames;
    ctx.fillStyle = "white";
    ctx.fillRect(x, top_, left + width - x, height);
    ctx.fillStyle = "red";
    ctx.fillRect(x - 1, top_, 2, height);
    slider.value = k;
    $("label").textContent = "frame " + k + "/" + nFrames + " (" + (k * hop).toFixed(2) + " s)";
  }

  function stop() {
    audio.pause();
    $("play").innerHTML = "&#9654; Play";
  }

  // While playing, the audio clock decides which frame is shown
  function animate() {
    if (audio.paused) return;
    draw(Math.min(nFrames, Math.floor(audio.currentTime / hop) + 1));
    requestAnimationFrame(animate);
  }

  $("play").onclick = () => {
    if (!audio.paused) return stop();
    const k = Number(slider.value);
    audio.currentTime = k < nFrames ? (k - 1) * hop : 0;
    audio.play().then(() => { $("play").innerHTML = "&#10074;&#10074; Pause"; animate(); });
  };
  audio.onended = () => { stop(); draw(nFrames); };
  // Frame by frame (without audio)
  slider.oninput = () => { stop(); draw(Number(slider.value)); };
  $("prev").onclick = () => { stop(); draw(Math.max(1, Number(slider.value) - 1)); };
  $("next").onclick = () => { stop(); draw(Math.min(nFrames, Number(slider.value) + 1)); };
  image.onload = () => draw(nFrames);
  image.src = "data:image/png;base64,__FEATURES__";
</script>
"""

MIDI_PLAYER = """
<div style="font-family: sans-serif; background: white; color: black; width: 900px; padding: 4px">
  <div style="display: flex; gap: 8px; align-items: center">
    <label>Method: <select id="method"></select></label>
    <span id="label" style="margin-left: auto; font-size: 13px"></span>
  </div>
  <canvas id="c" width="900" height="360"></canvas>
  <div style="display: flex; gap: 8px; align-items: center">
    <button id="play" style="width: 80px">&#9654; Play</button>
    <button id="prev" title="previous frame">&#9664;</button>
    <button id="next" title="next frame">&#9654;</button>
    <input id="slider" type="range" min="1" value="1" style="flex: 1">
  </div>
  <audio id="audio" src="data:audio/wav;base64,__AUDIO__"></audio>
</div>
<script>
  const $ = (id) => document.getElementById(id);
  const ctx = $("c").getContext("2d"), audio = $("audio"), slider = $("slider");
  const runs = __RUNS__, names = __NAMES__;
  let frames;
  // Layout of the plot: the last N input frames move from the processor (right) to the follower (left)
  const N = 10, left = 40, side = 190, x0 = left + side, x1 = 900 - side, height = 360, rows = 88;

  function draw(k) {  // k = number of input frames received so far
    ctx.clearRect(0, 0, 900, height);
    ctx.fillStyle = "#440154"; ctx.fillRect(x0, 0, x1 - x0, height);
    ctx.fillStyle = "#2e7d32"; ctx.fillRect(left, 0, side, height);
    ctx.fillStyle = "#6a1b9a"; ctx.fillRect(x1, 0, side, height);
    const w = (x1 - x0) / N, h = height / rows;
    for (let j = 0; j < N; j++) {
      const frame = frames[k - N + j];
      if (!frame) continue;
      ctx.fillStyle = "#fde725";
      frame.keys.forEach((key) => ctx.fillRect(x0 + j * w, height - (key + 1) * h, w - 1, h));
    }
    ctx.font = "11px sans-serif"; ctx.fillStyle = "black"; ctx.textAlign = "right";
    for (let octave = 1; octave <= 7; octave++) {  // the C's (key 3 is C1)
      ctx.fillText("C" + octave, left - 6, height - (12 * octave - 9) * h);
    }
    ctx.fillStyle = "white"; ctx.textAlign = "center"; ctx.font = "16px sans-serif";
    ctx.fillText("Score Follower ←", left + side / 2, 40);
    ctx.fillText("← MIDI Processor", x1 + side / 2, 40);
    const beat = k > 0 ? frames[k - 1].beat.toFixed(2) : "-";
    ctx.fillText("Estimated position", left + side / 2, height / 2 - 20);
    ctx.font = "bold 32px sans-serif";
    ctx.fillText("beat " + beat, left + side / 2, height / 2 + 20);
    slider.value = k;
    const time = k > 0 ? frames[k - 1].time.toFixed(2) : "0.00";
    $("label").textContent = "input frame " + k + "/" + frames.length + " (" + time + " s)";
  }

  function stop() {
    audio.pause();
    $("play").innerHTML = "&#9654; Play";
  }

  // While playing, the audio clock decides how many input frames have arrived
  function animate() {
    if (audio.paused) return;
    let k = 0;
    while (k < frames.length && frames[k].time <= audio.currentTime) k++;
    draw(k);
    requestAnimationFrame(animate);
  }

  function select(method) {
    stop();
    frames = runs[method];
    slider.max = frames.length;
    draw(1);
  }

  Object.entries(names).forEach(([value, name]) => $("method").add(new Option(name, value)));
  $("method").value = "outerhmm";
  $("method").onchange = () => select($("method").value);
  $("play").onclick = () => {
    if (!audio.paused) return stop();
    const k = Number(slider.value);
    audio.currentTime = k > 1 && k < frames.length ? frames[k - 1].time : 0;
    audio.play().then(() => { $("play").innerHTML = "&#10074;&#10074; Pause"; animate(); });
  };
  audio.onended = () => { stop(); draw(frames.length); };
  // Frame by frame (without audio)
  slider.oninput = () => { stop(); draw(Number(slider.value)); };
  $("prev").onclick = () => { stop(); draw(Math.max(1, Number(slider.value) - 1)); };
  $("next").onclick = () => { stop(); draw(Math.min(frames.length, Number(slider.value) + 1)); };
  select("outerhmm");
</script>
"""


def _to_base64(data: bytes) -> str:
    """Encode bytes as base64 text."""
    return base64.b64encode(data).decode()


def _show_iframe(page: str, width: int, height: int) -> None:
    """Show a page in an iframe (scripts then run in Jupyter, VS Code and Colab)."""
    display(
        HTML(
            f'<iframe srcdoc="{html.escape(page)}" width="{width}" height="{height}" '
            'frameborder="0" allow="autoplay"></iframe>'
        )
    )


def note_annotations(match_file: PathLike) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ground truth of a performance.

    Parameters
    ----------
    match_file : PathLike
        Match file.

    Returns
    -------
    snote_array : np.ndarray
        Score note array.
    onset_times : np.ndarray
        Performance time (s) of each score onset.
    """
    perf, alignment, score = pt.load_match(filename=str(match_file), create_score=True)
    snote_array = score.note_array()
    _, stime_to_ptime_map = get_time_maps_from_alignment(
        perf.note_array(),
        snote_array,
        alignment,
        onset_aggregation_fun=np.min,
    )
    return snote_array, stime_to_ptime_map(np.unique(snote_array["onset_beat"]))


def feature_player(
    processor: Processor,
    audio_file: PathLike,
    score_image: PathLike,
    sample_rate: int,
    hop_length: int,
    title: str,
    ylabel: str,
    yticks: Sequence[float],
    yticklabels: Sequence[str],
) -> np.ndarray:
    """
    Compute features frame by frame and show them in a player.

    Parameters
    ----------
    processor : Processor
        Matchmaker audio processor.
    audio_file : PathLike
        Audio file.
    score_image : PathLike
        PNG of the score.
    sample_rate : int
        Sample rate (Hz).
    hop_length : int
        Hop length (samples).
    title : str
        Plot title.
    ylabel : str
        Label of the y axis.
    yticks : Sequence[float]
        Tick positions.
    yticklabels : Sequence[str]
        Tick labels.

    Returns
    -------
    features : np.ndarray
        Features, (feature_dim, n_frames).
    """
    audio_y, _ = librosa.load(str(audio_file), sr=sample_rate, mono=True)
    n_fft = getattr(processor, "n_fft", 2 * hop_length)
    features = np.array(
        [
            np.asarray(processor((audio_y[s : s + n_fft], s / sample_rate))[0]).ravel()
            for s in range(0, len(audio_y) - n_fft + 1, hop_length)
        ]
    ).T
    processor.reset()

    n_frames = features.shape[1]
    duration = n_frames * hop_length / sample_rate

    # Image of all the features; the player uncovers it frame by frame
    width, height = 900, 260
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    ax.imshow(
        features,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        extent=[0, duration, 0, features.shape[0]],
    )
    ax.set(xlabel="Performance time (s)", ylabel=ylabel, title=title)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.grid(False)
    fig.tight_layout()
    box = ax.get_position()  # position of the plot area within the figure (0 to 1)
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=100)
    plt.close(fig)

    values = {
        "SCORE": _to_base64(Path(score_image).read_bytes()),
        "FEATURES": _to_base64(png.getvalue()),
        "AUDIO": _to_base64(Audio(audio_y, rate=sample_rate).data),
        "W": width,
        "H": height,
        "N": n_frames,
        "HOP": hop_length / sample_rate,
        "LEFT": box.x0 * width,
        "TOP": (1 - box.y1) * height,
        "WIDTH": box.width * width,
        "HEIGHT": box.height * height,
    }
    page = FEATURE_PLAYER
    for key, value in values.items():
        page = page.replace(f"__{key}__", str(value))

    score_height, score_width = mpimg.imread(str(score_image)).shape[:2]
    _show_iframe(page, width + 30, int(width * score_height / score_width) + height + 70)
    return features


def compare_online_offline(
    processor: Processor,
    online: np.ndarray,
    audio_file: PathLike,
    sample_rate: int,
    hop_length: int,
    title: str,
    ylabel: str,
    yticks: Sequence[float],
    yticklabels: Sequence[str],
) -> None:
    """
    Compare streamed features with those of the whole file at once.

    Parameters
    ----------
    processor : Processor
        Matchmaker audio processor.
    online : np.ndarray
        Streamed features, (feature_dim, n_frames).
    audio_file : PathLike
        Audio file.
    sample_rate : int
        Sample rate (Hz).
    hop_length : int
        Hop length (samples).
    title : str
        Plot title.
    ylabel : str
        Label of the y axis.
    yticks : Sequence[float]
        Tick positions.
    yticklabels : Sequence[str]
        Tick labels.
    """
    processor.reset()
    audio_y, _ = librosa.load(str(audio_file), sr=sample_rate, mono=True)
    offline = processor((audio_y, 0.0))[0].T
    m = min(online.shape[1], offline.shape[1])
    difference = np.abs(online[:, :m] - offline[:, :m]).max()
    print(f"\nOffline shape: {offline.shape}")
    print(f"Streamed (online) shape: {online.shape}")
    print(f"Max |online - offline| over {m} overlapping frames: {difference:.2e}")

    fig, ax = plt.subplots(figsize=(14, 2.5))
    ax.imshow(
        offline,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[0, offline.shape[1] * hop_length / sample_rate, 0, offline.shape[0]],
        vmin=0,
    )
    ax.set(xlabel="Performance time (s)", ylabel=ylabel, title=title)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    plt.show()


def _to_pianoroll_column(feature: Union[np.ndarray, KorzeniowskiObservation]) -> np.ndarray:
    """Piano roll column (88 keys) of one input frame."""
    if isinstance(feature, KorzeniowskiObservation):
        # The MIDI pitches that are sounding
        column = np.zeros(88)
        column[feature.active_notes - 21] = 1
        return column
    return feature


def follow_snippet(method: str, score_file: PathLike, midi_file: PathLike) -> List[dict]:
    """
    Run a score follower on MIDI, keeping every input frame.

    Parameters
    ----------
    method : str
        Matchmaker method.
    score_file : PathLike
        Score.
    midi_file : PathLike
        Performance (MIDI).

    Returns
    -------
    frames : List[dict]
        "time" (s), active "keys" and estimated "beat" of each frame.
    """
    mm = Matchmaker(
        score_file=score_file,
        performance_file=midi_file,
        input_type="midi",
        method=method,
    )
    follower = mm.score_follower
    frames = []
    with mm.stream:
        while (features := follower.queue.get(timeout=QUEUE_TIMEOUT)) is not STREAM_END:
            beat = follower(features[0], features[1])
            frames.append(
                {
                    "time": float(features[1]),
                    "keys": np.flatnonzero(_to_pianoroll_column(features[0])).tolist(),
                    "beat": float(beat),
                }
            )
    return frames


def midi_player(runs: Dict[str, List[dict]], midi_file: PathLike) -> None:
    """
    Player for the input frames of the MIDI score followers.

    Parameters
    ----------
    runs : Dict[str, List[dict]]
        Output of `follow_snippet` for each method.
    midi_file : PathLike
        Performance (MIDI).
    """
    sample_rate = pt.utils.globals.SAMPLE_RATE
    audio_y = pt.utils.fluidsynth.synthesize_fluidsynth(
        pt.load_performance_midi(str(midi_file)),
        samplerate=sample_rate,
    )
    page = (
        MIDI_PLAYER.replace("__AUDIO__", _to_base64(Audio(audio_y, rate=sample_rate).data))
        .replace("__RUNS__", json.dumps(runs))
        .replace("__NAMES__", json.dumps(METHODS))
    )
    _show_iframe(page, 930, 450)


def plot_input_frames(runs: Dict[str, List[dict]]) -> None:
    """
    Piano roll of all the input frames of each method.

    Parameters
    ----------
    runs : Dict[str, List[dict]]
        Output of `follow_snippet` for each method.
    """
    fig, axes = plt.subplots(len(METHODS), 1, figsize=(14, 9))
    for ax, (method, name) in zip(axes, METHODS.items()):
        frames = runs[method]
        pianoroll = np.zeros((88, len(frames)))
        for j, frame in enumerate(frames):
            pianoroll[frame["keys"], j] = 1
        ax.imshow(pianoroll, origin="lower", aspect="auto", interpolation="nearest")
        ax.set(
            title=f"{name}: {len(frames)} input frames, {FRAME_RATES[method]}",
            xlabel="Input frame",
            ylabel="Pitch",
        )
        ax.set_yticks(range(3, 76, 12), [f"C{octave}" for octave in range(1, 8)])
        ax.grid(False)
    fig.tight_layout()
    plt.show()


def plot_onset_pianoroll(notes: np.ndarray) -> None:
    """
    Piano roll with one column per onset.

    Parameters
    ----------
    notes : np.ndarray
        Performance note array.
    """
    pianoroll, _ = onset_pianoroll(notes, onset_key="onset_sec", piano_range=True)
    fig, ax = plt.subplots(figsize=(20, 8))
    img = ax.imshow(pianoroll.T, origin="lower", aspect="auto", interpolation="nearest")
    ax.set(
        xlabel="Chord/event index",
        ylabel="Piano key index (A0-C8)",
        title="MIDI onset piano-roll features",
    )
    fig.colorbar(img, ax=ax, label="Active pitch")
    plt.show()


def plot_tempo(snote_array: np.ndarray, onset_times: np.ndarray) -> None:
    """
    Plot beats against time, and the tempo curve.

    Parameters
    ----------
    snote_array : np.ndarray
        Score note array.
    onset_times : np.ndarray
        Performance time (s) of each score onset.
    """
    onset_beats = np.unique(snote_array["onset_beat"])
    avg_bpm = 60 * (onset_beats[-1] - onset_beats[0]) / (onset_times[-1] - onset_times[0])

    # Local tempo between consecutive beats
    int_beats = np.arange(np.ceil(onset_beats[0]), np.floor(onset_beats[-1]) + 1)
    local_bpm = 60 / np.diff(np.interp(int_beats, onset_beats, onset_times))
    beat_mid = (int_beats[:-1] + int_beats[1:]) / 2

    fig, (ax_map, ax_tempo) = plt.subplots(1, 2, figsize=(14, 5))
    ax_map.plot(onset_times, onset_beats, ".", color="C0", label="performance (ground truth)")
    ax_map.plot(
        onset_times,
        onset_beats[0] + (onset_times - onset_times[0]) * avg_bpm / 60,
        "--",
        color="gray",
        label=f"constant tempo ({avg_bpm:.0f} BPM)",
    )
    ax_map.set(
        xlabel="performance time (s) [time domain]",
        ylabel="score position (beats) [beat domain]",
        title="From the beat domain to the time domain",
    )
    ax_tempo.plot(beat_mid, local_bpm, "-o", color="C1", markersize=3, label="local tempo")
    ax_tempo.axhline(avg_bpm, ls="--", color="gray", label=f"average tempo ({avg_bpm:.0f} BPM)")
    ax_tempo.set(xlabel="score position (beats)", ylabel="tempo (BPM)", title="Tempo curve")
    for ax in (ax_map, ax_tempo):
        ax.grid(alpha=0.2)
        ax.legend()
    plt.tight_layout()
    plt.show()


def evaluate_run(
    mm: Matchmaker,
    match_file: PathLike,
    run_name: str,
    results_dir: PathLike = "results",
) -> Tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate a finished run, and save the results.

    Parameters
    ----------
    mm : Matchmaker
        Matchmaker, after `run`.
    match_file : PathLike
        Ground truth.
    run_name : str
        Name of the saved files.
    results_dir : PathLike
        Output folder.

    Returns
    -------
    results : dict
        Metrics.
    perf_sec : np.ndarray
        Alignment path, time (s).
    score_beat : np.ndarray
        Alignment path, position (beats).
    gt_perf : np.ndarray
        Ground truth, time (s).
    gt_score : np.ndarray
        Ground truth, position (beats).
    """
    perf_sec, score_beat = mm.score_follower.alignment_path.astype(float)

    # For MIDI, use the onset times of the file that the follower received
    performance = mm.performance_file if mm.input_type == "midi" else None
    gt_perf, gt_score = resolve_gt(
        str(match_file),
        mm.score_part.note_array(),
        performance=performance,
    )

    results = evaluate_alignment(score_beat, perf_sec, gt_score, gt_perf)
    # Real-time factor: processing time / performance duration
    results["rtf"] = round(mm.alignment_duration / (gt_perf.max() - gt_perf.min()), 4)
    if mm.input_type == "audio":
        results.update(mm.get_latency_stats())

    results_dir = Path(results_dir)
    results_dir.mkdir(exist_ok=True)
    for prefix, path in [("wp", (perf_sec, score_beat)), ("gt", (gt_perf, gt_score))]:
        np.savetxt(
            results_dir / f"{prefix}_{run_name}.tsv",
            np.column_stack(path),
            delimiter="\t",
            header="perf_sec\tscore_beat",
            comments="",
        )
    with open(results_dir / f"{run_name}.json", "w") as f:
        json.dump(results, f, indent=2)

    return results, perf_sec, score_beat, gt_perf, gt_score


def plot_alignment(
    perf_sec: np.ndarray,
    score_beat: np.ndarray,
    gt_perf: np.ndarray,
    gt_score: np.ndarray,
    title: str,
) -> None:
    """
    Plot an alignment path and the ground truth.

    Parameters
    ----------
    perf_sec : np.ndarray
        Alignment path, time (s).
    score_beat : np.ndarray
        Alignment path, position (beats).
    gt_perf : np.ndarray
        Ground truth, time (s).
    gt_score : np.ndarray
        Ground truth, position (beats).
    title : str
        Plot title.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(perf_sec, score_beat, color="blue", s=3, alpha=0.5, label="warping path")
    ax.scatter(gt_perf, gt_score, color="red", marker="x", s=15, zorder=3, label="ground truth")
    ax.set(xlabel="performance time (s)", ylabel="score position (beats)", title=title)
    ax.grid(alpha=0.2)
    ax.legend()
    plt.show()


def plot_accuracy(evaluations: Dict[str, dict]) -> None:
    """
    Bar plot of the accuracy at each beat tolerance.

    Parameters
    ----------
    evaluations : Dict[str, dict]
        Metrics of each method.
    """
    tolerances = ["0.05b", "0.1b", "0.3b", "0.5b", "1b", "2b"]
    width = 0.7 / len(evaluations)
    x = np.arange(len(tolerances))
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, results) in enumerate(evaluations.items()):
        offset = (i - (len(evaluations) - 1) / 2) * width
        accuracy = [results[f"accuracy_{t}"] * 100 for t in tolerances]
        ax.bar(x + offset, accuracy, width, label=name)
    ax.set_xticks(x, tolerances)
    ax.set(
        xlabel="beat tolerance",
        ylabel="accuracy (%)",
        ylim=(0, 105),
        title="Beat tolerance accuracy",
    )
    ax.legend()
    ax.grid(alpha=0.2, axis="y")
    plt.tight_layout()
    plt.show()


def follow_with_position_plot(mm: Matchmaker, max_beat: float) -> List[float]:
    """
    Run a follower, plotting the estimated position.

    Parameters
    ----------
    mm : Matchmaker
        Matchmaker, before `run`.
    max_beat : float
        Last beat of the score.

    Returns
    -------
    positions : List[float]
        Estimated positions (beats).
    """
    fig, ax = plt.subplots(figsize=(10, 2))
    positions = []
    for position in mm.run(verbose=False):
        ax.clear()
        ax.plot(position, 0, "ro")
        ax.annotate(
            f"Beat: {position:.2f}",
            xy=(position, 0),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=12,
        )
        ax.set_yticks([])
        ax.set_xlim(0, max_beat + 1)
        ax.set(xlabel="Score Position (beats)", title="Real-time Estimated Score Position")
        clear_output(wait=True)
        display(fig)
        positions.append(float(position))
    plt.close(fig)
    return positions


def follow_with_particle_plot(mm: Matchmaker, max_beat: float) -> List[float]:
    """
    Run the particle filter, plotting its particles.

    Parameters
    ----------
    mm : Matchmaker
        Matchmaker with method "pfkorz", before `run`.
    max_beat : float
        Last beat of the score.

    Returns
    -------
    positions : List[float]
        Estimated positions (beats).
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = []
    for count, position in enumerate(mm.run(verbose=False)):
        positions.append(float(position))
        if count % 20 != 0 and count != 1:
            continue
        pf = mm.score_follower
        # Each particle has a position (pf.x, beats) and a tempo (pf.m, log2 BPM)
        tempi = pf.log2tempo_to_bpm(pf.m)
        tempo = np.average(tempi, weights=pf.weights)

        ax.clear()
        ax.plot(pf.x, tempi, "r.", alpha=0.3, label="Particles")
        ax.plot(position, tempo, "gx", markersize=10, label="Estimated Tempo")
        ax.annotate(
            f"{tempo:.2f} BPM",
            (position, tempo),
            textcoords="offset points",
            xytext=(40, -5),
            ha="center",
            color="green",
        )
        ax.plot(position, 0, "bx", markersize=10, label="Estimated Position")
        ax.annotate(
            f"Beat: {position:.2f}",
            (position, 0),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            color="blue",
        )
        ax.set(
            xlabel="Score Position (beats)",
            ylabel="Tempo (BPM)",
            title="Real-time Estimated Score Position",
            xlim=(0, max_beat + 1),
            ylim=(-10, 3 * mm.tempo),
        )
        ax.legend()
        clear_output(wait=True)
        display(fig)
    plt.close(fig)
    return positions


def plot_tempo_comparison(takes: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
    """
    Plot the tempo curves of several takes.

    Parameters
    ----------
    takes : Dict[str, Tuple[np.ndarray, np.ndarray]]
        Score note array and onset times (s) of each take.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, (snote_array, onset_times) in takes.items():
        beats = np.unique(snote_array["onset_beat"])
        # Interpolating at integer beats averages out the micro-timing
        int_beats = np.arange(int(np.ceil(beats.min())), int(np.floor(beats.max())) + 1)
        bpm = 60 / np.diff(interp1d(beats, onset_times)(int_beats))
        ax.plot(
            (int_beats[:-1] + int_beats[1:]) / 2,
            bpm,
            linewidth=1.5,
            alpha=0.8,
            label=f"{name} (median {np.median(bpm):.0f} BPM)",
        )
    ax.set(xlabel="score beat", ylabel="tempo (BPM)", title="Tempo curves")
    ax.grid(alpha=0.2)
    ax.legend()
    plt.show()


def plot_take_alignments(takes: Dict[str, Tuple[np.ndarray, ...]]) -> None:
    """
    Plot the alignments of several takes, widths proportional to duration.

    Parameters
    ----------
    takes : Dict[str, Tuple[np.ndarray, ...]]
        Path time, path position, ground truth time and position of each take.
    """
    durations = [take[2].max() for take in takes.values()]
    fig, axes = plt.subplots(
        1,
        len(takes),
        figsize=(0.3 * sum(durations), 6),
        sharey=True,
        gridspec_kw={"width_ratios": durations},
    )
    for ax, (name, (wp_x, wp_y, gt_x, gt_y)) in zip(axes, takes.items()):
        ax.scatter(wp_x, wp_y, color="blue", s=5, alpha=0.7, label="warping path")
        ax.scatter(gt_x, gt_y, color="red", marker="x", s=15, zorder=3, label="ground truth")
        ax.set(xlabel="performance time (s)", title=name)
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("score position (beats)")
    plt.tight_layout()
    plt.show()


def takes_table(evaluations: Dict[str, dict]) -> pd.DataFrame:
    """
    Main metrics of several takes.

    Parameters
    ----------
    evaluations : Dict[str, dict]
        Metrics of each take.

    Returns
    -------
    table : pd.DataFrame
        One row per take (arrows show which direction is better).
    """
    rows = []
    for name, results in evaluations.items():
        row = {"take": name, "mean_b (↓)": results["mean_b"]}
        for tolerance in ["0.1b", "0.3b", "0.5b", "1b"]:
            row[f"accuracy_{tolerance} (%, ↑)"] = results[f"accuracy_{tolerance}"] * 100
        row["smoothness (↑)"] = results["smoothness"]
        rows.append(row)
    return pd.DataFrame(rows)
