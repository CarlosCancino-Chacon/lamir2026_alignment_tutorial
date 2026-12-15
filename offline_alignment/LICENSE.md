# Sources and licenses of the material in this folder

| File | Taken from | Original authors | License |
| --- | --- | --- | --- |
| `offline_alignment.ipynb` (symbolic alignment, DTW) | `alignment_1/Symbolic_Music_Alignment.ipynb` and `alignment_1/DTW_tutorial.ipynb` of the Musical Informatics course (WS2026) | Carlos Cancino-Chacón; parts adapted from the MEC 2026 symbolic alignment notebook by Silvan Peter | Apache 2.0 |
| `offline_alignment.ipynb` (audio alignment) | `alignment_1/Audio_Music_Alignment.ipynb` of the course, adapted from the [Sync Toolbox](https://github.com/groupmm/synctoolbox) notebook `sync_audio_audio_full.ipynb` and its MEC 2026 version | Yigitcan Özer et al.; course adaptation: Carlos Cancino-Chacón | Apache 2.0 (course adaptation and code from MEC 2026). The original Sync Toolbox notebook is MIT (below) |
| `offline_alignment.ipynb` (note alignment with Parangonar, tempo curves) | MEC 2026 workshop, [symbolic alignment notebook](https://colab.research.google.com/drive/1VXFXAMNoNLjoTluN_tlIoz-oYbeI-Xvi) | Silvan Peter | Apache 2.0 |
| `evaluation.ipynb` | `alignment_2/alignment_metrics.ipynb` of the course | Carlos Cancino-Chacón | Apache 2.0 |
| `metrics_utils.py` | `alignment_2/metrics_utils.py` of the course; the tracking check follows `verify_tracking.py` of [matchmaker_benchmark](https://github.com/pymatchmaker/matchmaker_benchmark) | Carlos Cancino-Chacón | Apache 2.0 |
| `metrics_helpers.py` | Functions from `alignment_1/alignment.py` and `alignment_1/helper.py` of the course | Carlos Cancino-Chacón | Apache 2.0 |
| `dtw_tutorial.ipynb` | `alignment_1/DTW_tutorial.ipynb` of the course; comparison of FastDTW and MrMsDTW written for this tutorial | Carlos Cancino-Chacón | Apache 2.0 |
| `dtw_helper.py` | written for this tutorial | Carlos Cancino-Chacón | Apache 2.0 |
| `helper.py` | `alignment_1/alignment.py`, `alignment_1/helper.py`, `alignment_1/Audio_Music_Alignment.ipynb` and `alignment_2/metrics_utils.py` of the course; tempo curves from MEC 2026 | Carlos Cancino-Chacón; Silvan Peter (tempo curves) | Apache 2.0 |
| Figures embedded in `offline_alignment.ipynb` | `alignment_1/figures/` of the course | Carlos Cancino-Chacón | Apache 2.0 |
| `data/` (Tchaikovsky, *The Nutcracker*, Op. 71a) | `alignment_1/data/` of the course (IMSLP) | Recordings: Hernandez Romero (2016, piano), Bernstein (1960, orchestra) | Public domain, as stated in the course notebook |

* Course repository: <https://github.com/MusicalInformatics/miws26>
* MEC 2026 repository: <https://github.com/pymatchmaker/mec2026_alignment_workshop> ([Apache License 2.0](../LICENSE))
* The data in `../mec-variation` is licensed under CC BY-NC-SA 4.0, see [its license](../mec-variation/LICENSE.md).

## MIT License (Sync Toolbox)

The audio alignment part of `offline_alignment.ipynb` is adapted from a notebook of the [Sync Toolbox](https://github.com/groupmm/synctoolbox), which is distributed under the following licence:

```
MIT License

Copyright (c) 2021 Meinard Müller, Yigitcan Özer, Michael Krause, Thomas Prätzlich,
Jonathan Driedger, International Audio Laboratories Erlangen, Germany.
We thank the German Research Foundation (DFG) for various research grants that
allow us for conducting fundamental research in music processing.
The International Audio Laboratories Erlangen are a joint institution of the
Friedrich-Alexander-Universität Erlangen-Nürnberg (FAU) and Fraunhofer
Institute for Integrated Circuits IIS.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
