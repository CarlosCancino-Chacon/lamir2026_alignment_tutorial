# A Gentle Introduction to Music Alignment: Representations, Algorithms and Tools

This is the companion repository for the tutorial titled "A Gentle Introduction to Music Alignment: Representations, Algorithms and Tools" held at the [2nd Latin American Music Information Retrieval Workshop (LAMIR 2026)](https://lamir-workshop.github.io/) in Belo Horizonte, Brazil, presented by Carlos Cancino-Chacón.

This tutorial builds on the materials of the workshop held at the Music Encoding Conference 2026 (MEC 2026) by Carlos Cancino-Chacón, Jiyun Park, Silvan Peter, Yigitcan Özer and Suhit Chiruthapudi (see the [MEC 2026 repository](https://github.com/pymatchmaker/mec2026_alignment_workshop)), and on work by Alexander Neuhauser.

**Tutorial website:** <https://carloscancino-chacon.github.io/lamir2026_alignment_tutorial/>

**Bibliography:** <https://pymatchmaker.github.io/score-following-bibliography/>

## Tutorial materials

| Session | Notebook |
| --- | --- |
| Offline alignment (Symbolic and Audio) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CarlosCancino-Chacon/lamir2026_alignment_tutorial/blob/main/offline_alignment/offline_alignment.ipynb) |
| Dynamic Time Warping tutorial *(optional)* | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CarlosCancino-Chacon/lamir2026_alignment_tutorial/blob/main/offline_alignment/dtw_tutorial.ipynb) |
| Real-time alignment (Audio and MIDI) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CarlosCancino-Chacon/lamir2026_alignment_tutorial/blob/main/online_alignment/real_time_alignment.ipynb) |
| Evaluating real-time alignment *(optional)* | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CarlosCancino-Chacon/lamir2026_alignment_tutorial/blob/main/online_alignment/alignment_metrics.ipynb) |
| Hackathon (submit to the Matchmaker Benchmark) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CarlosCancino-Chacon/lamir2026_alignment_tutorial/blob/main/hackathon/benchmark_submission.ipynb) |

## Abstract

Music lives in the interplay of different representations: from printed sheet music to machine-readable symbolic representations like MEI or MusicXML to audio and video recordings. For each of these representations, there could exist multiple versions that correspond to the same musical material (e.g., different performances of the same piece, different editions of the same work). Automatic music alignment is a task in the context of Music Computing and Music Information Research (MIR) that focuses on automatically linking elements from one representation to another. Automatic music alignment is a fundamental component of different applications, from comparative analysis of music performances to interactive applications such as automatic accompaniment systems and visualizations.

In this tutorial we will provide a practical, hands-on overview of music alignment. The tutorial will consist of a comprehensive overview of alignment technologies for both symbolic music and audio, including a practical presentation of tools, datasets and formats for representing alignments. Rather than focusing primarily on the technical aspects of alignment algorithms, we will focus on practical aspects of using alignment for the purpose of music analysis in different contexts, showcasing pipelines, open-source tools and applications.

## Building the website locally

The website is a [Jupyter Book](https://jupyterbook.org/) in `docs/`, deployed to GitHub Pages by the workflow in `.github/workflows/static.yml`. To build it locally:

```bash
pip install -r docs/requirements.txt
jupyter-book build docs --all
```

The interactive demos live in `docs/extra/demos/` and are embedded in the book.

## LICENSE

Unless indicated otherwise, the code contained in this repository is distributed under the Apache 2.0 license (see [LICENSE](./LICENSE)).

Data contained in this repository (e.g., audio, MIDI, etc.), unless indicated otherwise, is released under the [CC BY-NC-SA license](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Acknowledgements

This tutorial builds on materials from the MEC 2026 workshop, developed together with Jiyun Park, Silvan Peter, Yigitcan Özer and Suhit Chiruthapudi, and on work by Alexander Neuhauser. I thank them for allowing the reuse of these materials.

This work was supported by the Austrian Science Fund (FWF) under grants PAT 8820923 (“Rach3”) and PIN1347924 (“AURA”), the National Research Foundation of Korea (NRF) funded by the Korean government (MSIT) under Grant RS-2023-NR077289, the European Research Council (ERC) under the EU’s Horizon 2020 programme (Grant No. 101019375, “Whither Music?”), and Japan Society for the Promotion of Science (JSPS) MEXT KAKENHI Grant No. 26K21414.

