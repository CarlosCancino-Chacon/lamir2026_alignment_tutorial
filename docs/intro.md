# A Gentle Introduction to Music Alignment: Representations, Algorithms and Tools

**By Carlos Cancino-Chacón**

---

### Welcome Message

Welcome to the LAMIR 2026 tutorial on **A Gentle Introduction to Music Alignment: Representations, Algorithms and Tools**.

Automatic music alignment is a task in the context of Music Computing and Music Information Research (MIR) that focuses on automatically linking elements from one representation to another (e.g., a performance with its score, or two different performances of the same piece). It is a fundamental component of different applications, from comparative analysis of music performances to interactive applications such as automatic accompaniment systems and visualizations.

In this tutorial we will provide a gentle overview of music alignment. The tutorial will consist of an overview of alignment technologies for both symbolic music and audio, including a practical presentation of tools, datasets and formats for representing alignments. Rather than focusing primarily on the technical aspects of alignment algorithms, we will focus on practical aspects of using alignment for the purpose of music analysis in different contexts, showcasing pipelines, open-source tools and applications.

This tutorial builds on the workshop given at the Music Encoding Conference 2026 (MEC 2026) by Carlos Cancino-Chacón, Jiyun Park, Silvan Peter, Yigitcan Özer and Suhit Chiruthapudi, and on work by Alexander Neuhauser. See the [MEC 2026 website](https://pymatchmaker.github.io/mec2026_alignment_workshop/) and the [acknowledgments](ch4_resources/acknowledgments.md).

---

### Jump Right In

For those eager to start exploring, open the [hands-on notebooks](ch3_hands_on/notebooks.md) in Google Colab, or try the [interactive demos](ch1_intro/intro_alignment.md).

---

### Bibliography

For the literature on real-time score following, see the [Score Following Bibliography](https://pymatchmaker.github.io/score-following-bibliography/), maintained alongside Matchmaker.

---

### Desired Outcomes

Through participation in the tutorial, or by following the material on your own, we aim to achieve the following outcomes:

- An understanding of what music alignment is, and of how it applies to symbolic music and audio.
- Familiarity with the main alignment approaches, offline and online.
- Practical experience using open-source tools and datasets to compute alignments and use them for music analysis.

---

### How to Reference this Book

A substantial part of the code and materials in this tutorial originates from the workshop *Music Alignment Uncovered*, held at the Music Encoding Conference (MEC) 2026 and developed together with Jiyun Park, Silvan Peter, Yigitcan Özer and Suhit Chiruthapudi. If you use the code or the notebooks, please cite the MEC workshop:

```
@misc{cancino2026mec,
  author       = {Cancino-Chac{\'o}n, Carlos and Park, Jiyun and Peter, Silvan and {\"O}zer, Yigitcan and Chiruthapudi, Suhit},
  title        = {{Music Alignment Uncovered: Representations, Algorithms and Hands-On Tools}},
  year         = {2026},
  howpublished = {Workshop at the Music Encoding Conference (MEC)},
  url          = {https://pymatchmaker.github.io/mec2026_alignment_workshop/}
}
```

For anything specific to the LAMIR tutorial, please cite:

```
@misc{cancino2026alignment,
  author       = {Cancino-Chac{\'o}n, Carlos},
  title        = {{A Gentle Introduction to Music Alignment: Representations, Algorithms and Tools}},
  year         = {2026},
  howpublished = {Tutorial at the 2nd Latin American Music Information Retrieval Workshop (LAMIR)},
  url          = {https://carloscancino-chacon.github.io/lamir2026_alignment_tutorial/}
}
```

### LICENSE

Unless indicated otherwise, the code is distributed under the [Apache 2.0 license](https://github.com/CarlosCancino-Chacon/lamir2026_alignment_tutorial/blob/main/LICENSE). Data (e.g., audio, MIDI), unless indicated otherwise, is released under the [Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

The [MEC Variation dataset](https://github.com/CarlosCancino-Chacon/lamir2026_alignment_tutorial/tree/main/mec-variation) was created by the authors of the MEC 2026 workshop (Carlos Cancino-Chacón, Jiyun Park, Silvan Peter, Yigitcan Özer and Suhit Chiruthapudi) and is released under [CC BY-NC-SA 4.0](https://github.com/CarlosCancino-Chacon/lamir2026_alignment_tutorial/blob/main/mec-variation/LICENSE.md).
