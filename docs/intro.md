# A Gentle Introduction to Music Alignment: Representations, Algorithms and Tools

**By Carlos Cancino-Chacón**

---

### Welcome Message

Welcome to the LAMIR 2026 tutorial on **A Gentle Introduction to Music Alignment: Representations, Algorithms and Tools**.

Music lives in the interplay of different representations: from printed sheet music to machine-readable symbolic representations like MEI or MusicXML to audio and video recordings. For each of these representations, there could exist multiple versions that correspond to the same musical material (e.g., different performances of the same piece, different editions of the same work). Automatic music alignment is a task in the context of Music Computing and Music Information Research (MIR) that focuses on automatically linking elements from one representation to another. Automatic music alignment is a fundamental component of different applications, from comparative analysis of music performances to interactive applications such as automatic accompaniment systems and visualizations.

In this tutorial we will provide a practical, hands-on overview of music alignment. The tutorial will consist of a comprehensive overview of alignment technologies for both symbolic music and audio, including a practical presentation of tools, datasets and formats for representing alignments. Rather than focusing primarily on the technical aspects of alignment algorithms, we will focus on practical aspects of using alignment for the purpose of music analysis in different contexts, showcasing pipelines, open-source tools and applications.

This tutorial builds on the workshop given at the Music Encoding Conference 2026 (MEC 2026) by Carlos Cancino-Chacón, Jiyun Park, Silvan Peter, Yigitcan Özer and Suhit Chiruthapudi, and on work by Alexander Neuhauser. See the [MEC 2026 website](https://pymatchmaker.github.io/mec2026_alignment_workshop/) and the [acknowledgments](ch4_resources/acknowledgments.md).

---

### Jump Right In

For those eager to start exploring, the hands-on notebooks will be linked here soon. In the meantime, you can try the [interactive demos](ch1_intro/intro_alignment.md).

---

### Bibliography

For the literature on real-time score following, see the [Score Following Bibliography](https://pymatchmaker.github.io/score-following-bibliography/), maintained alongside Matchmaker.

---

### Desired Outcomes

Through participation in the tutorial, or by following the material on your own, we aim to achieve the following outcomes:

- An understanding of what music alignment is, and of how it applies to symbolic music and audio.
- Familiarity with the main alignment approaches, offline and online, and with the formats used to represent alignments.
- Practical experience using open-source tools and datasets to compute alignments and use them for music analysis.

---

### How to Reference this Book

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
